import logging
import time

import weave
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from opentelemetry.trace import format_trace_id, get_current_span
from pydantic import BaseModel, Field
from rapidfuzz.distance import Levenshtein
from weave.conversation import Message
from weave.trace.refs import AgentTurnRef
from weave.trace_server.agents.types import AgentSpanSchema
from weave.trace_server.interface.query import Query
from weave.trace_server.trace_server_interface import FeedbackCreateReq

from app.generate.types import QualityJudgment, TopicType
from app.generate.workflow import run_workflow
from app.weave_init import init_weave

load_dotenv()
weave_client = init_weave()

app = FastAPI(
    title="LLM App",
    description="AI response generation for inquiry management",
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


class GenerateRequest(BaseModel):
    customer_name: str
    company_name: str | None = None
    content: str


class QualityScores(BaseModel):
    politeness: QualityJudgment
    politeness_reason: str


class GeneratedDraft(BaseModel):
    subject: str
    body: str
    quality_scores: QualityScores


class GenerateResponse(BaseModel):
    topic: TopicType
    classification_confidence: float
    generated_draft: GeneratedDraft | None
    trace_id: str | None


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> GenerateResponse:
    with (
        weave.start_conversation(agent_name="inquiry-response-app") as conversation,
        conversation.start_turn(user_message=req.content) as turn,
    ):
        context = get_current_span().get_span_context()
        trace_id = (
            format_trace_id(context.trace_id) if context.trace_flags.sampled else None
        )
        result = await run_workflow(
            customer_name=req.customer_name,
            company_name=req.company_name,
            content=req.content,
        )

        topic = result["topic"]
        generated_draft = None
        if topic != "spam":
            generated_draft = GeneratedDraft(
                subject=result["response_subject"],
                body=result["response_body"],
                quality_scores=QualityScores(
                    politeness=result["politeness"],
                    politeness_reason=result["politeness_reason"],
                ),
            )
            turn.record(
                output_messages=[
                    Message(role="assistant", content=generated_draft.body)
                ]
            )

        return GenerateResponse(
            topic=topic,
            classification_confidence=result["classification_confidence"],
            generated_draft=generated_draft,
            trace_id=trace_id,
        )


class FeedbackRequest(BaseModel):
    trace_id: str = Field(pattern="^[0-9a-f]{32}$")
    ai_body: str
    final_body: str
    original_topic: str
    current_topic: str


class FeedbackResponse(BaseModel):
    operator_edited_topic: bool
    edit_distance: float


def get_turn_root(trace_id: str) -> AgentSpanSchema:
    """Weave への反映を待ち、指定された Turn のルート Span を取得する。"""
    if trace_id == "0" * 32:
        raise HTTPException(422, "無効なトレースIDです")

    parent = {"$getField": "parent_span_id"}
    conditions = [
        {"$eq": [{"$getField": "trace_id"}, {"$literal": trace_id}]},
        {
            "$or": [
                {"$eq": [parent, {"$literal": None}]},
                {"$eq": [parent, {"$literal": ""}]},
            ]
        },
    ]
    query = Query.model_validate({"$expr": {"$and": conditions}})
    deadline = time.monotonic() + 15
    while True:
        roots: list[AgentSpanSchema] = list(
            weave_client.get_agent_spans(query=query, limit=2, page_size=2)
        )
        if roots:
            break
        if time.monotonic() >= deadline:
            raise HTTPException(404, "Weave に対象の Turn が見つかりません")
        time.sleep(0.5)

    root = roots[0]
    if (
        len(roots) != 1
        or root.trace_id != trace_id
        or root.parent_span_id
        or root.operation_name != "invoke_agent"
        or not root.agent_name
        or not root.conversation_id
    ):
        raise HTTPException(409, "評価対象の Turn を特定できません")
    return root


@app.post("/api/feedback")
def post_feedback(req: FeedbackRequest) -> FeedbackResponse:
    root = get_turn_root(req.trace_id)
    turn = AgentTurnRef(weave_client.entity, weave_client.project, req.trace_id)
    edited = req.original_topic != req.current_topic
    similarity = Levenshtein.normalized_similarity(req.final_body, req.ai_body)

    # 担当者の送信操作から算出した2指標を、回答を生成した Turn にまとめて記録する。
    feedback = weave_client.server.feedback_create(
        FeedbackCreateReq(
            project_id=weave_client.project_id,
            weave_ref=turn.uri,
            wb_user_id=None,  # Weave 側で設定される
            feedback_type="wandb.agent_user_feedback",
            payload={"scope": "turn", "source": "operator_send"},
            scorer_tags=["operator-reviewed"],
            scorer_tag_reasons={"operator-reviewed": "担当者が回答を確認して送信した"},
            scorer_ratings={
                "topic_unchanged": 0.0 if edited else 1.0,
                "body_similarity": similarity,
            },
            span_trace_id=root.trace_id,
            span_conversation_id=root.conversation_id or "",
            span_agent_name=root.agent_name or "",
            span_agent_version=root.agent_version or "",
            span_status_code=root.status_code or "UNSET",
        )
    )
    logging.getLogger("uvicorn.error").info("Weave feedback ID: %s", feedback.id)
    weave_client.flush()
    return FeedbackResponse(operator_edited_topic=edited, edit_distance=similarity)
