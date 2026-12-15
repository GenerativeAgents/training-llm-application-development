import logging

import weave
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from opentelemetry.trace import format_trace_id, get_current_span
from pydantic import BaseModel, Field
from rapidfuzz.distance import Levenshtein
from weave.conversation import Message
from weave.trace.refs import AgentTurnRef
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


@app.post("/api/feedback")
def post_feedback(req: FeedbackRequest) -> FeedbackResponse:
    if req.trace_id == "0" * 32:
        raise HTTPException(422, "無効なトレースIDです")

    turn = AgentTurnRef(weave_client.entity, weave_client.project, req.trace_id)
    edited = req.original_topic != req.current_topic
    topic_score = 0.0 if edited else 1.0
    edit_score = Levenshtein.normalized_similarity(req.final_body, req.ai_body)

    # 担当者の送信操作から算出した2指標を、回答を生成した Turn にまとめて記録する。
    feedback = weave_client.server.feedback_create(
        FeedbackCreateReq(
            project_id=weave_client.project_id,
            weave_ref=turn.uri,
            wb_user_id=None,  # Weave 側で設定される
            feedback_type="wandb.agent_user_feedback",
            payload={},
            scorer_tags=["implicit-feedback"],
            scorer_ratings={
                "operator_edited_topic": topic_score,
                "edit_distance": edit_score,
            },
            span_trace_id=req.trace_id,
        )
    )
    logging.getLogger("uvicorn.error").info("Weave feedback ID: %s", feedback.id)
    weave_client.flush()
    return FeedbackResponse(operator_edited_topic=edited, edit_distance=edit_score)
