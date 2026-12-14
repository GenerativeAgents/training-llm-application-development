import weave
from dotenv import load_dotenv
from fastapi import FastAPI
from opentelemetry.trace import format_trace_id, get_current_span
from pydantic import BaseModel
from weave.conversation import Message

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
        trace_id = format_trace_id(context.trace_id) if context.trace_flags.sampled else None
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
            turn.record(output_messages=[
                Message(role="assistant", content=generated_draft.body)
            ])

        return GenerateResponse(
            topic=topic,
            classification_confidence=result["classification_confidence"],
            generated_draft=generated_draft,
            trace_id=trace_id,
        )
