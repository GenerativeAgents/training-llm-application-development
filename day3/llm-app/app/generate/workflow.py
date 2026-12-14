from app.generate.nodes.classify_topic import classify_topic
from app.generate.nodes.generate_response import generate_response
from app.generate.nodes.quality_check import quality_check
from app.generate.types import WorkflowResult


async def run_workflow(
    *, customer_name: str, company_name: str | None, content: str
) -> WorkflowResult:
    classification = await classify_topic(content)
    result: WorkflowResult = {
        "topic": classification.topic,
        "classification_confidence": classification.confidence,
    }
    if classification.topic == "spam":
        return result

    draft = await generate_response(
        topic=classification.topic,
        customer_name=customer_name,
        company_name=company_name,
        content=content,
    )
    quality = await quality_check(draft)
    return {
        **result,
        "response_subject": draft.response_subject,
        "response_body": draft.response_body,
        "politeness": quality.politeness,
        "politeness_reason": quality.politeness_reason,
    }
