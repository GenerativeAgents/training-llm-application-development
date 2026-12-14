"""WandB Weave 評価実行スクリプト.

Usage:
    uv run python -m evals.run_eval
"""

import asyncio

import weave
from dotenv import load_dotenv
from opentelemetry.trace import format_trace_id, get_current_span
from weave.conversation import Message
from weave.trace.urls import agent_conversation_path

from app.generate.types import WorkflowResult
from app.generate.workflow import run_workflow
from app.weave_init import init_weave
from evals.evaluators.classification_accuracy import classification_accuracy
from evals.evaluators.politeness_judge import politeness_judge

# from evals.evaluators.forbidden_content_judge import forbidden_content_judge

load_dotenv()
weave_client = init_weave()

DEFAULT_DATASET_NAME = "inquiry-response-app"


class EvaluationResult(WorkflowResult):
    agent_trace_id: str | None
    agent_trace_url: str | None


@weave.op()
async def target(
    customer_name: str,
    content: str,
    company_name: str | None = None,
) -> EvaluationResult:
    """問い合わせ対応ワークフローを評価する。"""
    with (
        weave.start_conversation(agent_name="inquiry-response-app") as conversation,
        conversation.start_turn(user_message=content) as turn,
    ):
        context = get_current_span().get_span_context()
        result = await run_workflow(
            content=content,
            customer_name=customer_name,
            company_name=company_name,
        )
        if "response_body" in result:
            turn.record(
                output_messages=[
                    Message(role="assistant", content=result["response_body"])
                ]
            )

    if not context.trace_flags.sampled:
        return {**result, "agent_trace_id": None, "agent_trace_url": None}

    return {
        **result,
        "agent_trace_id": format_trace_id(context.trace_id),
        "agent_trace_url": agent_conversation_path(
            weave_client.entity, weave_client.project, conversation.conversation_id
        ),
    }


async def main() -> None:
    print(f"データセット: {DEFAULT_DATASET_NAME}")
    print("評価を開始します...")

    dataset = weave.ref(DEFAULT_DATASET_NAME).get()
    evaluation = weave.Evaluation(
        dataset=dataset,
        scorers=[
            classification_accuracy,
            politeness_judge,
            # forbidden_content_judge,
        ],
    )

    results = await evaluation.evaluate(target)

    print("評価完了")
    print(results)


if __name__ == "__main__":
    asyncio.run(main())
