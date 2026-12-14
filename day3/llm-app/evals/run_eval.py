"""WandB Weave 評価実行スクリプト.

Usage:
    uv run python -m evals.run_eval
"""

import asyncio

import weave
from dotenv import load_dotenv

from app.generate.types import WorkflowResult
from app.generate.workflow import run_workflow
from app.weave_init import init_weave
from evals.evaluators.classification_accuracy import classification_accuracy
from evals.evaluators.politeness_judge import politeness_judge

load_dotenv()
init_weave()

DEFAULT_DATASET_NAME = "inquiry-response-app"


@weave.op()
async def target(
    customer_name: str,
    content: str,
    company_name: str | None = None,
) -> WorkflowResult:
    """問い合わせ対応ワークフローを評価する。"""
    return await run_workflow(
        content=content,
        customer_name=customer_name,
        company_name=company_name,
    )


async def main() -> None:
    print(f"データセット: {DEFAULT_DATASET_NAME}")
    print("評価を開始します...")

    dataset = weave.ref(DEFAULT_DATASET_NAME).get()
    # 禁止コンテンツも評価する場合は forbidden_content_judge を scorers に追加する。
    evaluation = weave.Evaluation(
        dataset=dataset,
        scorers=[
            classification_accuracy,
            politeness_judge,
        ],
    )

    results = await evaluation.evaluate(target)

    print("評価完了")
    print(results)


if __name__ == "__main__":
    asyncio.run(main())
