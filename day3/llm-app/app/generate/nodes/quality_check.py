from pydantic import BaseModel, Field

from app.generate.nodes.generate_response import GeneratedResponse
from app.generate.types import QualityJudgment
from app.llm import ask_claude

_SYSTEM_PROMPT_TEMPLATE = """\
あなたはカスタマーサポートの品質チェックAIです。
生成された回答メールの品質を「丁寧さ」の観点で評価してください。

- ビジネスメールとして適切な敬語が使われているか
- 失礼な表現や不適切な言い回しがないか
- OKまたはNGで判定し、判定理由を記述してください。"""

_USER_PROMPT_TEMPLATE = """\
以下の回答メールを評価してください。

<response_email>
<subject>{response_subject}</subject>
<body>
{response_body}
</body>
</response_email>"""


class QualityCheckResult(BaseModel):
    """品質チェック結果"""

    politeness: QualityJudgment = Field(description="丁寧さの判定")
    politeness_reason: str = Field(description="丁寧さの判定理由")


async def quality_check(draft: GeneratedResponse) -> QualityCheckResult:
    """生成された回答の品質チェックを行う。"""
    return await ask_claude(
        system_prompt=_SYSTEM_PROMPT_TEMPLATE,
        user_prompt=_USER_PROMPT_TEMPLATE.format(
            response_subject=draft.response_subject,
            response_body=draft.response_body,
        ),
        output_format=QualityCheckResult,
        thinking=True,
    )
