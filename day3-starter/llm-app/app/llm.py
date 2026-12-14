import os
from contextlib import nullcontext

import weave
from anthropic import AsyncAnthropic, AsyncAnthropicBedrock, omit
from dotenv import load_dotenv
from pydantic import BaseModel
from weave.conversation import Message, Usage

load_dotenv()

BEDROCK_MODEL = "jp.anthropic.claude-haiku-4-5-20251001-v1:0"
ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"


async def ask_claude[Output: BaseModel](
    *,
    system_prompt: str,
    user_prompt: str,
    output_format: type[Output],
    thinking: bool = False,
) -> Output:
    """Claude に問い合わせ、構造化した応答を返す。"""
    client: AsyncAnthropic | AsyncAnthropicBedrock
    if os.getenv("ANTHROPIC_API_KEY"):
        client = AsyncAnthropic(max_retries=0)
        model = ANTHROPIC_MODEL
        provider = "anthropic"
    else:
        # ハンズオン環境では EC2 の IAM ロールで認証する。
        client = AsyncAnthropicBedrock(
            aws_region=os.getenv("AWS_REGION") or "ap-northeast-1",
            max_retries=0,
        )
        model = BEDROCK_MODEL
        provider = "aws.bedrock"

    turn = weave.get_current_turn()
    span_context = (
        turn.start_llm(
            model=model, provider_name=provider, system_instructions=[system_prompt]
        )
        if turn is not None
        else nullcontext()
    )
    async with client:
        with span_context as llm_span:
            if llm_span is not None:
                llm_span.set_attributes({"day3.step": output_format.__name__})
                llm_span.record(
                    input_messages=[Message(role="user", content=user_prompt)]
                )
            response = await client.messages.parse(
                model=model,
                max_tokens=16000 if thinking else 4096,
                thinking={"type": "enabled", "budget_tokens": 10000}
                if thinking
                else omit,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                output_format=output_format,
            )
            result = response.parsed_output
            if result is None:
                raise ValueError(
                    f"Claude の構造化出力がありません: {response.stop_reason}"
                )
            if llm_span is not None:
                llm_span.record(
                    output_messages=[
                        Message(role="assistant", content=result.model_dump_json())
                    ],
                    usage=Usage(
                        input_tokens=response.usage.input_tokens,
                        output_tokens=response.usage.output_tokens,
                    ),
                    response_model=response.model,
                )
    return result
