from typing import Literal, NotRequired, TypedDict

TopicType = Literal["development", "product", "other", "spam"]
QualityJudgment = Literal["OK", "NG"]


class WorkflowResult(TypedDict):
    topic: TopicType
    classification_confidence: float
    # スパムの場合は返信案と品質チェックの結果がない。
    response_subject: NotRequired[str]
    response_body: NotRequired[str]
    politeness: NotRequired[QualityJudgment]
    politeness_reason: NotRequired[str]
