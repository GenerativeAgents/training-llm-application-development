from http import HTTPStatus
from unittest import TestCase
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from weave.trace_server.agents.types import AgentSpanSchema

with patch("app.weave_init.init_weave"):
    from app import main

TRACE_ID = "0123456789abcdef" * 2
REQUEST = {
    "trace_id": TRACE_ID,
    "original_topic": "product",
    "current_topic": "product",
    "ai_body": "回答",
    "final_body": "回答",
}
ROOT = AgentSpanSchema(
    project_id="team/demo",
    trace_id=TRACE_ID,
    span_id="1234567890abcdef",
    agent_name="inquiry-response-app",
    operation_name="invoke_agent",
    conversation_id="conversation",
    agent_version="v1",
    status_code="OK",
)


class FeedbackTest(TestCase):
    def setUp(self) -> None:
        self.api = TestClient(main.app)
        self.weave = MagicMock(entity="team", project="demo", project_id="team/demo")
        self.enterContext(patch.object(main, "weave_client", self.weave))
        self.create = self.weave.server.feedback_create

    @patch("app.main.time.sleep")
    def test_edited(self, sleep: MagicMock) -> None:
        self.weave.get_agent_spans.side_effect = [[], [ROOT]]
        data = {**REQUEST, "current_topic": "other", "final_body": "解答"}
        response = self.api.post("/api/feedback", json=data)
        assert response.json() == {"operator_edited_topic": True, "edit_distance": 0.5}
        sleep.assert_called_once()
        self.create.assert_called_once()
        req = self.create.call_args.args[0]
        assert req.project_id == "team/demo"
        assert req.weave_ref == f"weave:///team/demo/agent_turn/{TRACE_ID}"
        assert req.feedback_type == "wandb.agent_user_feedback"
        assert req.scorer_tags == ["operator-reviewed"]
        assert req.scorer_ratings == {"topic_unchanged": 0.0, "body_similarity": 0.5}
        assert req.payload == {"scope": "turn", "source": "operator_send"}
        assert req.span_trace_id == TRACE_ID
        assert req.span_conversation_id == ROOT.conversation_id
        assert req.span_agent_name == ROOT.agent_name
        assert req.span_agent_version == ROOT.agent_version
        assert req.span_status_code == ROOT.status_code
        self.weave.flush.assert_called_once()

    def test_unchanged(self) -> None:
        self.weave.get_agent_spans.return_value = [ROOT]
        response = self.api.post("/api/feedback", json=REQUEST)
        assert response.json() == {"operator_edited_topic": False, "edit_distance": 1.0}
        ratings = self.create.call_args.args[0].scorer_ratings
        assert ratings == {"topic_unchanged": 1.0, "body_similarity": 1.0}

    def test_invalid_id(self) -> None:
        for trace_id in ("invalid", "0" * 32):
            data = {**REQUEST, "trace_id": trace_id}
            assert (
                self.api.post("/api/feedback", json=data).status_code
                == HTTPStatus.UNPROCESSABLE_ENTITY
            )
        self.weave.get_agent_spans.assert_not_called()
        self.create.assert_not_called()

    def test_invalid_root(self) -> None:
        for roots in (
            [ROOT, ROOT],
            [ROOT.model_copy(update={"operation_name": "chat"})],
        ):
            self.weave.get_agent_spans.return_value = roots
            assert (
                self.api.post("/api/feedback", json=REQUEST).status_code
                == HTTPStatus.CONFLICT
            )
        self.create.assert_not_called()

    def test_missing_turn(self) -> None:
        self.weave.get_agent_spans.return_value = []
        with patch("app.main.time", monotonic=MagicMock(side_effect=[0, 16])):
            assert (
                self.api.post("/api/feedback", json=REQUEST).status_code
                == HTTPStatus.NOT_FOUND
            )
        self.create.assert_not_called()
