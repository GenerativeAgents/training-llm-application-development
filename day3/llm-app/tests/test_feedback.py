from http import HTTPStatus
from unittest import TestCase
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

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


class FeedbackTest(TestCase):
    def setUp(self) -> None:
        self.api = TestClient(main.app)
        self.weave = MagicMock(entity="team", project="demo", project_id="team/demo")
        self.enterContext(patch.object(main, "weave_client", self.weave))
        self.create = self.weave.server.feedback_create

    def test_edited(self) -> None:
        data = {**REQUEST, "current_topic": "other", "final_body": "解答"}
        response = self.api.post("/api/feedback", json=data)
        assert response.json() == {"operator_edited_topic": True, "edit_distance": 0.5}
        self.weave.get_agent_spans.assert_not_called()
        self.create.assert_called_once()
        req = self.create.call_args.args[0]
        assert req.project_id == "team/demo"
        assert req.weave_ref == f"weave:///team/demo/agent_turn/{TRACE_ID}"
        assert req.feedback_type == "wandb.agent_user_feedback"
        assert req.scorer_tags == ["operator-reviewed"]
        assert req.scorer_ratings == {
            "operator_edited_topic": 0.0,
            "edit_distance": 0.5,
        }
        assert req.span_trace_id == TRACE_ID
        self.weave.flush.assert_called_once()

    def test_unchanged(self) -> None:
        response = self.api.post("/api/feedback", json=REQUEST)
        assert response.json() == {"operator_edited_topic": False, "edit_distance": 1.0}
        ratings = self.create.call_args.args[0].scorer_ratings
        assert ratings == {"operator_edited_topic": 1.0, "edit_distance": 1.0}

    def test_invalid_id(self) -> None:
        for trace_id in ("invalid", "0" * 32):
            data = {**REQUEST, "trace_id": trace_id}
            assert (
                self.api.post("/api/feedback", json=data).status_code
                == HTTPStatus.UNPROCESSABLE_ENTITY
            )
        self.weave.get_agent_spans.assert_not_called()
        self.create.assert_not_called()
