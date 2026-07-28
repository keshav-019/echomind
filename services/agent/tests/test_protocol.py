import pytest

from app.protocol import ApprovalResponse, UserMessage, parse_client_message


def test_parse_user_message():
    message = parse_client_message({"type": "user_message", "text": "hello"})
    assert isinstance(message, UserMessage)
    assert message.text == "hello"


def test_parse_approval_response():
    message = parse_client_message({"type": "approval_response", "call_id": "abc", "approved": True})
    assert isinstance(message, ApprovalResponse)
    assert message.call_id == "abc"
    assert message.approved is True


def test_parse_unknown_type_raises():
    with pytest.raises(ValueError):
        parse_client_message({"type": "bogus"})
