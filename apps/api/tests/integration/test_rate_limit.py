import pytest

from resumepilot_api.core.config import settings
from resumepilot_api.core.ratelimit import limiter

SESSION = "00000000-0000-0000-0000-000000000000"  # never reached: the limiter answers first


@pytest.fixture
def limits_on():
    """Rate limiting is off for the rest of the suite; these tests turn it on."""
    limiter.reset()
    limiter.enabled = True
    yield
    limiter.enabled = False
    limiter.reset()


def bad_login(client, headers=None):
    return client.post(
        "/auth/login",
        data={"username": "nobody@example.com", "password": "wrong-password"},
        headers=headers or {},
    )


def chat(client, user, content="hi"):
    return client.post(
        "/messages", json={"session_id": SESSION, "content": content}, headers=user.headers
    )


def test_login_is_limited_per_ip(client, limits_on):
    statuses = [bad_login(client).status_code for _ in range(11)]
    assert statuses[:10] == [401] * 10
    assert statuses[10] == 429
    blocked = bad_login(client)
    assert blocked.status_code == 429
    assert blocked.headers["retry-after"] == "60"
    assert "Too many requests" in blocked.json()["detail"]


def test_forged_forwarded_for_header_cannot_dodge_the_limit(client, limits_on):
    # Without a trusted proxy, X-Forwarded-For is ignored, so rotating it changes nothing.
    codes = [bad_login(client, {"X-Forwarded-For": f"10.0.0.{i}"}).status_code for i in range(11)]
    assert codes[-1] == 429


def test_behind_the_proxy_each_real_client_has_its_own_limit(client, limits_on, monkeypatch):
    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    for _ in range(10):
        assert bad_login(client, {"X-Forwarded-For": "203.0.113.7"}).status_code == 401
    assert bad_login(client, {"X-Forwarded-For": "203.0.113.7"}).status_code == 429
    # A different visitor, as seen by the proxy, is unaffected.
    assert bad_login(client, {"X-Forwarded-For": "198.51.100.9"}).status_code == 401


def test_chat_is_limited_per_user_not_shared(client, make_user, limits_on):
    alice, bob = make_user(), make_user()
    # 404 (session isn't theirs) still counts: the limit is checked before anything else.
    assert [chat(client, alice).status_code for _ in range(20)] == [404] * 20
    assert chat(client, alice).status_code == 429
    assert chat(client, bob).status_code == 404  # bob has his own allowance


def test_limits_are_off_by_default_in_tests(client):
    assert [bad_login(client).status_code for _ in range(15)] == [401] * 15
