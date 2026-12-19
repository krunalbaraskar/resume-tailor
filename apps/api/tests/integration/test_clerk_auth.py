from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import create_engine, text

from resumepilot_api.core import clerk
from resumepilot_api.core.config import Settings, settings
from resumepilot_api.core.ratelimit import limiter
from resumepilot_api.http import dependencies
from resumepilot_api.http.routers import auth


@pytest.mark.parametrize(("issuer", "accepted"), [
    ("https://example.clerk.accounts.dev", True),
    ("https://resume.example.com/__clerk", True),  # Clerk served through the site's own domain
    ("https://resume.example.com/other", False),
    ("https://resume.example.com/__clerk/extra", False),
    ("http://resume.example.com/__clerk", False),
])
def test_the_clerk_issuer_is_an_https_origin_or_the_sites_own_proxy(issuer, accepted):
    def build():
        return Settings(_env_file=None, auth_provider="clerk", clerk_issuer=issuer, clerk_secret_key="test",
                        clerk_authorized_parties="https://resume.example.com")

    if accepted:
        assert build().clerk_issuer == issuer
    else:
        with pytest.raises(ValueError, match="HTTPS CLERK_ISSUER"):
            build()


def test_clerk_sign_in_ownership_and_account_deletion(client, monkeypatch):
    origin = "http://localhost:3000"
    issuer = "https://example.clerk.accounts.dev"
    alice, bob = (f"user_{uuid4().hex}" for _ in range(2))
    users = {alice, bob}
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setattr(settings, "auth_provider", "clerk")
    monkeypatch.setattr(settings, "clerk_issuer", issuer)
    monkeypatch.setattr(settings, "clerk_authorized_parties", origin)
    monkeypatch.setattr(clerk, "_jwks", lambda _: SimpleNamespace(
        get_signing_key_from_jwt=lambda _: SimpleNamespace(key=key.public_key())
    ))

    async def clerk_user_request(method, user_id):
        exists = user_id in users
        if method == "DELETE":
            users.discard(user_id)
        return exists

    monkeypatch.setattr(dependencies, "clerk_user_request", clerk_user_request)
    monkeypatch.setattr(auth, "clerk_user_request", clerk_user_request)

    def headers(user_id, **overrides):
        now = int(datetime.now(UTC).timestamp())
        claims = {
            "sub": user_id, "sid": "sess_test", "azp": origin, "iss": issuer,
            "iat": now, "nbf": now, "exp": now + 60, "fva": [0, -1], **overrides,
        }
        token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test"})
        return {"Authorization": f"Bearer {token}"}

    try:
        assert client.get("/sessions", headers=headers(alice, azp="https://other.example")).status_code == 401
        assert client.get("/sessions", headers=headers(alice, iss="https://other.example")).status_code == 401
        assert client.get("/sessions", headers=headers(alice, sts="pending")).status_code == 401
        assert client.get("/sessions", headers=headers(alice, exp=1)).status_code == 401
        assert client.post(
            "/auth/register", json={"email": "existing@example.com", "password": "password123"}
        ).status_code == 404

        signed_in = headers(alice)
        created = client.post("/sessions", json={"name": "Clerk test"}, headers=signed_in)
        assert created.status_code == 201
        session_id = created.json()["id"]
        assert client.get(f"/sessions/{session_id}", headers=signed_in).status_code == 200
        assert client.get(f"/sessions/{session_id}", headers=headers(bob)).status_code == 404

        with monkeypatch.context() as limits:
            limits.setattr(limiter, "enabled", True)
            limiter.reset()
            try:
                body = {"session_id": str(uuid4()), "content": "hi"}
                for _ in range(20):
                    assert client.post("/messages", json=body, headers=signed_in).status_code == 404
                assert client.post("/messages", json=body, headers=signed_in).status_code == 429
                assert client.post("/messages", json=body, headers=headers(bob)).status_code == 404
            finally:
                limiter.reset()

        assert client.delete("/auth/me", headers=headers(alice, fva=[20, -1])).status_code == 403
        assert client.delete("/auth/me", headers=signed_in).status_code == 204
        assert client.get("/sessions", headers=signed_in).status_code == 401
    finally:
        engine = create_engine(settings.database_url)
        with engine.begin() as connection:
            connection.execute(
                text("DELETE FROM users WHERE clerk_user_id IN (:alice, :bob)"),
                {"alice": alice, "bob": bob},
            )
        engine.dispose()
