import asyncio
import os
import sys
import tempfile
import uuid

# Must be set before the app's settings are imported: fast fake embeddings, and a
# throwaway folder for uploaded files so tests never touch real storage.
os.environ["EMBEDDER_PROVIDER"] = "hash"
os.environ["LLM_PROVIDER"] = "fake"  # tests must never call the real API
os.environ["LLM_MODE"] = "auto"  # ignore local-only defaults in the developer .env
os.environ["LOCAL_LLM_MODEL"] = ""  # local adapters are explicitly injected by tests
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""
os.environ["COMPILER_PROVIDER"] = "fake"  # tests must not need LaTeX installed
os.environ["RATE_LIMIT_ENABLED"] = "false"  # only test_rate_limit.py turns it on
os.environ["QA_MAX_DISTANCE"] = "2.0"  # hash embeddings aren't meaningful; relevance tests set it
os.environ["GUARD_BLOCKLIST_EXTRA"] = ""
# A developer's .env.clerk switches the app to Clerk; tests sign in with local accounts and
# test_clerk_auth.py turns Clerk on for itself.
os.environ["AUTH_PROVIDER"] = "legacy"
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="resumepilot-test-storage-")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from resumepilot_api.core.config import settings

# psycopg async can't use Windows' default Proactor loop (see core/loop.py).
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from resumepilot_api.main import app

TEST_EMAIL_PREFIX = "pytest-"
TEST_EMAIL_DOMAIN = "@example.com"


@pytest.fixture(scope="session")
def client():
    # One client (= one event loop) for the whole run, so the DB pool stays valid.
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session", autouse=True)
def cleanup_test_users():
    """Tests use the dev database; delete the users they created afterwards.

    Deleting a user cascades to their sessions, files and chunks.
    """
    yield
    engine = create_engine(settings.database_url)
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM users WHERE email LIKE :pat"),
            {"pat": f"{TEST_EMAIL_PREFIX}%{TEST_EMAIL_DOMAIN}"},
        )
    engine.dispose()


class AuthedUser:
    def __init__(self, client: TestClient, email: str, token: str):
        self.email = email
        self.headers = {"Authorization": f"Bearer {token}"}


@pytest.fixture
def make_user(client):
    """Factory: registers a fresh user and returns their auth headers."""

    def _make() -> AuthedUser:
        email = f"{TEST_EMAIL_PREFIX}{uuid.uuid4().hex[:12]}{TEST_EMAIL_DOMAIN}"
        password = "supersecret1"
        r = client.post("/auth/register", json={"email": email, "password": password})
        assert r.status_code == 201, r.text
        r = client.post("/auth/login", data={"username": email, "password": password})
        assert r.status_code == 200, r.text
        return AuthedUser(client, email, r.json()["access_token"])

    return _make
