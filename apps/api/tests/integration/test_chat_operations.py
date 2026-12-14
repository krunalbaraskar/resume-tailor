"""Changes asked for in chat beyond bullet lines: applied as checked operations, end to end."""

import json
import uuid
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from test_chat import chat
from test_resume_revisions import seed
from test_tailor_and_outputs import output_event

from resumepilot_api.adapters.fake_llm import decision_reply, fake_reply
from resumepilot_api.adapters.orm import Output, UploadedFile
from resumepilot_api.agent import prompts
from resumepilot_api.core.config import settings
from resumepilot_api.http.routers import chat as chat_router
from resumepilot_api.services import chat_facts

RESUME = {"header": {"name": "Ada Example"},
          "experience": [{"company": "Acme Robotics", "title": "Intern", "dates": "May 2024 -- Present",
                          "bullets": ["Built a control panel in React."]}],
          "projects": [{"name": "TinyKV", "bullets": ["Built a key-value store in Go."]}],
          "skills": [{"label": "Languages", "items": ["Python", "Go"]}]}


class Operator:
    """The assistant routes to "details"; the operations call returns the given operations."""

    def __init__(self, operations, **decision):
        self.operations, self.decision = operations, decision

    async def complete(self, **kwargs):
        if kwargs["system"] == prompts.ASSISTANT_SYSTEM:
            return decision_reply(task="tailor", edit="rewrite", **{"change": "details", **self.decision})
        if kwargs["system"] == prompts.OPERATIONS_SYSTEM:
            return json.dumps({"operations": self.operations})
        assert "Build a tailored resume" not in kwargs["messages"][-1]["content"], "a details change never regenerates it"
        return fake_reply(kwargs["system"], kwargs["messages"][-1]["content"])  # reading their notes


def op(**fields):
    return {"target": "", "field": "", "value": "", "values": [], "items": [], **fields}


def saved(output_id):
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        row = db.get(Output, uuid.UUID(output_id))
        result = row.resume, row.tex
    engine.dispose()
    return result


def test_sections_are_reordered_and_renamed_in_a_new_version(client, make_user, monkeypatch):
    llm = Operator([op(op="order_sections", values=["projects", "experience"]),
                    op(op="rename_section", target="experience", value="Experience")])
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, RESUME)
    events = chat(client, user, sid, "put projects above experience and call that section Experience")
    resume, tex = saved(output_event(events)["output_id"])
    assert resume["section_order"][:2] == ["projects", "experience"]
    assert tex.index(r"\section{Projects}") < tex.index(r"\section{Experience}")
    assert "Version 2 is ready" in "".join(data["text"] for event, data in events if event == "token")


def test_a_stated_fact_is_used_and_saved_to_a_file_they_can_see(client, make_user, monkeypatch):
    llm = Operator([op(op="set_field", target="W1", field="dates", value="May 2024 -- Aug 2024")], new_claim=True)
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    recorded = []

    async def record(user_id, session_id, facts):
        recorded.extend(facts)
        return True

    monkeypatch.setattr(chat_facts, "record_stated", record)
    user = make_user()
    sid = seed(client, user, RESUME)
    events = chat(client, user, sid, "my Acme internship ended in Aug 2024")
    resume, _ = saved(output_event(events)["output_id"])
    assert resume["experience"][0]["dates"] == "May 2024 -- Aug 2024"
    reply = "".join(data["text"] for event, data in events if event == "token")
    assert "told me" in reply and chat_facts.FILENAME in reply
    assert recorded and "Aug 2024" in recorded[0]


def test_an_invented_detail_changes_nothing(client, make_user, monkeypatch):
    llm = Operator([op(op="set_field", target="W1", field="title", value="Senior Staff Engineer")])
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, RESUME)
    events = chat(client, user, sid, "make my Acme title sound better")
    assert not any(event == "output" for event, _ in events)
    assert "didn't change anything" in "".join(data["text"] for event, data in events if event == "token")


def test_a_details_change_before_any_resume_exists_asks_to_build_first(client, make_user, monkeypatch):
    from test_chat import setup_session

    monkeypatch.setattr(chat_router, "get_llm", lambda: Operator([op(op="set_summary", value="Student.")]))
    user = make_user()
    sid = setup_session(client, user, jd="Backend Developer. Python required.")
    events = chat(client, user, sid, "add a summary at the top")
    assert not any(event == "output" for event, _ in events)
    assert "build it first" in "".join(data["text"] for event, data in events if event == "token")


def test_stated_facts_are_appended_to_one_file_in_the_session(client, make_user, monkeypatch):
    import asyncio

    monkeypatch.setattr(chat_facts, "process_file", lambda file_id: asyncio.sleep(0))
    user = make_user()
    sid = seed(client, user, RESUME)
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        owner = db.scalar(select(Output.user_id).where(Output.session_id == uuid.UUID(sid)))

    async def both():
        assert await chat_facts.record_stated(owner, uuid.UUID(sid), ["Acme dates: Aug 2024"])
        assert await chat_facts.record_stated(owner, uuid.UUID(sid), ["Certifications: AWS Cloud Practitioner"])

    asyncio.run(both())
    with Session(engine) as db:
        files = db.scalars(select(UploadedFile).where(UploadedFile.session_id == uuid.UUID(sid),
                                                      UploadedFile.filename == chat_facts.FILENAME)).all()
    engine.dispose()
    assert len(files) == 1  # replaced, not duplicated
    listed = client.get("/files", params={"session_id": sid}, headers=user.headers).json()
    assert [f["filename"] for f in listed].count(chat_facts.FILENAME) == 1
    text = (Path(settings.storage_dir) / str(owner) / f"{files[0].content_hash}.md").read_text(encoding="utf-8")
    assert "Acme dates: Aug 2024" in text and "AWS Cloud Practitioner" in text
