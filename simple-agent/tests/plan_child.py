"""Started by test_planner as a separate process: an app writes a plan and runs it, and step 4 never finishes. The test kills this process with SIGKILL
(no clean shutdown, no chance to save anything) and then resumes the plan in a new app on the same database file."""
import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from agent.config import load_settings
from main import create_app

from .fakes import HashEmbeddings, ScriptedModel
from .test_planner import Brain, step_no


def main(db: str, marker: str, info: str) -> None:
    settings = load_settings()
    settings.database, settings.qdrant.collection = db, "child"
    brain = Brain()
    brain.handlers["step"] = lambda messages: (Path(marker).write_text("step 4 started") or time.sleep(300)) if step_no(messages) == 4 else brain.default_step(messages)
    c = TestClient(create_app(settings, llm=ScriptedModel(script=brain), embeddings=HashEmbeddings(), client=QdrantClient(":memory:")))
    tid = c.post("/api/threads").json()["id"]
    plan = c.post(f"/api/threads/{tid}/plan", json={"message": "Compare A and B"}).json()
    Path(info).write_text(json.dumps({"thread": tid, "plan": plan["id"]}))
    c.post(f"/api/threads/{tid}/plans/{plan['id']}/run")          # never returns: it is killed while step 4 sleeps


if __name__ == "__main__":
    main(*sys.argv[1:4])