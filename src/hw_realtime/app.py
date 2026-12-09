"""AI2 realtime receiver for AI1 messages (contract v2 section 3).

Run (settings by environment variable, values given by messenger, never committed):
    AI2_INGEST_TOKEN=<AI1 -> AI2 token> AI2_BE_INGEST_URL=<BE url> AI2_BE_TOKEN=<BE token> \
    .venv/bin/python -m uvicorn --factory src.hw_realtime.app:create_app --host 0.0.0.0 --port 8003
Optional: AI2_RUNTIME_DIR (default .ai2_runtime), AI2_HW_STATE_FILE (v3 hw_summary.json for real HW).
Without AI2_BE_INGEST_URL, graded results stay in the outbox file (dry run).
"""
from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.hw_realtime.contract import Ai1Status, B2Result
from src.hw_realtime.core import ROOT, Grader, load_hw_states
from src.hw_realtime.sender import BeSender

PATH = "/api/v1/ai1/b2-messages"


def create_app(grader: Grader | None = None, sender: BeSender | None = None, token: str | None = None,
               retry_loop: bool = True) -> FastAPI:
    token = token if token is not None else os.environ.get("AI2_INGEST_TOKEN")
    grader = grader or Grader(Path(os.environ.get("AI2_RUNTIME_DIR", ROOT / ".ai2_runtime")),
                              load_hw_states(Path(p)) if (p := os.environ.get("AI2_HW_STATE_FILE")) else {})
    sender = sender or BeSender(os.environ.get("AI2_BE_INGEST_URL"), os.environ.get("AI2_BE_TOKEN"))
    stop = threading.Event()

    def loop():
        while not stop.wait(1.0):
            sender.flush(grader)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        t = threading.Thread(target=loop, daemon=True) if retry_loop and sender.enabled else None
        if t:
            t.start()
        yield
        stop.set()

    app = FastAPI(title="AI2 HW realtime grading", lifespan=lifespan)
    app.state.grader, app.state.sender = grader, sender

    @app.post(PATH)
    async def receive(request: Request, background: BackgroundTasks,
                      authorization: str | None = Header(default=None)) -> Any:
        if not token or authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="invalid token")
        try:
            raw = await request.json()
        except Exception:
            raise HTTPException(status_code=422, detail="body must be JSON")
        kind = raw.get("message_type") if isinstance(raw, dict) else None
        try:
            if kind == "B2_RESULT":
                msg = B2Result.model_validate(raw)
            elif kind == "AI1_STATUS":
                msg = Ai1Status.model_validate(raw)
            else:
                raise HTTPException(status_code=422, detail="message_type must be B2_RESULT or AI1_STATUS")
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=[{"field": ".".join(map(str, x["loc"])), "msg": x["msg"]}
                                                         for x in e.errors()])
        if kind == "AI1_STATUS":
            background.add_task(sender.send_status, grader.status_payload(msg))
            return JSONResponse(status_code=200, content={"status": "received", "message_type": kind})
        outcome, item = grader.accept_result(msg, raw)
        if outcome == "new":
            background.add_task(sender.flush, grader)
        event = item["payload"]["events"][0]
        return JSONResponse(status_code=201 if outcome == "new" else 200, content={
            "status": "received", "duplicate": outcome != "new", "conflict": outcome == "conflict",
            "impact_event_id": msg.impact_event_id, "risk_level": event["risk_level"],
            "risk_score": event["risk_score"], "delivery": item["status"]})

    @app.get("/api/v1/ai2/health")
    async def health() -> dict:
        return {"status": "ok", "be_enabled": sender.enabled, "outbox": grader.counts()}

    return app

