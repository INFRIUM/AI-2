"""AI2 realtime receiver for AI1 messages (contract v2 section 3).

Run (settings by environment variable, values given by messenger, never committed):
    AI2_INGEST_TOKEN=<AI1 -> AI2 token> AI2_BE_INGEST_URL=<BE url> AI2_BE_TOKEN=<BE token> \
    .venv/bin/python -m uvicorn --factory src.hw_realtime.app:create_app --host 0.0.0.0 --port 8003
Optional: AI2_RUNTIME_DIR (default .ai2_runtime), AI2_HW_STATE_FILE (v3 hw_summary.json for real HW).
Without AI2_BE_INGEST_URL, graded results stay in the outbox file (dry run).
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.hw_realtime.contract import Ai1Status, B2Result, ShockEvent
from src.hw_realtime.core import ROOT, Grader, load_hw_states
from src.hw_realtime.sender import BeSender

PATH = "/api/v1/ai1/b2-messages"
log = logging.getLogger("uvicorn.error")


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
            log.warning("AI① 요청 거절: 토큰 없음 또는 불일치 (401)")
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
            elif kind == "SHOCK_EVENT":
                msg = ShockEvent.model_validate(raw)
            else:
                raise HTTPException(status_code=422, detail="unknown message_type")
        except ValidationError as e:
            log.warning("AI① 요청 거절: 형식 오류 (422) %s", "; ".join(".".join(map(str, x["loc"])) for x in e.errors()))
            raise HTTPException(status_code=422, detail=[{"field": ".".join(map(str, x["loc"])), "msg": x["msg"]}
                                                         for x in e.errors()])
        if kind == "SHOCK_EVENT":
            event_id = str(msg.shock_event_id)
            payload = msg.model_dump_json()
            try:
                with closing(sqlite3.connect(grader.runtime_dir / "shock_events.sqlite3")) as db, db:
                    db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                    new = db.execute("INSERT INTO events VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                                     (event_id, payload)).rowcount == 1
                    if not new:
                        stored, = db.execute("SELECT payload FROM events WHERE id = ?", (event_id,)).fetchone()
                        if ShockEvent.model_validate_json(stored) != msg:
                            raise HTTPException(status_code=409, detail="conflicting shock_event_id")
                outcome, item = grader.accept_shock(msg)
            except (sqlite3.Error, OSError):
                log.exception("SHOCK_EVENT storage failed")
                raise HTTPException(status_code=503, detail="shock storage unavailable")
            if outcome == "conflict":
                raise HTTPException(status_code=409, detail="conflicting impact_event_id")
            if outcome == "new":
                background.add_task(sender.flush, grader)
            event = item["payload"]["events"][0]
            log.info("AI① SHOCK_EVENT %s %s r=%s → %s (%s)", msg.bridge_id, event_id,
                     msg.score_ratio, event["risk_level"], outcome)
            return JSONResponse(status_code=201 if outcome == "new" else 200, content={
                "status": "received", "duplicate": outcome == "duplicate", "shock_event_id": event_id,
                "risk_level": event["risk_level"], "risk_score": event["risk_score"], "delivery": item["status"]})
        if kind == "AI1_STATUS":
            log.info("AI① AI1_STATUS  %s %s %s", msg.bridge_id, msg.ai1_state, msg.status_at)
            background.add_task(sender.send_status, grader.status_payload(msg))
            return JSONResponse(status_code=200, content={"status": "received", "message_type": kind})
        outcome, item = grader.accept_result(msg, raw)
        if outcome == "new":
            background.add_task(sender.flush, grader)
        event = item["payload"]["events"][0]
        log.info("AI① B2_RESULT   %s %s impact_at=%s r=%s → %s %s (%s)", msg.bridge_id, msg.impact_event_id,
                 msg.impact_at, msg.score_ratio, event["risk_level"],
                 "점수 없음" if event["risk_score"] is None else f"{event['risk_score']:.1f}점",
                 {"new": "새로 받음", "duplicate": "중복", "conflict": "같은 ID 다른 내용"}[outcome])
        return JSONResponse(status_code=201 if outcome == "new" else 200, content={
            "status": "received", "duplicate": outcome != "new", "conflict": outcome == "conflict",
            "impact_event_id": msg.impact_event_id, "risk_level": event["risk_level"],
            "risk_score": event["risk_score"], "delivery": item["status"]})

    @app.get("/api/v1/ai2/health")
    async def health() -> dict:
        return {"status": "ok", "be_enabled": sender.enabled, "outbox": grader.counts()}

    return app

