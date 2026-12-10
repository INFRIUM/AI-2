"""Deliver AI2 payloads to BE (contract 4-3): retry on network errors and 5xx, never on 400/401/409."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import httpx

from src.hw_realtime.core import Grader

MAX_BACKOFF = 60.0
log = logging.getLogger("uvicorn.error")


def backoff(attempts: int) -> float:
    """1, 2, 4, 8 ... seconds, capped at 60 (attempts = tries already made, >= 1)."""
    return min(MAX_BACKOFF, 2.0 ** max(0, attempts - 1))


class BeSender:
    def __init__(self, url: str | None, token: str | None, client: httpx.Client | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.url = url
        self.client = client or httpx.Client(timeout=10.0)
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.clock = clock
        # flush runs from the per-event background task and the 1 s retry thread; one at a time,
        # so the same pending item is never posted twice.
        self._flush_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def post(self, payload: dict) -> tuple[int | None, str]:
        try:
            r = self.client.post(self.url, json=payload, headers=self.headers)
            return r.status_code, r.text[:500]
        except httpx.HTTPError as e:
            return None, f"{type(e).__name__}: {e}"[:500]

    def flush(self, grader: Grader) -> dict[str, int]:
        """Send every due GRADE_EVENT once. Returns counts by outcome."""
        out = {"sent": 0, "retry": 0, "failed": 0}
        if not self.enabled:
            return out
        with self._flush_lock:
            return self._flush(grader, out)

    def _flush(self, grader: Grader, out: dict[str, int]) -> dict[str, int]:
        now = self.clock()
        for item in grader.due(now):
            code, text = self.post(item["payload"])
            resp = {"status": code, "body": text}
            if code in (200, 201):
                grader.mark(item["impact_event_id"], "sent", resp)
                log.info("→ BE GRADE_EVENT %s 전송 완료 (%s)", item["impact_event_id"], code)
                out["sent"] += 1
            elif code is None or code >= 500:
                wait = backoff(item["attempts"] + 1)
                grader.mark(item["impact_event_id"], "pending", resp, next_try=now + wait)
                log.warning("→ BE GRADE_EVENT %s 실패 (%s), %.0f초 뒤 다시 보냄", item["impact_event_id"],
                            code or text[:80], wait)
                out["retry"] += 1
            else:
                grader.mark(item["impact_event_id"], "failed", resp)
                log.error("→ BE GRADE_EVENT %s 거절 (%s), 다시 보내지 않음: %s", item["impact_event_id"], code, text[:200])
                out["failed"] += 1
        return out

    def send_status(self, payload: dict) -> int | None:
        """AI_STATUS is sent once; the next one comes in 10 s, so no retry."""
        if not self.enabled:
            return None
        code, text = self.post(payload)
        bridge = payload["bridges"][0]["bridge_id"] if payload.get("bridges") else "?"
        (log.info if code == 200 else log.warning)("→ BE AI_STATUS %s (%s)", bridge, code or text[:80])
        return code
