"""Deliver AI2 payloads to BE (contract 4-3): retry on network errors and 5xx, never on 400/401/409."""
from __future__ import annotations

import time
from typing import Callable

import httpx

from src.hw_realtime.core import Grader

MAX_BACKOFF = 60.0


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
        now = self.clock()
        for item in grader.due(now):
            code, text = self.post(item["payload"])
            resp = {"status": code, "body": text}
            if code in (200, 201):
                grader.mark(item["impact_event_id"], "sent", resp)
                out["sent"] += 1
            elif code is None or code >= 500:
                grader.mark(item["impact_event_id"], "pending", resp,
                            next_try=now + backoff(item["attempts"] + 1))
                out["retry"] += 1
            else:
                grader.mark(item["impact_event_id"], "failed", resp)
                out["failed"] += 1
        return out

    def send_status(self, payload: dict) -> int | None:
        """AI_STATUS is sent once; the next one comes in 10 s, so no retry."""
        if not self.enabled:
            return None
        code, _ = self.post(payload)
        return code
