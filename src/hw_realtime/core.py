"""Grade AI1 B2_RESULT and SHOCK_EVENT messages and persist the BE outbox.

Only results are kept (no raw or preprocessed data). The outbox file lets a restart keep duplicates stable:
the same impact_event_id is never re-graded, so BE always gets the same body (contract 4-3).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.hw_realtime.contract import (HELD_CODE, HELD_KO, LEVEL, SCHEMA_VERSION, STATE_CODE, Ai1Status, B2Result,
                                      ShockEvent, hold_text, utc_now)
from src.model_sets.a1_hw_risk import HELD, sha256
from src.model_sets.b2_hw_risk import grade as b2_grade
from src.model_sets.b2_hw_risk import risk_score as b2_score
from src.model_sets.hw_grade import git_commit, reason

ROOT = Path(__file__).resolve().parents[2]
DESIGN_DOC = ROOT / "docs/AI2_HW_GRADE_DESIGN_v3.md"
DETAIL = ["hold_reason", "ind_f1_hz", "ind_f2_hz", "ind_d_f1_pct", "ind_d_f2_pct", "ind_decay_s", "ind_peak_ratio1"]


def grade_one(r: float | None, held: bool) -> tuple[str, float | None]:
    """Same rule as v3 (src/model_sets/hw_grade.py grade_b2): threshold 1.0 on r."""
    if held or r is None:
        return HELD, None
    return b2_grade(r, 1.0), b2_score(r, 1.0)


def fingerprint(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_hw_states(summary_path: Path | None) -> dict[tuple[str, str], str]:
    """(bridge, ai1_model_version) -> v3 state from a v3 hw_summary.json. Missing -> NOT_VALIDATED."""
    if not summary_path or not Path(summary_path).exists():
        return {}
    s = json.loads(Path(summary_path).read_text())
    if s.get("demo"):
        return {}
    out = {}
    for key, r in s.get("results", {}).items():
        parts = key.split()
        if r.get("family") == "B2" and len(parts) == 3:
            out[(r["bridge"], parts[2])] = r["state"]
    return out


@dataclass
class Grader:
    runtime_dir: Path
    hw_states: dict[tuple[str, str], str] = field(default_factory=dict)
    clock: Callable[[], str] = utc_now

    def __post_init__(self):
        self.runtime_dir = Path(self.runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.runtime_dir / "ai2_outbox.json"
        self.lock = threading.Lock()
        self.items: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.provenance = {
            "ai2_code_commit": git_commit(),
            "grade_design": "docs/AI2_HW_GRADE_DESIGN_v3.md",
            "grade_design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        }

    # ------------------------------------------------------------ state
    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, ensure_ascii=False, indent=1))
        os.replace(tmp, self.path)

    def bridge_block(self, bridge_id: str, bridge: str, version: str, model: str, demo: bool) -> dict:
        state = "검증 미실시" if demo else self.hw_states.get((bridge, version), "검증 미실시")
        code = STATE_CODE[state]
        if demo:
            display = {"mode": "DEMO", "text": "합성 시연 (검증 아님)"}
        elif code == "HW_SUITABLE":
            display = {"mode": "GRADE", "text": "AI 위험등급 표시"}
        else:
            display = {"mode": "HOLD", "text": "AI 판정 보류"}
        return {"bridge_id": bridge_id, "bridge": bridge,
                "models": [{"model_family": "B2", "ai1_model": model, "ai1_model_version": version,
                            "hw_state": state, "hw_state_code": code}],
                "display": display}

    # ------------------------------------------------------------ B2_RESULT
    def accept_result(self, msg: B2Result, raw: dict) -> tuple[str, dict]:
        """Return ("new" | "duplicate" | "conflict", item)."""
        return self._enqueue(msg.impact_event_id, raw, lambda: self.grade_event(msg))

    def accept_shock(self, msg: ShockEvent) -> tuple[str, dict]:
        return self._enqueue(str(msg.shock_event_id), msg.model_dump(mode="json"),
                             lambda: self.shock_grade_event(msg))

    def _enqueue(self, event_id: str, raw: dict, make_payload: Callable[[], dict]) -> tuple[str, dict]:
        fp = fingerprint(raw)
        with self.lock:
            old = self.items.get(event_id)
            if old is not None:
                return ("duplicate" if old["input_fingerprint"] == fp else "conflict"), old
            item = {"impact_event_id": event_id, "input_fingerprint": fp,
                    "payload": make_payload(), "status": "pending", "attempts": 0,
                    "next_try": 0.0, "last_response": None}
            self.items[event_id] = item
            try:
                self._save()
            except OSError:
                del self.items[event_id]
                raise
            return "new", item

    def grade_event(self, m: B2Result) -> dict:
        held = m.hold or m.score_ratio is None
        g, score = grade_one(m.score_ratio, held)
        level = HELD_CODE if g == HELD else LEVEL[g]
        row = pd.Series({"grade": g, "hold_reason": m.hold_reason, "family": "B2", "r": m.score_ratio,
                         "score": score, "n_over_last3": None})
        event = {
            "impact_event_id": m.impact_event_id, "impact_at": m.impact_at, "judged_at": m.judged_at,
            "graded_at": self.clock(), "bridge_id": m.bridge_id, "bridge": m.bridge,
            "ai1_model": m.ai1_model, "ai1_model_version": m.ai1_model_version,
            "score_ratio": m.score_ratio,
            "risk_score": None if score is None else round(float(score), 4),
            "risk_level": level, "risk_level_ko": HELD_KO if g == HELD else g,
            "hold_code": m.hold_code or "",
            "hold_text": (hold_text(m.hold_code) or "AI① 점수 없음으로 판정 보류") if held else "",
            "reason": reason(row),
            **{k: getattr(m, k) for k in DETAIL},
        }
        return {
            "schema_version": SCHEMA_VERSION, "message_type": "GRADE_EVENT", "demo": m.demo,
            "provenance": {**self.provenance, "ai1_model_version": m.ai1_model_version,
                           "ai1_baseline_id": m.ai1_baseline_id},
            "bridges": [self.bridge_block(m.bridge_id, m.bridge, m.ai1_model_version, m.ai1_model, m.demo)],
            "events": [event],
        }

    def shock_grade_event(self, msg: ShockEvent) -> dict:
        grade, score = grade_one(msg.score_ratio, held=False)
        event = {
            "impact_event_id": str(msg.shock_event_id), "impact_at": msg.start_at,
            "judged_at": msg.judged_at, "graded_at": self.clock(),
            "bridge_id": msg.bridge_id, "bridge": msg.bridge,
            "ai1_model": msg.ai1_model, "ai1_model_version": msg.ai1_model_version,
            "score_ratio": msg.score_ratio, "risk_score": round(score, 4),
            "risk_level": LEVEL[grade], "risk_level_ko": grade,
            "hold_code": "", "hold_text": "",
            "reason": f"SHOCK {msg.top_sensor} peak {msg.max_peak_g:g}g / 임계 {msg.threshold_g:g}g",
        }
        bridge = {
            "bridge_id": msg.bridge_id, "bridge": msg.bridge,
            "models": [{
                "model_family": "SHOCK", "ai1_model": msg.ai1_model,
                "ai1_model_version": msg.ai1_model_version,
                "hw_state": "검증 미실시", "hw_state_code": "NOT_VALIDATED",
            }],
            "display": ({"mode": "DEMO", "text": "합성 시연 (검증 아님)"} if msg.demo
                        else {"mode": "GRADE", "text": "충격 감지"}),
        }
        return {
            "schema_version": SCHEMA_VERSION, "message_type": "GRADE_EVENT", "demo": msg.demo,
            "provenance": {**self.provenance, "ai1_model_version": msg.ai1_model_version},
            "bridges": [bridge], "events": [event],
        }

    # ------------------------------------------------------------ AI1_STATUS
    @staticmethod
    def status_payload(m: Ai1Status) -> dict:
        return {"schema_version": SCHEMA_VERSION, "message_type": "AI_STATUS", "demo": m.demo,
                "bridges": [{"bridge_id": m.bridge_id, "bridge": m.bridge, "ai_status_at": m.status_at,
                             "ai1_state": m.ai1_state}],
                "events": []}

    # ------------------------------------------------------------ delivery bookkeeping
    def due(self, now: float) -> list[dict]:
        with self.lock:
            return [dict(i) for i in self.items.values() if i["status"] == "pending" and i["next_try"] <= now]

    def mark(self, impact_event_id: str, status: str, response: Any, next_try: float | None = None) -> None:
        with self.lock:
            i = self.items[impact_event_id]
            i["attempts"] += 1
            i["status"] = status
            i["last_response"] = response
            if next_try is not None:
                i["next_try"] = next_try
            self._save()

    def counts(self) -> dict[str, int]:
        with self.lock:
            out: dict[str, int] = {}
            for i in self.items.values():
                out[i["status"]] = out.get(i["status"], 0) + 1
            return out
