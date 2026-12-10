"""Message models and fixed tables of contract v2 (docs/AI2_BACKEND_JSON_CONTRACT_v2.md)."""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "ai2-hw-grade-v2"
UTC_MS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")

LEVEL = {"정상": "NORMAL", "주의": "CAUTION", "경고": "WARNING", "위험": "DANGER"}
HELD_CODE = "HELD"
HELD_KO = "판정 보류"

# Contract section 6.
HOLD_TEXT = {
    "SHORT_DECAY": "자유 진동이 짧아 판정 보류",
    "RETAP": "재충격으로 판정 보류",
    "BAND_EDGE": "진동수 범위 끝이라 판정 보류",
    "WEAK_PEAK": "진동 신호가 약해 판정 보류",
    "MISSING": "데이터 누락으로 판정 보류",
    "SATURATION": "센서 포화로 판정 보류",
    "INSUFFICIENT_DAYS": "정상 기준 데이터 부족으로 판정 보류",
}

# Contract section 5 (v3 states).
STATE_CODE = {"HW 적합": "HW_SUITABLE", "HW 부적합": "HW_UNSUITABLE", "데이터 부족": "DATA_SHORTAGE",
              "검증 미실시": "NOT_VALIDATED"}


def hold_text(code: str) -> str:
    parts = [c.strip() for c in (code or "").split(";") if c.strip()]
    return ", ".join(HOLD_TEXT.get(c, f"판정 보류 (코드: {c})") for c in parts)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _utc(v: str) -> str:
    if not isinstance(v, str) or not UTC_MS.match(v):
        raise ValueError("ISO 8601 UTC with Z required, e.g. 2026-12-15T05:12:30.123Z")
    datetime.fromisoformat(v.replace("Z", "+00:00"))
    return v


class _Base(BaseModel):
    model_config = ConfigDict(extra="allow")

    message_id: str
    bridge_id: str
    bridge: Literal["BOX", "TRUSS"]
    demo: bool

    @field_validator("message_id", "bridge_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class B2Result(_Base):
    message_type: Literal["B2_RESULT"]
    impact_event_id: str
    impact_at: str
    judged_at: str
    ai1_model: str
    ai1_model_version: str
    ai1_baseline_id: str
    score_ratio: float | None
    anomaly_score: float | None
    ai1_threshold: float | None
    ai1_anomaly: bool
    hold: bool
    hold_code: str = ""
    hold_reason: str | None = None
    ind_f1_hz: float | None = None
    ind_f2_hz: float | None = None
    ind_d_f1_pct: float | None = None
    ind_d_f2_pct: float | None = None
    ind_decay_s: float | None = None
    ind_peak_ratio1: float | None = None
    top_sensor: str | None = None

    @field_validator("impact_at", "judged_at")
    @classmethod
    def _time(cls, v: str) -> str:
        return _utc(v)

    @field_validator("impact_event_id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("score_ratio")
    @classmethod
    def _ratio(cls, v: float | None) -> float | None:
        if v is not None and (not math.isfinite(v) or v < 0):
            raise ValueError("score_ratio must be finite and >= 0 or null")
        return v


class ShockEvent(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="allow")

    message_type: Literal["SHOCK_EVENT"]
    shock_event_id: UUID
    bridge: Literal["BOX", "TRUSS"]
    bridge_id: str = Field(pattern=r"\S")
    start_at: str
    end_at: str
    judged_at: str
    duration_s: float = Field(gt=0)
    max_peak_g: float = Field(ge=0)
    threshold_g: float = Field(gt=0)
    score_ratio: float = Field(ge=0)
    top_sensor: Literal["S1", "S2"]
    ai1_model: Literal["SHOCK"]
    ai1_model_version: str = Field(pattern=r"\S")
    demo: bool

    _times = field_validator("start_at", "end_at", "judged_at")(_utc)

    @model_validator(mode="after")
    def check_interval(self):
        if datetime.fromisoformat(self.end_at) < datetime.fromisoformat(self.start_at):
            raise ValueError("end_at precedes start_at")
        return self


class Ai1Status(_Base):
    message_type: Literal["AI1_STATUS"]
    status_at: str
    ai1_state: Literal["OK", "BASELINE_COLLECTING", "ERROR"]
    ai1_model_version: str
    last_impact_event_id: str | None = None
    last_impact_at: str | None = None

    @field_validator("status_at")
    @classmethod
    def _time(cls, v: str) -> str:
        return _utc(v)
