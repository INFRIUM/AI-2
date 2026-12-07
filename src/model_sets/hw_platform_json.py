"""Convert AI2 HW grade outputs (v3) into the platform JSON draft (docs/AI2_BACKEND_JSON_CONTRACT_v2_DRAFT.md).

Reads hw_summary.json and hw_grades.csv from one output folder and writes ai2_hw_platform.json there.
Grades and states are copied as-is; nothing is recomputed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

SCHEMA = "ai2-hw-grade-v2-draft"
LEVEL = {"정상": "NORMAL", "주의": "CAUTION", "경고": "WARNING", "위험": "DANGER"}
HELD_CODE = "HELD"
STATE = {"HW 적합": "HW_SUITABLE", "HW 부적합": "HW_UNSUITABLE", "데이터 부족": "DATA_SHORTAGE",
         "검증 미실시": "NOT_VALIDATED"}


def _num(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), 4)


def event(row) -> dict:
    code = LEVEL.get(row["grade"], HELD_CODE)
    return {
        "bridge": row["bridge"],
        "ai1_model": row["ai1_model"],
        "ai1_model_version": str(row["ai1_model_version"]),
        "experiment_id": row["experiment_id"],
        "window_start_us": int(row["window_start_us"]),
        "date": str(row["date"]),
        "ai1_role": row["ai1_role"],
        "score_ratio": _num(row["r"]),
        "risk_score": None if code == HELD_CODE else _num(row["score"]),
        "risk_level": code,
        "risk_level_ko": row["grade"],
        "reason": row["reason"],
    }


def display(models: list[dict], demo: bool) -> dict:
    if demo:
        return {"mode": "DEMO", "text": "합성 시연 (검증 아님)"}
    if any(m["hw_state_code"] == "HW_SUITABLE" for m in models):
        return {"mode": "GRADE", "text": "AI 위험등급 표시"}
    return {"mode": "HOLD", "text": "AI 판정 보류"}


def build(out_dir: Path) -> dict:
    s = json.loads((out_dir / "hw_summary.json").read_text())
    g = pd.read_csv(out_dir / "hw_grades.csv")
    demo = bool(s.get("demo", False))
    events = [event(r) for _, r in g.sort_values(["bridge", "date", "window_start_us"]).iterrows()]
    bridges = []
    for br in sorted({r["bridge"] for r in s["results"].values()}):
        models = [{"model_family": r["family"],
                   "ai1_model": k.split()[1] if len(k.split()) == 3 else None,
                   "ai1_model_version": k.split()[2] if len(k.split()) == 3 else None,
                   "hw_state": r["state"], "hw_state_code": STATE[r["state"]]}
                  for k, r in s["results"].items() if r["bridge"] == br]
        mine = [e for e in events if e["bridge"] == br and e["ai1_role"] != "train"]
        bridges.append({"bridge": br, "models": models, "display": display(models, demo),
                        "latest_event": mine[-1] if mine else None})
    return {
        "schema_version": SCHEMA,
        "demo": demo,
        "status": s["status"],
        "provenance": {k: s.get(k) for k in ("design", "design_sha256", "code_commit", "ai1_commit", "input_md5",
                                              "run_at")},
        "bridges": bridges,
        "events": events,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    doc = build(args.out_dir)
    path = args.out_dir / "ai2_hw_platform.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
