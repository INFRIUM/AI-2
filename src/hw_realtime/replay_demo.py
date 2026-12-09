"""Turn AI1 synthetic demo results (common CSV) into contract v2 B2_RESULT messages and optionally replay them.

Demo only (demo: true). impact_event_id is a stable UUID5 of experiment_id + window_start_us, and impact_at is a
made-up clock time (date 09:00 UTC + 60 s per impact, in file order), because the demo CSV has no absolute time.

    .venv/bin/python -m src.hw_realtime.replay_demo --data-dir data/raw/ai1_hw_demo_5104184 \
        --out results/model_sets/hw_demo/ai1_b2_messages_demo.jsonl
    .venv/bin/python -m src.hw_realtime.replay_demo --data-dir ... --post http://127.0.0.1:8003/api/v1/ai1/b2-messages \
        --token <AI2_INGEST_TOKEN>
"""
from __future__ import annotations

import argparse
import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

from src.hw_realtime.contract import B2Result

NAMESPACE = uuid.UUID("6f1d2c3a-6a8e-4c39-9a51-2b7d8e0f4a10")
DEMO_BRIDGE_ID = {"BOX": "DEMO_BOX", "TRUSS": "DEMO_TRUSS"}
IND = ["ind_f1_hz", "ind_f2_hz", "ind_d_f1_pct", "ind_d_f2_pct", "ind_decay_s", "ind_peak_ratio1"]


def _z(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _str(v) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def build(data_dir: Path) -> list[dict]:
    res = pd.read_csv(data_dir / "ai1_results.csv", low_memory=False)
    lab = pd.read_csv(data_dir / "experiment_labels.csv")
    on = ["experiment_id", "window_start_us"] if "window_start_us" in lab else ["experiment_id"]
    d = res.merge(lab[on + ["bridge", "date"]], on=on, how="left", validate="many_to_one")
    d = d[d["ai1_model"].astype(str).str.startswith("B2")]
    d = d.sort_values(["date", "bridge", "experiment_id", "window_start_us"]).reset_index(drop=True)
    d["k"] = d.groupby(["date", "bridge"]).cumcount()
    msgs = []
    for _, r in d.iterrows():
        impact = datetime.fromisoformat(f"{r['date']}T09:00:00+00:00") + timedelta(seconds=60 * int(r["k"]))
        key = f"{r['experiment_id']}|{int(r['window_start_us'])}"
        hold = str(r.get("hold")).strip().lower() in ("true", "1")
        ratio = _num(r.get("score_ratio"))
        m = {
            "message_type": "B2_RESULT",
            "message_id": f"demo-{uuid.uuid5(NAMESPACE, key + '|msg')}",
            "impact_event_id": str(uuid.uuid5(NAMESPACE, key)),
            "impact_at": _z(impact),
            "bridge_id": DEMO_BRIDGE_ID[str(r["bridge"]).upper()],
            "bridge": str(r["bridge"]).upper(),
            "judged_at": _z(impact + timedelta(seconds=32)),
            "ai1_model": r["ai1_model"],
            "ai1_model_version": str(r["ai1_model_version"]),
            "ai1_baseline_id": _str(r.get("ai1_baseline_id")) or "demo",
            "score_ratio": ratio,
            "anomaly_score": _num(r.get("anomaly_score")),
            "ai1_threshold": _num(r.get("ai1_threshold")),
            "ai1_anomaly": bool(ratio is not None and ratio > 1),
            "hold": hold,
            "hold_code": _str(r.get("hold_code")),
            "hold_reason": _str(r.get("hold_reason")),
            **{k: _num(r.get(k)) for k in IND},
            "top_sensor": _str(r.get("top_sensor")) or None,
            "demo": True,
            "source": {"experiment_id": r["experiment_id"], "window_start_us": int(r["window_start_us"]),
                       "ai1_role": _str(r.get("ai1_role"))},
        }
        B2Result.model_validate(m)
        msgs.append(m)
    return msgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--post", help="AI2 receiver URL")
    ap.add_argument("--token")
    args = ap.parse_args(argv)
    msgs = build(args.data_dir)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in msgs))
        print(f"{len(msgs)} messages -> {args.out}")
    if args.post:
        counts: dict[int, int] = {}
        with httpx.Client(timeout=10.0) as c:
            for m in msgs:
                code = c.post(args.post, json=m, headers={"Authorization": f"Bearer {args.token}"}).status_code
                counts[code] = counts.get(code, 0) + 1
        print("responses:", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
