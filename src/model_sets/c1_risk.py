"""AI2 risk design v1 for model C1 (Vanersborg opening-load strain).

Design: docs/AI2_C1_RISK_DESIGN_v1.md. Run once; refuses to rerun if the summary exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/ai1_common_7d70a87"
OUT_DIR = ROOT / "results/model_sets/c1"
DESIGN_DOC = ROOT / "docs/AI2_C1_RISK_DESIGN_v1.md"

MODEL = "C1_VAN_OPENING_STRAIN"
MD5 = {
    "ai1_results.csv": "ee324333d6b9b270470352b6d27fa2e6",
    "experiment_labels.csv": "a00ba8ac74c805b5b54eaf4cfac7bf14",
}
KEY = ["ai1_model", "ai1_model_version", "experiment_id", "window_start_us"]

# section 2: paper rule (Z > 2 caution, Z > 3 alarm); danger undefined
B_CAUTION, B_WARNING = 2.0, 3.0
# section 3: score
SLOPE_WARNING = 23.0  # points per sigma above 3 sigma
SCORE_CAP = 79.0
HELD = "판정 보류"
STATUS = "개발 시험 (AI① 요약을 본 뒤 설계, 등급 경계는 논문 기준만 사용)"

GROUP_RULES = [
    ("기준", "train", {"PRE"}),
    ("임계값", "calib", {"PRE"}),
    ("정상 오경보", "test_normal", {"PRE"}),
    ("손상 탐지", "damage", {"POST"}),
    ("파단 중", "damage", {"DUR"}),
]


class InputError(RuntimeError):
    pass


def score(z: float) -> float | None:
    if z is None or pd.isna(z):
        return None
    z = abs(z)
    if z <= B_WARNING:
        return float(np.interp(z, [0.0, B_CAUTION, B_WARNING], [0.0, 26.0, 49.0]))
    return float(min(49.0 + SLOPE_WARNING * (z - B_WARNING), SCORE_CAP))


def grade_of(z: float) -> str:
    if z is None or pd.isna(z):
        return HELD
    z = abs(z)
    if z <= B_CAUTION:
        return "정상"
    if z <= B_WARNING:
        return "주의"
    return "경고"


def grade(z: float, hold: bool = False) -> str:
    return HELD if hold else grade_of(z)


def reason(row) -> str:
    if row["grade"] == HELD:
        why = row.get("hold_reason")
        return "판정 보류: " + (str(why) if isinstance(why, str) and why else "Z 값 없음")
    z = row["z"]
    detail = (f"Z_SG9 {row['z_sg9']:.3g}, Z_SG10 {row['z_sg10']:.3g}"
              if pd.notna(row["z_sg9"]) or pd.notna(row["z_sg10"]) else "센서별 Z 없음")
    top = row.get("top_sensor") or "-"
    g = row["grade"]
    if g == "정상":
        edge = f"논문 주의 기준 {B_CAUTION:g}σ 이하"
    elif g == "주의":
        edge = f"논문 주의 기준 {B_CAUTION:g}σ 초과, 경보 기준 {B_WARNING:g}σ 이하"
    else:
        edge = f"논문 경보 기준 {B_WARNING:g}σ 초과 (위험 경계 미정)"
    return f"재하 응답 Z {z:.3g}σ ({top}; {detail}): {edge} → 점수 {row['score']:.1f}"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_group(role: str, state: str) -> str | None:
    for name, r, states in GROUP_RULES:
        if role == r and state in states:
            return name
    return None


def to_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1")).astype(bool)


def load(data_dir: Path, check_md5: bool = True) -> pd.DataFrame:
    if check_md5:
        for name, want in MD5.items():
            got = md5(data_dir / name)
            if got != want:
                raise InputError(f"{name} MD5 {got} != {want}")
    res = pd.read_csv(data_dir / "ai1_results.csv", low_memory=False)
    lab = pd.read_csv(data_dir / "experiment_labels.csv")
    c1 = res[res["ai1_model"] == MODEL].copy()
    if c1.empty:
        raise InputError("no C1 rows")
    if c1.duplicated(KEY).any():
        raise InputError("duplicate keys")
    out = c1.merge(lab[["experiment_id", "source_record", "damage_state"]],
                   on="experiment_id", how="left", validate="many_to_one")
    if out["damage_state"].isna().any():
        raise InputError("experiment_id missing in labels")
    return out


def grade_frame(c1: pd.DataFrame) -> pd.DataFrame:
    w = c1[KEY + ["ai1_role", "damage_state", "source_record", "top_sensor", "hold_reason"]].copy()
    w["z"] = pd.to_numeric(c1["anomaly_score"], errors="coerce")
    w["z_sg9"] = pd.to_numeric(c1["ind_z_sg9"], errors="coerce")
    w["z_sg10"] = pd.to_numeric(c1["ind_z_sg10"], errors="coerce")
    w["hold"] = to_bool(c1["hold"])
    anomaly = c1["ai1_anomaly"]
    w["ai1_anomaly"] = anomaly.where(anomaly.isna(), to_bool(anomaly))
    w["score"] = [None if (h or pd.isna(z)) else score(z) for z, h in zip(w["z"], w["hold"])]
    w["grade"] = [grade(z, h) for z, h in zip(w["z"], w["hold"])]
    w["grade_ignoring_hold"] = [grade_of(z) for z in w["z"]]
    w["group"] = [assign_group(r, s) for r, s in zip(w["ai1_role"], w["damage_state"])]
    w["reason"] = w.apply(reason, axis=1)
    w["status"] = STATUS
    return w


def rate(mask: pd.Series, judged: pd.Series) -> dict:
    n = int(judged.sum())
    k = int((mask & judged).sum())
    return {"k": k, "n": n, "rate": (k / n) if n else None}


def evaluate(w: pd.DataFrame) -> dict:
    judged = w["grade"] != HELD
    warn = w["grade"] == "경고"
    caution_up = w["grade"].isin(["주의", "경고"])
    normal = w["group"] == "정상 오경보"
    damage = w["group"] == "손상 탐지"

    fa = rate(warn & normal, judged & normal)
    det = rate(warn & damage, judged & damage)

    has_z = w["z"].notna()
    fa_incl = rate((w["grade_ignoring_hold"] == "경고") & normal, has_z & normal)

    def med(mask):
        v = pd.to_numeric(w.loc[mask & judged, "score"], errors="coerce").dropna()
        return float(v.median()) if len(v) else None

    m = {"정상": med(normal), "진전 후": med(damage)}
    order = None if None in m.values() else bool(m["정상"] < m["진전 후"])

    dist = (w.assign(key=w["group"].fillna("-") + " / " + w["damage_state"])
             .groupby("key")["grade"].value_counts().unstack(fill_value=0))
    dist = {k: {g: int(v) for g, v in row.items()} for k, row in dist.iterrows()}

    a1 = w["ai1_anomaly"]
    known = a1.notna() & judged
    c1_ = fa["rate"] is not None and fa["rate"] <= 0.05
    c2 = det["rate"] is not None and det["rate"] >= 0.80
    c3 = bool(order)
    return {
        "1_false_alarm_warning": {**fa, "limit": 0.05, "pass": c1_},
        "2_detection_warning": {**det, "limit": 0.80, "pass": c2},
        "3_order": {"medians": m, "pass": c3},
        "4_grade_distribution": dist,
        "5_ai1_agreement": {
            "ai1_true_ai2_not_warning": int((known & (a1 == True) & ~warn).sum()),  # noqa: E712
            "ai1_false_ai2_warning": int((known & (a1 == False) & warn).sum()),  # noqa: E712
        },
        "report_caution_or_above": {
            "false_alarm": rate(caution_up & normal, judged & normal),
            "detection": rate(caution_up & damage, judged & damage),
        },
        "report_false_alarm_including_held": fa_incl,
        "report_during_break": w.loc[w["group"] == "파단 중", ["experiment_id", "z", "grade"]].to_dict("records"),
        "held": int((~judged).sum()),
        "danger_boundary": "미정 (논문에 없음)",
        "decision": "개발 시험 통과" if (c1_ and c2 and c3) else "개발 시험 통과 못 함",
    }


def score_consistency(c1: pd.DataFrame) -> int:
    z = pd.to_numeric(c1["anomaly_score"], errors="coerce")
    alt = pd.concat([pd.to_numeric(c1["ind_z_sg9"], errors="coerce").abs(),
                     pd.to_numeric(c1["ind_z_sg10"], errors="coerce").abs()], axis=1).max(axis=1)
    both = z.notna() & alt.notna()
    return int(((z - alt).abs() > 1e-3)[both].sum())


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if pd.isna(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, check_md5: bool = True) -> dict:
    summary_path = out_dir / "c1_summary.json"
    if summary_path.exists():
        raise SystemExit(f"already run: {summary_path}")
    c1 = load(data_dir, check_md5)
    w = grade_frame(c1)
    result = evaluate(w)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = KEY + ["ai1_role", "group", "damage_state", "source_record", "z", "z_sg9", "z_sg10",
                  "score", "grade", "grade_ignoring_hold", "reason", "ai1_anomaly", "status"]
    w[cols].to_csv(out_dir / "c1_grades.csv", index=False, lineterminator="\n")
    summary = {
        "design": "docs/AI2_C1_RISK_DESIGN_v1.md",
        "design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        "code_commit": git_commit(),
        "input_md5": {n: md5(data_dir / n) for n in MD5},
        "rows": int(len(w)),
        "score_mismatch_rows": score_consistency(c1),
        "status": STATUS,
        "result": _jsonable(result),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    s = run(args.data_dir, args.out_dir)
    r = s["result"]
    print(f"false alarm {r['1_false_alarm_warning']}, detection {r['2_detection_warning']}, "
          f"order {r['3_order']['pass']}")
    print(r["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
