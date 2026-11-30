"""AI2 risk design v1 for model B2 (Old ADA free-decay natural frequency).

Design: docs/AI2_B2_RISK_DESIGN_v1.md. Run once; refuses to rerun if the summary exists.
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
DATA_DIR = ROOT / "data/raw/ai1_common_3b377ce"
OUT_DIR = ROOT / "results/model_sets/b2"
DESIGN_DOC = ROOT / "docs/AI2_B2_RISK_DESIGN_v1.md"

MODEL = "B2_OLDADA_FREEDECAY_FREQ"
MD5 = {
    "ai1_results.csv": "b229e61968e2e026c4669b8001903390",
    "experiment_labels.csv": "a00ba8ac74c805b5b54eaf4cfac7bf14",
}
KEY = ["ai1_model", "ai1_model_version", "experiment_id", "window_start_us"]

# section 2: r [%] -> score
ANCHOR_R = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
ANCHOR_SCORE = np.array([0.0, 26.0, 49.0, 79.0, 100.0])
# section 3: grade boundaries on r
B_CAUTION, B_WARNING, B_DANGER = 1.0, 2.0, 3.0
GRADES = ("정상", "주의", "경고", "위험")
HELD = "판정 보류"
STATUS = "개발 시험 (AI① 요약을 본 뒤 설계, 독립 검증 아님)"

# section 4
GROUP_RULES = [
    ("기준", "train", {"INT"}),
    ("임계값", "calib", {"INT"}),
    ("정상 오경보", "test_normal", {"INT"}),
    ("정상 오경보", "report", {"INT"}),
    ("손상 탐지", "damage", {"DMG1", "DMG2", "DMG3"}),
    ("복구", "report", {"RCV"}),
]


class InputError(RuntimeError):
    pass


def score(r: float) -> float | None:
    if r is None or pd.isna(r):
        return None
    return float(np.clip(np.interp(abs(r), ANCHOR_R, ANCHOR_SCORE), 0, 100))


def grade(r: float, hold: bool = False) -> str:
    if hold or r is None or pd.isna(r):
        return HELD
    r = abs(r)
    if r <= B_CAUTION:
        return "정상"
    if r <= B_WARNING:
        return "주의"
    if r <= B_DANGER:
        return "경고"
    return "위험"


def reason(row) -> str:
    if row["grade"] == HELD:
        why = row.get("hold_reason")
        return "판정 보류: " + (str(why) if isinstance(why, str) and why else "고유진동수 변화율 없음")
    r = row["r"]
    detail = f"Δf1 {row['d_f1']:.3g}%, Δf2 {row['d_f2']:.3g}%" if pd.notna(row["d_f1"]) else "Δf 값 없음"
    top = row.get("top_sensor") or "-"
    g = row["grade"]
    if g == "정상":
        edge = f"주의 경계 {B_CAUTION:g}% 이하"
    elif g == "주의":
        edge = f"주의 경계 {B_CAUTION:g}% 초과, 경고 경계 {B_WARNING:g}% 이하"
    elif g == "경고":
        edge = f"경고 경계 {B_WARNING:g}% 초과, 위험 경계 {B_DANGER:g}% 이하"
    else:
        edge = f"위험 경계 {B_DANGER:g}% 초과"
    return f"고유진동수 변화 {r:.3g}% ({top}; {detail}): {edge} → 점수 {row['score']:.1f}"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_group(role: str, state: str) -> str | None:
    for name, r, states in GROUP_RULES:
        if role == r and state in states:
            return name
    return None


def load(data_dir: Path, check_md5: bool = True) -> pd.DataFrame:
    if check_md5:
        for name, want in MD5.items():
            got = md5(data_dir / name)
            if got != want:
                raise InputError(f"{name} MD5 {got} != {want}")
    res = pd.read_csv(data_dir / "ai1_results.csv", low_memory=False)
    lab = pd.read_csv(data_dir / "experiment_labels.csv")
    b2 = res[res["ai1_model"] == MODEL].copy()
    if b2.empty:
        raise InputError("no B2 rows")
    if b2.duplicated(KEY).any():
        raise InputError("duplicate keys")
    out = b2.merge(lab[["experiment_id", "source_record", "damage_state", "note"]],
                   on="experiment_id", how="left", validate="many_to_one")
    if out["damage_state"].isna().any():
        raise InputError("experiment_id missing in labels")
    return out


def to_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1")).astype(bool)


def grade_frame(b2: pd.DataFrame) -> pd.DataFrame:
    w = b2[KEY + ["ai1_role", "damage_state", "source_record", "top_sensor", "hold_reason"]].copy()
    w["r"] = pd.to_numeric(b2["anomaly_score"], errors="coerce")
    w["d_f1"] = pd.to_numeric(b2["ind_d_f1_pct"], errors="coerce")
    w["d_f2"] = pd.to_numeric(b2["ind_d_f2_pct"], errors="coerce")
    w["hold"] = to_bool(b2["hold"])
    anomaly = b2["ai1_anomaly"]
    w["ai1_anomaly"] = anomaly.where(anomaly.isna(), to_bool(anomaly))
    w["score"] = [None if (h or pd.isna(r)) else score(r) for r, h in zip(w["r"], w["hold"])]
    w["grade"] = [grade(r, h) for r, h in zip(w["r"], w["hold"])]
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
    abnormal = w["grade"].isin(GRADES[1:])
    normal = w["group"] == "정상 오경보"
    damage = w["group"] == "손상 탐지"

    fa = rate(abnormal & normal, judged & normal)
    det = rate(abnormal & damage, judged & damage)
    per_state = {s: {**rate(abnormal & (w["damage_state"] == s), judged & (w["damage_state"] == s) & damage),
                     "danger": int(((w["grade"] == "위험") & (w["damage_state"] == s) & damage).sum())}
                 for s in ("DMG1", "DMG2", "DMG3")}

    def med(mask):
        v = pd.to_numeric(w.loc[mask & judged, "score"], errors="coerce").dropna()
        return float(v.median()) if len(v) else None

    m = {"정상": med(normal), **{s: med(damage & (w["damage_state"] == s)) for s in ("DMG1", "DMG2", "DMG3")}}
    order = None
    if all(v is not None for v in m.values()):
        order = bool(m["정상"] <= m["DMG1"] < m["DMG2"] and m["정상"] < m["DMG3"])

    dist = (w.assign(key=w["group"].fillna("-") + " / " + w["damage_state"])
             .groupby("key")["grade"].value_counts().unstack(fill_value=0))
    dist = {k: {g: int(v) for g, v in row.items()} for k, row in dist.iterrows()}

    a1 = w["ai1_anomaly"]
    a1_known = a1.notna() & judged
    mismatch_a1_true_ai2_normal = int((a1_known & (a1 == True) & (w["grade"] == "정상")).sum())  # noqa: E712
    mismatch_a1_false_ai2_abn = int((a1_known & (a1 == False) & abnormal).sum())  # noqa: E712

    c1 = fa["rate"] is not None and fa["rate"] <= 0.05
    c2 = det["rate"] is not None and det["rate"] >= 0.80
    c3 = bool(order)
    return {
        "1_false_alarm": {**fa, "limit": 0.05, "pass": c1},
        "2_detection": {**det, "limit": 0.80, "pass": c2},
        "3_order": {"medians": m, "pass": c3},
        "4_grade_distribution": dist,
        "5_ai1_agreement": {"ai1_true_ai2_normal": mismatch_a1_true_ai2_normal,
                            "ai1_false_ai2_abnormal": mismatch_a1_false_ai2_abn},
        "per_state_detection": per_state,
        "held": int((~judged).sum()),
        "decision": "개발 시험 통과" if (c1 and c2 and c3) else "개발 시험 통과 못 함",
    }


def score_consistency(b2: pd.DataFrame) -> int:
    r = pd.to_numeric(b2["anomaly_score"], errors="coerce")
    alt = pd.concat([pd.to_numeric(b2["ind_d_f1_pct"], errors="coerce").abs(),
                     pd.to_numeric(b2["ind_d_f2_pct"], errors="coerce").abs()], axis=1).max(axis=1)
    both = r.notna() & alt.notna()
    return int(((r - alt).abs() > 1e-3)[both].sum())


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, check_md5: bool = True) -> dict:
    summary_path = out_dir / "b2_summary.json"
    if summary_path.exists():
        raise SystemExit(f"already run: {summary_path}")
    b2 = load(data_dir, check_md5)
    w = grade_frame(b2)
    result = evaluate(w)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = KEY + ["ai1_role", "group", "damage_state", "source_record", "r", "d_f1", "d_f2",
                  "score", "grade", "reason", "ai1_anomaly", "status"]
    w[cols].to_csv(out_dir / "b2_grades.csv", index=False, lineterminator="\n")
    summary = {
        "design": "docs/AI2_B2_RISK_DESIGN_v1.md",
        "design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        "code_commit": git_commit(),
        "input_md5": {n: md5(data_dir / n) for n in MD5},
        "rows": int(len(w)),
        "score_mismatch_rows": score_consistency(b2),
        "status": STATUS,
        "result": result,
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
    print(f"false alarm {r['1_false_alarm']}, detection {r['2_detection']}, order {r['3_order']['pass']}")
    print(r["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
