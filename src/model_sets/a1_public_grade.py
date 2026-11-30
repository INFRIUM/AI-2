"""AI2 grade output v1 for model A1 (HBTA AR(5) + MSD) on AI1 public results.

Design: docs/AI2_A1_PUBLIC_GRADE_v1.md. Uses the same grade rules as the A1 HW design v1.
Run once; refuses to rerun if the summary exists.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.model_sets.a1_hw_risk import HELD, grade_sequence, md5, sha256

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/ai1_common_715760c"
OUT_DIR = ROOT / "results/model_sets/a1_public"
DESIGN_DOC = ROOT / "docs/AI2_A1_PUBLIC_GRADE_v1.md"

MODEL = "A1_HBTA_ARMSD"
MD5 = {
    "ai1_results.csv": "6472fd4677ece4bd9f3b291aa4f1b411",
    "experiment_labels.csv": "a00ba8ac74c805b5b54eaf4cfac7bf14",
}
KEY = ["ai1_model", "ai1_model_version", "experiment_id", "window_start_us"]
STEP_US = 10_240_000
MAIN = ("1.0-40ch-R3", "1.0-2sensor-R3")
STATUS = "등급 산출 (AI① 결과를 본 뒤, 검증 아님)"


class InputError(RuntimeError):
    pass


def load(data_dir: Path, check_md5: bool = True) -> pd.DataFrame:
    if check_md5:
        for name, want in MD5.items():
            got = md5(data_dir / name)
            if got != want:
                raise InputError(f"{name} MD5 {got} != {want}")
    res = pd.read_csv(data_dir / "ai1_results.csv", low_memory=False)
    lab = pd.read_csv(data_dir / "experiment_labels.csv")
    a = res[res["ai1_model"] == MODEL].copy()
    if a.empty:
        raise InputError("no A1 rows")
    if a.duplicated(KEY).any():
        raise InputError("duplicate keys")
    a = a.merge(lab[["experiment_id", "source_record", "damage_state"]], on="experiment_id",
                how="left", validate="many_to_one")
    if a["damage_state"].isna().any():
        raise InputError("experiment_id missing in labels")
    return a


def to_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1")).astype(bool)


def grade_frame(a: pd.DataFrame) -> pd.DataFrame:
    a = a.sort_values(KEY).reset_index(drop=True)
    a["r"] = pd.to_numeric(a["score_ratio"], errors="coerce")
    a["held"] = to_bool(a["hold"]) | a["r"].isna()
    out = []
    for (_, _), g in a.groupby(["ai1_model_version", "experiment_id"], sort=False):
        t = g["window_start_us"].to_numpy()
        # split into consecutive runs (10.24 s step)
        breaks = np.r_[0, np.where(np.diff(t) != STEP_US)[0] + 1, len(g)]
        for s, e in zip(breaks[:-1], breaks[1:]):
            part = g.iloc[s:e].copy()
            r = [None if h else float(v) for v, h in zip(part["r"], part["held"])]
            grades, scores, counts = grade_sequence(r)
            part["grade"], part["score"], part["n_over_last3"] = grades, scores, counts
            part["early"] = [i < 2 for i in range(len(part))]
            out.append(part)
    w = pd.concat(out).sort_values(KEY).reset_index(drop=True)
    w["main"] = w["ai1_model_version"].isin(MAIN)
    w["reason"] = [
        "판정 보류" if g == HELD else
        (f"r {r:.3g}; " + ("앞 Window 부족으로 반복 판단 불가" if pd.isna(c) else f"최근 3개 중 {int(c)}개 임계값 초과")
         + f" → {g} {s:.1f}점")
        for r, c, g, s in zip(w["r"], w["n_over_last3"], w["grade"], w["score"])]
    w["status"] = STATUS
    return w


def rate(mask, judged) -> dict:
    n = int(judged.sum()); k = int((mask & judged).sum())
    return {"k": k, "n": n, "rate": (k / n) if n else None}


def evaluate_version(w: pd.DataFrame) -> dict:
    judged = w["grade"] != HELD
    warn = w["grade"] == "경고"
    up = w["grade"].isin(["주의", "경고"])
    early = w["early"]
    normal = w["ai1_role"] == "test_normal"
    damage = w["ai1_role"] == "damage"
    fa = rate(warn & normal, judged & normal & ~early)
    det = rate(warn & damage, judged & damage & ~early)

    def med(mask):
        v = pd.to_numeric(w.loc[mask & judged, "score"], errors="coerce").dropna()
        return float(v.median()) if len(v) else None

    meds = {"시험 정상": med(normal), "손상": med(damage)}
    order = None if None in meds.values() else bool(meds["시험 정상"] < meds["손상"])
    per_state = {s: {"warning": rate(warn & (w["damage_state"] == s), judged & (w["damage_state"] == s) & ~early),
                     "caution_or_above": rate(up & (w["damage_state"] == s), judged & (w["damage_state"] == s))}
                 for s in sorted(w.loc[damage, "damage_state"].unique())}
    ok = fa["rate"] is not None and det["rate"] is not None and fa["rate"] <= 0.05 and det["rate"] >= 0.80 and bool(order)
    return {
        "1_false_alarm_warning": {**fa, "limit": 0.05},
        "2_detection_warning": {**det, "limit": 0.80},
        "3_order": {"medians": meds, "pass": order},
        "4_per_state": per_state,
        "5_false_alarm_caution_or_above": rate(up & normal, judged & normal),
        "6_early_windows": w[early & judged].groupby("ai1_role")["grade"].value_counts().unstack(fill_value=0).to_dict("index"),
        "held": int((~judged).sum()),
        "decision": "등급 산출 기준 충족" if ok else "등급 산출 기준 미충족",
    }


def ratio_mismatch(a: pd.DataFrame) -> int:
    r = pd.to_numeric(a["score_ratio"], errors="coerce")
    alt = pd.to_numeric(a["anomaly_score"], errors="coerce") / pd.to_numeric(a["ai1_threshold"], errors="coerce")
    both = r.notna() & alt.notna()
    return int(((r - alt).abs() > 1e-3 * alt.abs())[both].sum())


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if pd.isna(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, check_md5: bool = True) -> dict:
    summary_path = out_dir / "a1_public_summary.json"
    if summary_path.exists():
        raise SystemExit(f"already run: {summary_path}")
    a = load(data_dir, check_md5)
    w = grade_frame(a)
    results = {v: {"main": v in MAIN, **evaluate_version(g)} for v, g in w.groupby("ai1_model_version")}
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = KEY + ["ai1_role", "damage_state", "source_record", "main", "r", "n_over_last3", "early",
                  "score", "grade", "reason", "status"]
    w[cols].to_csv(out_dir / "a1_public_grades.csv", index=False, lineterminator="\n")
    summary = {
        "design": "docs/AI2_A1_PUBLIC_GRADE_v1.md",
        "design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        "code_commit": git_commit(),
        "input_md5": {n: md5(data_dir / n) for n in MD5},
        "rows": int(len(w)),
        "ratio_mismatch_rows": ratio_mismatch(a),
        "status": STATUS,
        "results": results,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    summary_path.write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    s = run(args.data_dir, args.out_dir)
    for v, r in s["results"].items():
        print(f"{v} ({'주' if r['main'] else '참고'}): 오경보 {r['1_false_alarm_warning']['rate']}, "
              f"탐지 {r['2_detection_warning']['rate']}, 순서 {r['3_order']['pass']} → {r['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
