"""AI2 HW grade design v3: grade AI1 HW anomaly results (A1, B2) per bridge, with minimum data and 4 states.

Design: docs/AI2_HW_GRADE_DESIGN_v3.md. Grade rules are the same as v2 (src/model_sets/hw_grade.py).
Input fix 2026-12-07 (before any real HW data): labels keyed per impact (experiment_id + window_start_us) are
accepted; grade rules, evaluation, minimum counts and states are unchanged.
Run once; refuses to rerun if the summary exists.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.model_sets.a1_hw_risk import HELD, md5, sha256
from src.model_sets.hw_grade import (InputError, _jsonable, family, git_commit, grade_a1, grade_b2, rate,
                                     reason, to_bool)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/ai1_hw"
OUT_DIR = ROOT / "results/model_sets/hw"
DESIGN_DOC = ROOT / "docs/AI2_HW_GRADE_DESIGN_v3.md"
KEY = ["ai1_model", "ai1_model_version", "experiment_id", "window_start_us"]
RES_COLS = KEY + ["ai1_role", "score_ratio", "hold"]
LAB_COLS = ["experiment_id", "bridge", "damage_state", "damage_level", "date"]
BRIDGES = ("BOX", "TRUSS")
FAMILIES = ("A1", "B2")
MIN_N = {"A1": {"normal": 100, "big": 50}, "B2": {"normal": 20, "big": 10}}
STATUS = "HW 적합성 판단 v3 (AI① HW 결과를 받기 전에 설계 고정)"
DEMO_STATUS = "합성 시연 (검증 아님): v3 규칙을 AI① 합성 데이터에 적용"


def load(data_dir: Path) -> pd.DataFrame:
    res = pd.read_csv(data_dir / "ai1_results.csv", low_memory=False)
    lab = pd.read_csv(data_dir / "experiment_labels.csv")
    for cols, df, name in ((RES_COLS, res, "ai1_results.csv"), (LAB_COLS, lab, "experiment_labels.csv")):
        miss = [c for c in cols if c not in df]
        if miss:
            raise InputError(f"{name} missing {miss}")
    if res.duplicated(KEY).any():
        raise InputError("duplicate keys")
    for col, default in (("reassembled", 0), ("temperature_c", None)):
        if col not in lab:
            lab[col] = default
    if "hold_reason" not in res:
        res["hold_reason"] = None
    # Labels may be one row per experiment_id, or one row per impact (experiment_id + window_start_us).
    on = ["experiment_id", "window_start_us"] if "window_start_us" in lab else ["experiment_id"]
    if lab.duplicated(on).any():
        raise InputError(f"duplicate label keys {on}")
    d = res.merge(lab[on + [c for c in LAB_COLS + ["reassembled", "temperature_c"] if c not in on]],
                  on=on, how="left", validate="many_to_one")
    if d["damage_level"].isna().any():
        raise InputError(f"result rows missing in labels (key {on})")
    d["bridge"] = d["bridge"].astype(str).str.upper()
    d["damage_level"] = d["damage_level"].astype(int)
    d["reassembled"] = d["reassembled"].fillna(0).astype(int)
    d["date"] = d["date"].astype(str)
    d["family"] = d["ai1_model"].map(family)
    d["r"] = pd.to_numeric(d["score_ratio"], errors="coerce")
    d["held"] = to_bool(d["hold"]) | d["r"].isna()
    return d


def groups(g: pd.DataFrame) -> pd.Series:
    top = g.loc[g["ai1_role"] == "damage", "damage_level"].max()
    return pd.Series([
        "기준" if role == "train" else "오경보 평가" if role == "test_normal" else
        ("큰 손상" if lv == top else "작은 손상") if role == "damage" else "기타"
        for role, lv in zip(g["ai1_role"], g["damage_level"])], index=g.index)


def evaluate(g: pd.DataFrame, fam: str) -> dict:
    judged = g["grade"] != HELD
    hit = g["grade"] == "경고" if fam == "A1" else g["grade"].isin(["주의", "경고", "위험"])
    early = g["early"].astype(bool)
    fa_g, big, small = g["group"] == "오경보 평가", g["group"] == "큰 손상", g["group"] == "작은 손상"
    base = judged & ~early
    fa = rate(hit & fa_g, base & fa_g)
    det = rate(hit & big, base & big)

    def med(mask):
        v = pd.to_numeric(g.loc[mask & judged, "score"], errors="coerce").dropna()
        return float(v.median()) if len(v) else None

    meds = {"정상": med(fa_g), "작은 손상": med(small), "큰 손상": med(big)}
    if meds["정상"] is None or meds["큰 손상"] is None:
        order = None
    elif meds["작은 손상"] is None:
        order = meds["정상"] < meds["큰 손상"]
    else:
        order = meds["정상"] < meds["작은 손상"] < meds["큰 손상"]

    small_by_level = {int(lv): rate(hit & small & (g["damage_level"] == lv), base & small & (g["damage_level"] == lv))
                      for lv in sorted(g.loc[small, "damage_level"].unique())}
    by_day = {str(dt): rate(hit & fa_g & (g["date"] == dt), base & fa_g & (g["date"] == dt))
              for dt in sorted(g.loc[fa_g, "date"].unique())}
    re = g["reassembled"] == 1

    need = MIN_N[fam]
    if fa["n"] < need["normal"] or det["n"] < need["big"]:
        state = "데이터 부족"
    elif fa["rate"] <= 0.05 and det["rate"] >= 0.80 and bool(order):
        state = "HW 적합"
    else:
        state = "HW 부적합"
    return {
        "rule": "경고 기준 (반복)" if fam == "A1" else "주의 이상 기준",
        "unit": "Window" if fam == "A1" else "충격 1회",
        "min_n": need,
        "1_false_alarm": {**fa, "limit": 0.05},
        "2_big_damage": {**det, "limit": 0.80},
        "3_order_median": {"medians": meds, "pass": order},
        "4_small_damage_by_level": small_by_level,
        "5_false_alarm_by_day": by_day,
        "5_false_alarm_reassembled": rate(hit & fa_g & re, base & fa_g & re),
        "6_grade_distribution": g.groupby("group")["grade"].value_counts().unstack(fill_value=0).to_dict("index"),
        "held": int((~judged).sum()),
        "state": state,
    }


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, ai1_commit: str | None = None,
        demo: bool = False) -> dict:
    status = DEMO_STATUS if demo else STATUS
    summary_path = out_dir / "hw_summary.json"
    if summary_path.exists():
        raise SystemExit(f"already run: {summary_path}")
    d = load(data_dir)
    graded, results = [], {}
    for (bridge, model, version), g in d[d["family"].notna()].groupby(
            ["bridge", "ai1_model", "ai1_model_version"], sort=True):
        fam = family(model)
        g = grade_a1(g) if fam == "A1" else grade_b2(g)
        g["group"] = groups(g)
        results[f"{bridge} {model} {version}"] = {"bridge": bridge, "family": fam, **evaluate(g, fam)}
        graded.append(g)
    present = {(r["bridge"], r["family"]) for r in results.values()}
    for br in BRIDGES:
        for fam in FAMILIES:
            if (br, fam) not in present:
                results[f"{br} {fam}"] = {"bridge": br, "family": fam, "state": "검증 미실시"}
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = KEY + ["bridge", "ai1_role", "group", "damage_state", "damage_level", "date", "reassembled",
                  "temperature_c", "r", "n_over_last3", "early", "score", "grade", "reason", "status"]
    if graded:
        w = pd.concat(graded)
        w["reason"] = w.apply(reason, axis=1)
        w["status"] = status
        w.sort_values(KEY)[cols].to_csv(out_dir / "hw_grades.csv", index=False, lineterminator="\n")
    else:
        pd.DataFrame(columns=cols).to_csv(out_dir / "hw_grades.csv", index=False)
    summary = {
        "design": "docs/AI2_HW_GRADE_DESIGN_v3.md",
        "design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        "code_commit": git_commit(),
        "ai1_commit": ai1_commit,
        "input_md5": {n: md5(data_dir / n) for n in ("ai1_results.csv", "experiment_labels.csv")},
        "ungraded_rows": int(d["family"].isna().sum()),
        "status": status,
        "demo": demo,
        "results": results,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    summary_path.write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--ai1-commit", required=True, help="AI-1 commit given in the delivery comment")
    ap.add_argument("--demo", action="store_true", help="synthetic demo: label outputs as 시연 (검증 아님)")
    args = ap.parse_args(argv)
    s = run(args.data_dir, args.out_dir, args.ai1_commit, demo=args.demo)
    if s["demo"]:
        print(DEMO_STATUS)
    for k, r in s["results"].items():
        if "1_false_alarm" in r:
            print(f"{k}: 오경보 {r['1_false_alarm']['rate']} (n={r['1_false_alarm']['n']}), "
                  f"큰 손상 {r['2_big_damage']['rate']} (n={r['2_big_damage']['n']}) → {r['state']}")
        else:
            print(f"{k}: {r['state']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
