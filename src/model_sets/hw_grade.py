"""AI2 HW grade design v2: grade AI1 HW anomaly results for models A1 and B2 (no detection in AI2).

Design: docs/AI2_HW_GRADE_DESIGN_v2.md. Run once; refuses to rerun if the summary exists.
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
from src.model_sets.b2_hw_risk import grade as b2_grade
from src.model_sets.b2_hw_risk import risk_score as b2_score

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/ai1_hw"
OUT_DIR = ROOT / "results/model_sets/hw"
DESIGN_DOC = ROOT / "docs/AI2_HW_GRADE_DESIGN_v2.md"
KEY = ["ai1_model", "ai1_model_version", "experiment_id", "window_start_us"]
RES_COLS = KEY + ["ai1_role", "score_ratio", "hold"]
LAB_COLS = ["experiment_id", "damage_state", "damage_level", "date"]
STATUS = "HW 적합성 판단 (AI① HW 결과를 받기 전에 설계 고정)"


class InputError(RuntimeError):
    pass


def family(model: str) -> str | None:
    return "A1" if str(model).startswith("A1") else "B2" if str(model).startswith("B2") else None


def to_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1")).astype(bool)


def load(data_dir: Path) -> pd.DataFrame:
    res = pd.read_csv(data_dir / "ai1_results.csv", low_memory=False)
    lab = pd.read_csv(data_dir / "experiment_labels.csv")
    for cols, df, name in ((RES_COLS, res, "ai1_results.csv"), (LAB_COLS, lab, "experiment_labels.csv")):
        miss = [c for c in cols if c not in df]
        if miss:
            raise InputError(f"{name} missing {miss}")
    if res.duplicated(KEY).any():
        raise InputError("duplicate keys")
    if "reassembled" not in lab:
        lab["reassembled"] = 0
    if "hold_reason" not in res:
        res["hold_reason"] = None
    d = res.merge(lab[LAB_COLS + ["reassembled"]], on="experiment_id", how="left", validate="many_to_one")
    if d["damage_level"].isna().any():
        raise InputError("experiment_id missing in labels")
    d["damage_level"] = d["damage_level"].astype(int)
    d["reassembled"] = d["reassembled"].fillna(0).astype(int)
    d["family"] = d["ai1_model"].map(family)
    d["r"] = pd.to_numeric(d["score_ratio"], errors="coerce")
    d["held"] = to_bool(d["hold"]) | d["r"].isna()
    return d


def grade_a1(g: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, m in g.groupby("experiment_id", sort=False):
        m = m.sort_values("window_start_us")
        t = m["window_start_us"].to_numpy()
        steps = np.diff(t)
        step = float(np.median(steps)) if len(steps) else 0.0
        breaks = np.r_[0, np.where(np.abs(steps - step) > 1e-6 * max(step, 1))[0] + 1, len(m)]
        for s, e in zip(breaks[:-1], breaks[1:]):
            part = m.iloc[s:e].copy()
            r = [None if h else float(v) for v, h in zip(part["r"], part["held"])]
            gr, sc, ct = grade_sequence(r)
            part["grade"], part["score"], part["n_over_last3"] = gr, sc, ct
            part["early"] = [i < 2 for i in range(len(part))]
            out.append(part)
    return pd.concat(out)


def grade_b2(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["grade"] = [HELD if h else b2_grade(r, 1.0) for r, h in zip(g["r"], g["held"])]
    g["score"] = [None if h else b2_score(r, 1.0) for r, h in zip(g["r"], g["held"])]
    g["n_over_last3"] = None
    g["early"] = False
    return g


def groups(g: pd.DataFrame) -> pd.Series:
    top = g.loc[g["ai1_role"] == "damage", "damage_level"].max()
    return pd.Series([
        "기준" if role == "train" else "오경보 평가" if role == "test_normal" else
        ("큰 손상" if lv == top else "작은 손상") if role == "damage" else "기타"
        for role, lv in zip(g["ai1_role"], g["damage_level"])], index=g.index)


def rate(mask, judged) -> dict:
    n = int(judged.sum()); k = int((mask & judged).sum())
    return {"k": k, "n": n, "rate": (k / n) if n else None}


def evaluate(g: pd.DataFrame, fam: str) -> dict:
    judged = g["grade"] != HELD
    hit = g["grade"] == "경고" if fam == "A1" else g["grade"].isin(["주의", "경고", "위험"])
    early = g["early"].astype(bool)
    fa_g, big, small = g["group"] == "오경보 평가", g["group"] == "큰 손상", g["group"] == "작은 손상"
    fa = rate(hit & fa_g, judged & fa_g & ~early)
    det = rate(hit & big, judged & big & ~early)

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
    re = g["reassembled"] == 1
    if fa["n"] == 0 or det["n"] == 0:
        decision = "판정 불가"
    else:
        decision = "HW 적합" if (fa["rate"] <= 0.05 and det["rate"] >= 0.80 and bool(order)) else "HW 부적합"
    return {
        "rule": "경고 기준 (반복)" if fam == "A1" else "주의 이상 기준",
        "1_false_alarm": {**fa, "limit": 0.05},
        "2_big_damage": {**det, "limit": 0.80},
        "3_order": {"medians": meds, "pass": order},
        "4_small_damage": rate(hit & small, judged & small & ~early),
        "5_reassembly_false_alarm": rate(hit & fa_g & re, judged & fa_g & re & ~early),
        "6_grade_distribution": g.groupby("group")["grade"].value_counts().unstack(fill_value=0).to_dict("index"),
        "held": int((~judged).sum()),
        "decision": decision,
    }


def reason(row) -> str:
    if row["grade"] == HELD:
        why = row.get("hold_reason")
        return "판정 보류: " + (str(why) if isinstance(why, str) and why else "AI① 보류 또는 점수 없음")
    extra = ""
    if row["family"] == "A1":
        extra = "; 앞 Window 부족으로 반복 판단 불가" if pd.isna(row["n_over_last3"]) else \
            f"; 최근 3개 중 {int(row['n_over_last3'])}개 임계값 초과"
    return f"AI① r {row['r']:.3g}{extra} → {row['grade']} {row['score']:.1f}점"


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


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, ai1_commit: str | None = None) -> dict:
    summary_path = out_dir / "hw_summary.json"
    if summary_path.exists():
        raise SystemExit(f"already run: {summary_path}")
    d = load(data_dir)
    graded, results = [], {}
    for (model, version), g in d[d["family"].notna()].groupby(["ai1_model", "ai1_model_version"], sort=True):
        fam = family(model)
        g = grade_a1(g) if fam == "A1" else grade_b2(g)
        g["group"] = groups(g)
        results[f"{model} {version}"] = {"family": fam, **evaluate(g, fam)}
        graded.append(g)
    if not graded:
        raise InputError("no A1 or B2 rows")
    w = pd.concat(graded)
    w["reason"] = w.apply(reason, axis=1)
    w["status"] = STATUS
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = KEY + ["ai1_role", "group", "damage_state", "damage_level", "date", "reassembled", "r",
                  "n_over_last3", "early", "score", "grade", "reason", "status"]
    w.sort_values(KEY)[cols].to_csv(out_dir / "hw_grades.csv", index=False, lineterminator="\n")
    summary = {
        "design": "docs/AI2_HW_GRADE_DESIGN_v2.md",
        "design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        "code_commit": git_commit(),
        "ai1_commit": ai1_commit,
        "input_md5": {n: md5(data_dir / n) for n in ("ai1_results.csv", "experiment_labels.csv")},
        "ungraded_rows": int(d["family"].isna().sum()),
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
    ap.add_argument("--ai1-commit", required=True, help="AI-1 commit given in the delivery comment")
    args = ap.parse_args(argv)
    s = run(args.data_dir, args.out_dir, args.ai1_commit)
    for k, r in s["results"].items():
        print(f"{k}: 오경보 {r['1_false_alarm']['rate']}, 큰 손상 {r['2_big_damage']['rate']}, "
              f"순서 {r['3_order']['pass']} → {r['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
