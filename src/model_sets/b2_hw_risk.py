"""AI2 risk design v1 for model B2 (free-decay natural frequency) applied to the HW scale bridge.

Design: docs/AI2_B2_HW_RISK_DESIGN_v1.md. AI2 computes the B2 method directly on HW raw data.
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
from scipy import signal

from src.model_sets.a1_hw_risk import InputError, md5, sha256

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/hw_b2"
OUT_DIR = ROOT / "results/model_sets/b2_hw"
DESIGN_DOC = ROOT / "docs/AI2_B2_HW_RISK_DESIGN_v1.md"

# section 2
DECAY_FROM_S, DECAY_TO_S = 1.0, 31.0
PSD_SECONDS = 10.0
NFFT_FACTOR = 8
F1_BAND = (0.8, 1.2)
F2_BAND_RATIO = (0.85, 1.15)
F2_BAND_DEFAULT = (1.9, 2.6)
MID_NODE = (0.4, 0.6)
# section 3
N_BASE_DAYS = 2
MIN_NORMAL_DAYS = 3
MIN_THRESHOLD = 1.0
SPREAD_FACTOR = 2.0
# section 5
MAX_MISSING = 0.01
EDGE_FRACTION = 0.01
MIN_PEAK_RATIO = 3.0

HELD = "판정 보류"
STATUS = "HW 검증 (HW 데이터를 보기 전에 설계 고정)"
REQUIRED = ["measurement_id", "file", "date", "state", "damage_level", "fs"]


# ---------------------------------------------------------------- spectrum

def nperseg_for(fs: float) -> int:
    return int(2 ** np.floor(np.log2(PSD_SECONDS * fs)))


def psd(seg: np.ndarray, fs: float):
    n = nperseg_for(fs)
    return signal.welch(signal.detrend(seg, axis=0), fs, nperseg=min(n, len(seg)),
                        nfft=NFFT_FACTOR * n, axis=0)


def peak(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> tuple[float | None, str | None]:
    """Max peak in [lo, hi] with parabolic interpolation (AI1 peak). Returns (freq, hold reason)."""
    m = (f >= lo) & (f <= hi)
    fm, pm = f[m], p[m]
    if len(fm) < 3:
        return None, "탐색 대역 주파수 점 부족"
    i = int(np.argmax(pm))
    edge = max(1, int(np.ceil(EDGE_FRACTION * len(fm))))
    if i < edge or i >= len(fm) - edge:
        return None, "봉우리가 탐색 대역 끝에 걸림"
    med = float(np.median(pm))
    if med <= 0 or pm[i] / med < MIN_PEAK_RATIO:
        return None, "봉우리 세기 3 미만"
    a, b, c = np.log(pm[i - 1:i + 2])
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den != 0 else 0.0
    return float(fm[i] + off * (fm[1] - fm[0])), None


def decay_segment(sig: pd.DataFrame, fs: float, start_s: float | None):
    x = sig.to_numpy(dtype=float)
    if start_s is None or pd.isna(start_s):
        start_s = float(np.nanargmax(np.nansum(np.abs(x), axis=1)) / fs)
    a, b = int(round((start_s + DECAY_FROM_S) * fs)), int(round((start_s + DECAY_TO_S) * fs))
    if b > len(x):
        return None, "자유 감쇠 구간 30초 미만", start_s
    seg = x[a:b]
    if np.isnan(seg).mean(axis=0).max() > MAX_MISSING:
        return None, "채널 결측 1% 초과", start_s
    seg = pd.DataFrame(seg).interpolate(limit_direction="both").to_numpy()
    return seg, None, start_s


def frequencies(seg: np.ndarray, fs: float, f2_cols: list[int], modes: dict):
    f, p = psd(seg, fs)
    f1_ref = float(modes["f1_hz"])
    f1, h1 = peak(f, p.sum(axis=1), F1_BAND[0] * f1_ref, F1_BAND[1] * f1_ref)
    if h1:
        return None, None, f"f1 {h1}"
    if not f2_cols:
        return f1, None, None
    if modes.get("f2_over_f1"):
        c = float(modes["f2_over_f1"]) * f1_ref
        lo, hi = F2_BAND_RATIO[0] * c, F2_BAND_RATIO[1] * c
    else:
        lo, hi = F2_BAND_DEFAULT[0] * f1_ref, F2_BAND_DEFAULT[1] * f1_ref
    f2, h2 = peak(f, p[:, f2_cols].sum(axis=1), lo, hi)
    if h2:
        return None, None, f"f2 {h2}"
    return f1, f2, None


# ---------------------------------------------------------------- scoring

def score_r(f1, f2, mu1, mu2) -> tuple[float, float, float | None]:
    d1 = 100 * (f1 / mu1 - 1)
    d2 = None if (f2 is None or mu2 is None) else 100 * (f2 / mu2 - 1)
    r = max(abs(d1), abs(d2)) if d2 is not None else abs(d1)
    return r, d1, d2


def risk_score(r: float, t: float) -> float:
    return float(np.clip(np.interp(r, [0, t, 2 * t, 3 * t, 4 * t], [0, 26, 49, 79, 100]), 0, 100))


def grade(r: float, t: float) -> str:
    if r <= t:
        return "정상"
    if r <= 2 * t:
        return "주의"
    if r <= 3 * t:
        return "경고"
    return "위험"


def threshold(base: pd.DataFrame, use_f2: bool) -> tuple[float, float]:
    """V = max cross-day score between the two base days; T = max(1 %, 2 V)."""
    days = sorted(base["date"].unique())
    v = 0.0
    for d_eval, d_ref in ((days[0], days[1]), (days[1], days[0])):
        ref = base[base["date"] == d_ref]
        m1 = ref["f1"].mean()
        m2 = ref["f2"].mean() if use_f2 else None
        for _, row in base[base["date"] == d_eval].iterrows():
            r, _, _ = score_r(row["f1"], row["f2"] if use_f2 else None, m1, m2)
            v = max(v, r)
    return v, max(MIN_THRESHOLD, SPREAD_FACTOR * v)


# ---------------------------------------------------------------- io

def load_inputs(data_dir: Path):
    m = pd.read_csv(data_dir / "manifest.csv")
    miss = [c for c in REQUIRED if c not in m]
    if miss:
        raise InputError(f"manifest missing columns {miss}")
    if m["measurement_id"].duplicated().any():
        raise InputError("duplicate measurement_id")
    if not set(m["state"]) <= {"normal", "damage"}:
        raise InputError("state must be normal or damage")
    m["date"] = pd.to_datetime(m["date"]).dt.date.astype(str)
    for col, default in (("excitation", "all"), ("reassembled", 0), ("decay_start_s", np.nan),
                         ("temperature_c", np.nan)):
        if col not in m:
            m[col] = default
    m["excitation"] = m["excitation"].fillna("all").astype(str)
    m["reassembled"] = m["reassembled"].fillna(0).astype(int)
    m["damage_level"] = m["damage_level"].astype(int)
    if ((m["state"] == "normal") & (m["damage_level"] != 0)).any() or \
            ((m["state"] == "damage") & (m["damage_level"] < 1)).any():
        raise InputError("damage_level must be 0 for normal and >= 1 for damage")
    sensors = pd.read_csv(data_dir / "sensors.csv")
    if not {"channel", "x_over_L"} <= set(sensors.columns):
        raise InputError("sensors.csv needs channel, x_over_L")
    modes = json.loads((data_dir / "hw_modes.json").read_text())
    if "f1_hz" not in modes:
        raise InputError("hw_modes.json needs f1_hz")
    return m, sensors, modes


def read_measurement(data_dir: Path, file: str) -> pd.DataFrame:
    df = pd.read_csv(data_dir / file)
    return df.drop(columns=[c for c in df.columns if c == "time_s"])


# ---------------------------------------------------------------- pipeline

def run_condition(cond, m, data_dir, sensors, modes):
    channels = sorted(sensors["channel"].astype(str))
    xl = dict(zip(sensors["channel"].astype(str), sensors["x_over_L"]))
    f2_cols = [i for i, c in enumerate(channels) if not (MID_NODE[0] <= xl[c] <= MID_NODE[1])]
    use_f2 = bool(f2_cols)
    info = {"excitation": cond, "f2_channels": [channels[i] for i in f2_cols]}

    rows = []
    for _, mm in m.iterrows():
        sig = read_measurement(data_dir, mm["file"])
        rec = {"measurement_id": mm["measurement_id"], "date": mm["date"], "excitation": cond,
               "state": mm["state"], "damage_level": int(mm["damage_level"]),
               "reassembled": int(mm["reassembled"]), "temperature_c": mm["temperature_c"],
               "f1": None, "f2": None, "hold": None, "decay_start_s": None}
        if sorted(sig.columns.astype(str)) != channels:
            rec["hold"] = "측정 채널이 sensors.csv와 다름"
        else:
            seg, h, start = decay_segment(sig[channels], float(mm["fs"]), mm["decay_start_s"])
            rec["decay_start_s"] = start
            if h:
                rec["hold"] = h
            else:
                f1, f2, h = frequencies(seg, float(mm["fs"]), f2_cols, modes)
                rec.update(f1=f1, f2=f2, hold=h)
        rows.append(rec)
    d = pd.DataFrame(rows)

    normal_days = sorted(d.loc[d["state"] == "normal", "date"].unique())
    base_days = normal_days[:N_BASE_DAYS]
    info.update(normal_days=normal_days, base_days=base_days)
    top = d.loc[d["state"] == "damage", "damage_level"].max()
    d["group"] = [("기준" if dt in base_days else "오경보 평가") if st == "normal"
                  else ("큰 손상" if lv == top else "작은 손상")
                  for st, dt, lv in zip(d["state"], d["date"], d["damage_level"])]

    cond_hold = None
    if len(normal_days) < MIN_NORMAL_DAYS:
        cond_hold = f"정상 날짜 {len(normal_days)}일 (3일 미만)"
    base = d[(d["group"] == "기준") & d["hold"].isna()]
    if cond_hold is None and base["date"].nunique() < N_BASE_DAYS:
        cond_hold = "기준 2일 중 판정 가능한 측정이 없는 날이 있음"
    if cond_hold is None:
        mu1 = float(base["f1"].mean())
        mu2 = float(base["f2"].mean()) if use_f2 else None
        v, t = threshold(base, use_f2)
        info.update(mu_f1=mu1, mu_f2=mu2, cross_day_max_pct=v, threshold_pct=t)
    info["hold"] = cond_hold

    out = []
    for _, row in d.iterrows():
        rec = row.to_dict()
        if cond_hold or row["hold"]:
            rec.update(r=None, d_f1=None, d_f2=None, threshold_pct=info.get("threshold_pct"), score=None,
                       grade=HELD, hold=cond_hold or row["hold"])
        else:
            r, d1, d2 = score_r(row["f1"], row["f2"] if use_f2 else None, mu1, mu2)
            rec.update(r=r, d_f1=d1, d_f2=d2, threshold_pct=t, score=risk_score(r, t), grade=grade(r, t))
        out.append(rec)
    return out, info


def reason(row) -> str:
    if row["grade"] == HELD:
        return f"판정 보류: {row['hold']}"
    t = row["threshold_pct"]
    d2 = "" if pd.isna(row["d_f2"]) else f", Δf2 {row['d_f2']:.3g}%"
    return (f"고유진동수 변화 r {row['r']:.3g}% (Δf1 {row['d_f1']:.3g}%{d2}); 임계값 T {t:.3g}% "
            f"(주의 > T, 경고 > 2T, 위험 > 3T) → {row['grade']} {row['score']:.1f}점")


def rate(mask, judged) -> dict:
    n = int(judged.sum()); k = int((mask & judged).sum())
    return {"k": k, "n": n, "rate": (k / n) if n else None}


def evaluate(w: pd.DataFrame) -> dict:
    judged = w["grade"] != HELD
    up = w["grade"].isin(["주의", "경고", "위험"])
    warn_up = w["grade"].isin(["경고", "위험"])
    fa_g, big, small = w["group"] == "오경보 평가", w["group"] == "큰 손상", w["group"] == "작은 손상"
    fa = rate(up & fa_g, judged & fa_g)
    det = rate(up & big, judged & big)

    def med(mask):
        v = pd.to_numeric(w.loc[mask & judged, "score"], errors="coerce").dropna()
        return float(v.median()) if len(v) else None

    meds = {"정상": med(fa_g), "작은 손상": med(small), "큰 손상": med(big)}
    if meds["정상"] is None or meds["큰 손상"] is None:
        order = None
    elif meds["작은 손상"] is None:
        order = meds["정상"] < meds["큰 손상"]
    else:
        order = meds["정상"] < meds["작은 손상"] < meds["큰 손상"]
    re = w["reassembled"] == 1
    if fa["n"] == 0 or det["n"] == 0:
        decision = "판정 불가"
    else:
        decision = "HW 검증 통과" if (fa["rate"] <= 0.05 and det["rate"] >= 0.80 and bool(order)) \
            else "HW 검증 통과 못 함"
    return {
        "1_false_alarm_caution_or_above": {**fa, "limit": 0.05},
        "2_big_damage_caution_or_above": {**det, "limit": 0.80},
        "3_order": {"medians": meds, "pass": order},
        "4_small_damage": {"caution_or_above": rate(up & small, judged & small),
                           "warning_or_above": rate(warn_up & small, judged & small)},
        "5_reassembly": {"reassembled": rate(up & fa_g & re, judged & fa_g & re),
                         "other": rate(up & fa_g & ~re, judged & fa_g & ~re)},
        "7_grade_distribution": w.groupby("group")["grade"].value_counts().unstack(fill_value=0).to_dict("index"),
        "held": int((~judged).sum()),
        "decision": decision,
    }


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


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR) -> dict:
    summary_path = out_dir / "b2_hw_summary.json"
    if summary_path.exists():
        raise SystemExit(f"already run: {summary_path}")
    m, sensors, modes = load_inputs(data_dir)
    rows, infos = [], []
    for cond, mc in m.groupby("excitation", sort=True):
        r, info = run_condition(cond, mc, data_dir, sensors, modes)
        rows += r; infos.append(info)
    w = pd.DataFrame(rows)
    w["reason"] = w.apply(reason, axis=1)
    w["status"] = STATUS
    result = evaluate(w)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["measurement_id", "date", "excitation", "group", "state", "damage_level", "reassembled",
            "temperature_c", "decay_start_s", "f1", "f2", "d_f1", "d_f2", "r", "threshold_pct", "score",
            "grade", "reason", "status"]
    w[cols].to_csv(out_dir / "b2_hw_grades.csv", index=False, lineterminator="\n")
    files = ["manifest.csv", "sensors.csv", "hw_modes.json"] + sorted(m["file"].unique())
    summary = {
        "design": "docs/AI2_B2_HW_RISK_DESIGN_v1.md",
        "design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        "code_commit": git_commit(),
        "input_md5": {f: md5(data_dir / f) for f in files},
        "hw_modes": modes,
        "conditions": infos,
        "status": STATUS,
        "result": result,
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
    r = s["result"]
    print(f"false alarm {r['1_false_alarm_caution_or_above']}, big damage {r['2_big_damage_caution_or_above']}, "
          f"order {r['3_order']['pass']}")
    print(r["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
