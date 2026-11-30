"""AI2 risk design v1 for model A1 (AR(5) + MSD) applied to the HW scale bridge.

Design: docs/AI2_A1_HW_RISK_DESIGN_v1.md. AI2 computes the A1 method directly on HW raw data.
Run once; refuses to rerun if the summary exists.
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
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/hw_a1"
OUT_DIR = ROOT / "results/model_sets/a1_hw"
DESIGN_DOC = ROOT / "docs/AI2_A1_HW_RISK_DESIGN_v1.md"

# section 2 (paper / AI1 code)
FS_TARGET = 100
SKIP_S = 10.0
WIN = 1024
ORDER = 5
# section 3
N_TRAIN_DAYS = 2
MIN_NORMAL_DAYS = 3
COPIES, SNR, TRIALS, ALPHA = 20, 20.0, 1000, 0.01
SEED = 20261130
# section 5
MAX_MISSING = 0.01
HELD = "판정 보류"
STATUS = "HW 검증 (HW 데이터를 보기 전에 설계 고정)"
REQUIRED = ["measurement_id", "file", "date", "state", "damage_level", "fs"]


class InputError(RuntimeError):
    pass


# ---------------------------------------------------------------- features

def ar_coef(x: np.ndarray, p: int = ORDER) -> np.ndarray:
    """AR(p) coefficients of the mean-removed signal by least squares (same as AI1 ar_coef)."""
    x = x - x.mean()
    X = np.column_stack([x[p - j - 1:len(x) - j - 1] for j in range(p)])
    return np.linalg.lstsq(X, x[p:], rcond=None)[0]


def to_100hz(x: np.ndarray, fs: float) -> np.ndarray:
    if fs == FS_TARGET:
        return x
    q = fs / FS_TARGET
    if q != int(q) or q < 1:
        raise InputError(f"fs {fs} is not an integer multiple of {FS_TARGET} Hz (needs v2)")
    return signal.decimate(x, int(q), ftype="fir", zero_phase=True, axis=0)


def window_features(sig: pd.DataFrame, fs: float) -> list[dict]:
    """sig: channels as columns (raw fs). Returns one dict per window: feature vector or hold reason."""
    out = []
    arr = sig.to_numpy(dtype=float)
    missing = np.isnan(arr)
    filled = pd.DataFrame(arr).interpolate(limit_direction="both").to_numpy()
    if np.isnan(filled).any():
        filled = np.nan_to_num(filled)
    x = to_100hz(filled, fs)
    miss = to_100hz(missing.astype(float), fs) > 0.5 if fs != FS_TARGET else missing
    s0 = int(SKIP_S * FS_TARGET)
    n_win = (len(x) - s0) // WIN
    for w in range(n_win):
        a, b = s0 + w * WIN, s0 + (w + 1) * WIN
        seg, mseg = x[a:b], miss[a:b]
        if mseg.mean(axis=0).max() > MAX_MISSING:
            out.append({"win": w, "feat": None, "hold": "채널 결측 1% 초과"})
        elif (seg.std(axis=0) == 0).any():
            out.append({"win": w, "feat": None, "hold": "신호 없는 채널"})
        else:
            out.append({"win": w, "feat": np.concatenate([ar_coef(seg[:, c]) for c in range(seg.shape[1])]),
                        "hold": None})
    return out


# ---------------------------------------------------------------- model

def augment(base: np.ndarray, rng) -> np.ndarray:
    sd = np.abs(base).mean(axis=0) / SNR
    return np.concatenate([base + rng.normal(size=base.shape) * sd for _ in range(COPIES)])


def msd(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    mu, S = train.mean(axis=0), np.cov(train, rowvar=False)
    d = test - mu
    return np.einsum("ij,ij->i", d @ np.linalg.inv(S), d)


def mc_threshold(n: int, k: int, rng, trials: int = TRIALS) -> float:
    m = []
    for _ in range(trials):
        z = rng.standard_normal((n, k))
        m.append(msd(z, z).max())
    return float(np.quantile(m, 1 - ALPHA))


# ---------------------------------------------------------------- grading

def grade_sequence(r: list[float | None]) -> tuple[list[str], list[float | None], list[int | None]]:
    """Grades within one measurement (consecutive windows). None = held window."""
    grades, scores, counts = [], [], []
    for i, ri in enumerate(r):
        if ri is None:
            grades.append(HELD); scores.append(None); counts.append(None)
            continue
        if i >= 2:
            last3 = [v for v in r[i - 2:i + 1]]
            n_over = sum(1 for v in last3 if v is not None and v > 1)
        else:
            n_over = None
        if ri <= 1:
            g = "정상"
        elif n_over is not None and n_over >= 2:
            g = "경고"
        else:
            g = "주의"
        grades.append(g); scores.append(score(ri, g)); counts.append(n_over)
    return grades, scores, counts


BANDS = {"정상": (0.0, 26.0), "주의": (26.0, 49.0), "경고": (49.0, 79.0)}


def score(r: float, g: str) -> float:
    lo, hi = BANDS[g]
    return float(min(max(26.0 * r, lo), hi))


def reason(row) -> str:
    if row["grade"] == HELD:
        return f"판정 보류: {row['hold']}"
    rep = "앞 Window 부족으로 반복 판단 불가" if pd.isna(row["n_over_last3"]) else \
        f"최근 3개 중 {int(row['n_over_last3'])}개 임계값 초과"
    return (f"r {row['r']:.3g} (MSD {row['msd']:.4g} / 임계값 {row['threshold']:.4g}); {rep} "
            f"→ {row['grade']} {row['score']:.1f}점")


# ---------------------------------------------------------------- io

def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(data_dir: Path) -> pd.DataFrame:
    m = pd.read_csv(data_dir / "manifest.csv")
    miss = [c for c in REQUIRED if c not in m]
    if miss:
        raise InputError(f"manifest missing columns {miss}")
    if m["measurement_id"].duplicated().any():
        raise InputError("duplicate measurement_id")
    if not set(m["state"]) <= {"normal", "damage"}:
        raise InputError("state must be normal or damage")
    m["date"] = pd.to_datetime(m["date"]).dt.date.astype(str)
    if "excitation" not in m:
        m["excitation"] = "all"
    m["excitation"] = m["excitation"].fillna("all").astype(str)
    if "reassembled" not in m:
        m["reassembled"] = 0
    m["reassembled"] = m["reassembled"].fillna(0).astype(int)
    m["damage_level"] = m["damage_level"].astype(int)
    if ((m["state"] == "normal") & (m["damage_level"] != 0)).any() or \
            ((m["state"] == "damage") & (m["damage_level"] < 1)).any():
        raise InputError("damage_level must be 0 for normal and >= 1 for damage")
    return m


def read_measurement(data_dir: Path, file: str) -> pd.DataFrame:
    df = pd.read_csv(data_dir / file)
    return df.drop(columns=[c for c in df.columns if c == "time_s"])


# ---------------------------------------------------------------- pipeline

def run_condition(cond: str, m: pd.DataFrame, data_dir: Path, channels: list[str], rng) -> tuple[list[dict], dict]:
    rows, info = [], {"excitation": cond}
    normal_days = sorted(m.loc[m["state"] == "normal", "date"].unique())
    info["normal_days"] = normal_days
    train_days = normal_days[:N_TRAIN_DAYS]
    info["train_days"] = train_days

    feats = {}
    for _, mm in m.iterrows():
        sig = read_measurement(data_dir, mm["file"])
        if sorted(sig.columns) != channels:
            feats[mm["measurement_id"]] = ("측정 채널이 학습 채널과 다름", [])
            continue
        if len(sig) < (SKIP_S * mm["fs"]) + WIN * mm["fs"] / FS_TARGET:
            feats[mm["measurement_id"]] = ("측정 길이 부족", [])
            continue
        feats[mm["measurement_id"]] = (None, window_features(sig[channels], float(mm["fs"])))

    def group_of(mm):
        if mm["state"] == "normal":
            return "학습" if mm["date"] in train_days else "오경보 평가"
        top = m.loc[m["state"] == "damage", "damage_level"].max()
        return "큰 손상" if mm["damage_level"] == top else "작은 손상"

    cond_hold = None
    if len(normal_days) < MIN_NORMAL_DAYS:
        cond_hold = f"정상 날짜 {len(normal_days)}일 (3일 미만)"
    train = None
    if cond_hold is None:
        tr = [w["feat"] for mid, (h, ws) in feats.items()
              if h is None and m.set_index("measurement_id").loc[mid, "date"] in train_days
              and m.set_index("measurement_id").loc[mid, "state"] == "normal"
              for w in ws if w["feat"] is not None]
        k = len(channels) * ORDER
        if len(tr) * COPIES <= 2 * k:
            cond_hold = f"학습 크기 부족 ({len(tr)} Window)"
        else:
            train = augment(np.array(tr), rng)
            info["n_train_windows"], info["n_train_augmented"], info["dims"] = len(tr), len(train), k
            info["threshold"] = mc_threshold(len(train), k, rng)
    info["hold"] = cond_hold

    for _, mm in m.iterrows():
        mid = mm["measurement_id"]
        h, ws = feats[mid]
        base = {"measurement_id": mid, "date": mm["date"], "excitation": cond, "group": group_of(mm),
                "state": mm["state"], "damage_level": int(mm["damage_level"]), "reassembled": int(mm["reassembled"])}
        if cond_hold or h:
            n = max(len(ws), 1)
            for w in range(n):
                rows.append({**base, "win": w, "msd": None, "threshold": info.get("threshold"), "r": None,
                             "n_over_last3": None, "score": None, "grade": HELD, "hold": cond_hold or h})
            continue
        r, holds, msds = [], [], []
        for w in ws:
            if w["feat"] is None:
                r.append(None); msds.append(None); holds.append(w["hold"])
            else:
                d = float(msd(train, w["feat"][None, :])[0])
                msds.append(d); r.append(d / info["threshold"]); holds.append(None)
        grades, scores, counts = grade_sequence(r)
        for w, (ri, di, g, s, c, hh) in enumerate(zip(r, msds, grades, scores, counts, holds)):
            rows.append({**base, "win": w, "msd": di, "threshold": info["threshold"], "r": ri,
                         "n_over_last3": c, "score": s, "grade": g, "hold": hh})
    return rows, info


def rate(mask: pd.Series, judged: pd.Series) -> dict:
    n = int(judged.sum()); k = int((mask & judged).sum())
    return {"k": k, "n": n, "rate": (k / n) if n else None}


def evaluate(w: pd.DataFrame) -> dict:
    judged = w["grade"] != HELD
    warn = w["grade"] == "경고"
    up = w["grade"].isin(["주의", "경고"])
    fa_g, big, small = w["group"] == "오경보 평가", w["group"] == "큰 손상", w["group"] == "작은 손상"
    early = w["win"] < 2  # section 7: persistence cannot be judged
    fa = rate(warn & fa_g, judged & fa_g & ~early)
    det = rate(warn & big, judged & big & ~early)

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
    per_meas = (w[judged].groupby(["measurement_id", "group"])["grade"]
                .apply(lambda g: float((g == "경고").mean())).rename("warning_share").reset_index())
    per_meas["measurement_grade"] = np.where(per_meas["warning_share"] >= 0.5, "경고", "경고 아님")

    if fa["n"] == 0 or det["n"] == 0:
        decision = "판정 불가"
    else:
        ok = fa["rate"] <= 0.05 and det["rate"] >= 0.80 and bool(order)
        decision = "HW 검증 통과" if ok else "HW 검증 통과 못 함"
    return {
        "1_false_alarm_warning": {**fa, "limit": 0.05},
        "2_big_damage_warning": {**det, "limit": 0.80},
        "3_order": {"medians": meds, "pass": order},
        "4_small_damage": {"warning": rate(warn & small, judged & small), "caution_or_above": rate(up & small, judged & small)},
        "5_false_alarm_caution_or_above": rate(up & fa_g, judged & fa_g),
        "6_reassembly": {"reassembled": rate(warn & fa_g & re, judged & fa_g & re),
                         "other": rate(warn & fa_g & ~re, judged & fa_g & ~re)},
        "7_per_measurement": per_meas.to_dict("records"),
        "8_first_two_windows": (w[early & judged].groupby("group")["grade"].value_counts()
                                .unstack(fill_value=0).to_dict("index")),
        "held_windows": int((~judged).sum()),
        "danger_boundary": "미정",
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
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, trials: int = TRIALS) -> dict:
    global TRIALS
    summary_path = out_dir / "a1_hw_summary.json"
    if summary_path.exists():
        raise SystemExit(f"already run: {summary_path}")
    m = load_manifest(data_dir)
    first = m[m["state"] == "normal"].sort_values(["date", "measurement_id"]).iloc[0]
    channels = sorted(read_measurement(data_dir, first["file"]).columns)
    rng = np.random.default_rng(SEED)
    old, TRIALS = TRIALS, trials
    try:
        rows, infos = [], []
        for cond, mc in m.groupby("excitation", sort=True):
            r, info = run_condition(cond, mc, data_dir, channels, rng)
            rows += r; infos.append(info)
    finally:
        TRIALS = old
    w = pd.DataFrame(rows)
    w["reason"] = w.apply(reason, axis=1)
    w["status"] = STATUS
    result = evaluate(w)
    out_dir.mkdir(parents=True, exist_ok=True)
    w.to_csv(out_dir / "a1_hw_grades.csv", index=False, lineterminator="\n")
    files = ["manifest.csv"] + sorted(m["file"].unique())
    summary = {
        "design": "docs/AI2_A1_HW_RISK_DESIGN_v1.md",
        "design_sha256": sha256(DESIGN_DOC) if DESIGN_DOC.exists() else None,
        "code_commit": git_commit(),
        "input_md5": {f: md5(data_dir / f) for f in files},
        "channels": channels,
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
    print(f"false alarm {r['1_false_alarm_warning']}, big damage {r['2_big_damage_warning']}, "
          f"order {r['3_order']['pass']}")
    print(r["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
