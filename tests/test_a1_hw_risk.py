"""Synthetic checks for the A1 HW risk design (no real HW data)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.model_sets import a1_hw_risk as a


def ar2(n, a1, a2, rng):
    x = np.zeros(n)
    e = rng.normal(size=n)
    for i in range(2, n):
        x[i] = a1 * x[i - 1] + a2 * x[i - 2] + e[i]
    return x


def test_ar_coef_recovers_ar2():
    x = ar2(4000, 1.5, -0.7, np.random.default_rng(0))
    c = a.ar_coef(x)
    assert abs(c[0] - 1.5) < 0.05 and abs(c[1] + 0.7) < 0.05 and np.abs(c[2:]).max() < 0.05


def test_grade_sequence_persistence_and_score_bands():
    g, s, c = a.grade_sequence([0.5, 1.5, 1.2, 0.8, 2.0, 1.1, None, 3.0])
    assert g == ["정상", "주의", "경고", "정상", "경고", "경고", a.HELD, "경고"]
    assert s[0] == pytest.approx(13)
    assert s[1] == pytest.approx(39)
    assert s[2] == 49            # 26*1.2 = 31.2 lifted to warning floor
    assert s[3] == pytest.approx(26 * 0.8)  # r <= 1 is normal even if persistence count is high
    assert c[:2] == [None, None]


def test_score_cap():
    assert a.score(10, "경고") == 79
    assert a.score(10, "주의") == 49


def test_decimate_rule():
    x = np.random.default_rng(1).normal(size=(2000, 2))
    assert a.to_100hz(x, 100).shape == (2000, 2)
    assert a.to_100hz(x, 200).shape == (1000, 2)
    with pytest.raises(a.InputError):
        a.to_100hz(x, 150)


def _make(tmp_path, n_normal_days=4, fs=100, seconds=10 + 10.24 * 6 + 1):
    rng = np.random.default_rng(7)
    n = int(seconds * fs)
    rows = []

    def write(mid, date, state, level, a1):
        sig = pd.DataFrame({ch: ar2(n, a1 + 0.002 * rng.normal(), -0.7, rng) for ch in ("s1_z", "s2_z")})
        sig.insert(0, "time_s", np.arange(n) / fs)
        sig.to_csv(tmp_path / f"{mid}.csv", index=False)
        rows.append({"measurement_id": mid, "file": f"{mid}.csv", "date": date, "state": state,
                     "damage_level": level, "fs": fs, "reassembled": 1 if mid == "N3" else 0})

    for d in range(n_normal_days):
        write(f"N{d}", f"2026-12-0{d + 1}", "normal", 0, 1.5)
    write("D1", "2026-12-08", "damage", 1, 1.45)
    write("D2", "2026-12-09", "damage", 2, 1.2)
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)


def test_run_on_synthetic(tmp_path):
    _make(tmp_path)
    out = tmp_path / "out"
    s = a.run(tmp_path, out, trials=50)
    r = s["result"]
    assert s["channels"] == ["s1_z", "s2_z"]
    cond = s["conditions"][0]
    assert cond["train_days"] == ["2026-12-01", "2026-12-02"] and cond["hold"] is None
    assert cond["n_train_augmented"] == 2 * 6 * 20
    assert r["2_big_damage_warning"]["n"] == 4 and r["2_big_damage_warning"]["rate"] == 1.0
    assert r["1_false_alarm_warning"]["n"] == 8
    assert "큰 손상" in r["8_first_two_windows"]
    g = pd.read_csv(out / "a1_hw_grades.csv")
    assert set(g["group"]) == {"학습", "오경보 평가", "작은 손상", "큰 손상"}
    assert "위험" not in set(g["grade"])
    assert json.loads((out / "a1_hw_summary.json").read_text())["input_md5"]["manifest.csv"]
    with pytest.raises(SystemExit):
        a.run(tmp_path, out, trials=50)


def test_too_few_normal_days_holds_everything(tmp_path):
    _make(tmp_path, n_normal_days=2)
    s = a.run(tmp_path, tmp_path / "o", trials=10)
    assert s["conditions"][0]["hold"].startswith("정상 날짜 2일")
    assert s["result"]["decision"] == "판정 불가"


def test_manifest_validation(tmp_path):
    _make(tmp_path)
    m = pd.read_csv(tmp_path / "manifest.csv")
    m.loc[0, "damage_level"] = 1
    m.to_csv(tmp_path / "manifest.csv", index=False)
    with pytest.raises(a.InputError):
        a.run(tmp_path, tmp_path / "o", trials=10)
