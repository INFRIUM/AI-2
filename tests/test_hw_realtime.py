"""Realtime AI2 grading checks with a fake BE (no real HW data, no network)."""
import json

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.hw_realtime.app import PATH, create_app
from src.hw_realtime.contract import B2Result
from src.hw_realtime.core import Grader, grade_one, load_hw_states
from src.hw_realtime.sender import BeSender, backoff
from src.model_sets.hw_grade import grade_b2

TOKEN = "t-ai1"
H = {"Authorization": f"Bearer {TOKEN}"}


class FakeBE:
    def __init__(self, codes=None):
        self.codes = list(codes or [])
        self.received = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.received.append({"auth": request.headers.get("authorization"), "body": body})
        code = self.codes.pop(0) if self.codes else 201
        return httpx.Response(code, json={"ok": code < 300})


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def msg(i=1, r=1.42, impact_at="2026-12-15T05:12:30.123Z", **kw):
    m = {"message_type": "B2_RESULT", "message_id": f"m{i}", "impact_event_id": f"id-{i}",
         "impact_at": impact_at, "bridge_id": "BRIDGE_DEV", "bridge": "TRUSS",
         "judged_at": "2026-12-15T05:13:02.400Z", "ai1_model": "B2_HW_FREEDECAY_FREQ",
         "ai1_model_version": "1.0", "ai1_baseline_id": "TRUSS_B2_1.0", "score_ratio": r,
         "anomaly_score": r, "ai1_threshold": 1.0, "ai1_anomaly": bool(r and r > 1), "hold": False,
         "hold_code": "", "hold_reason": "", "ind_f1_hz": 47.3, "demo": False}
    m.update(kw)
    return m


def make(tmp_path, codes=None, states=None, url="http://be.test/api/v1/ai2-hw-grades/ingest/"):
    be, clock = FakeBE(codes), Clock()
    grader = Grader(tmp_path / "rt", states or {})
    sender = BeSender(url, "t-be", client=httpx.Client(transport=httpx.MockTransport(be.handler)), clock=clock)
    client = TestClient(create_app(grader, sender, token=TOKEN, retry_loop=False))
    return client, grader, sender, be, clock


def test_same_rule_as_v3():
    rs = [0.0, 0.3, 1.0, 1.0001, 1.5, 2.0, 2.5, 3.0, 3.9, 4.5]
    g = grade_b2(pd.DataFrame({"r": rs, "held": [False] * len(rs)}))
    for r, exp_g, exp_s in zip(rs, g["grade"], g["score"]):
        assert grade_one(r, False) == (exp_g, exp_s)


@pytest.mark.parametrize(("ratio", "level", "score"), [
    (1.0, "NORMAL", 26.0),
    (2.0, "CAUTION", 49.0),
    (2.5, "WARNING", 64.0),
    (3.0, "WARNING", 79.0),
    (3.5, "DANGER", 89.5),
    (13.1, "DANGER", 100.0),
])
def test_shock_grade_delivery_and_deduplication(tmp_path, ratio, level, score):
    client, grader, _, be, _ = make(tmp_path)
    event = dict(message_type="SHOCK_EVENT", shock_event_id="e21fa27d-6964-4357-ba1c-8c5cc6b00714",
                 bridge="TRUSS", bridge_id="BRIDGE_DEV", start_at="2026-12-10T00:00:00Z",
                 end_at="2026-12-10T00:00:02Z", judged_at="2026-12-10T00:00:03Z",
                 duration_s=2, max_peak_g=ratio * 0.031, threshold_g=0.031, score_ratio=ratio,
                 top_sensor="S1", ai1_model="SHOCK", ai1_model_version="1.0", demo=False)
    assert client.post(PATH, json=event).status_code == 401
    assert client.post(PATH, json={**event, "threshold_g": 0}, headers=H).status_code == 422
    response = client.post(PATH, json=event, headers=H)
    assert response.status_code == 201
    assert response.json()["risk_level"] == level
    assert response.json()["risk_score"] == score
    assert grader.counts() == {"sent": 1}

    payload = be.received[0]["body"]
    assert payload["message_type"] == "GRADE_EVENT"
    assert payload["demo"] is False
    assert payload["bridges"][0]["display"]["mode"] == "GRADE"
    graded = payload["events"][0]
    assert graded["impact_event_id"] == event["shock_event_id"]
    assert graded["impact_at"] == event["start_at"]
    assert graded["ai1_model"] == "SHOCK"
    assert (graded["risk_level"], graded["risk_score"]) == (level, score)

    restarted, _, _, restarted_be, _ = make(tmp_path)
    retry = restarted.post(PATH, json=event, headers=H)
    assert retry.status_code == 200 and retry.json()["duplicate"]
    assert restarted.post(PATH, json={**event, "top_sensor": "S2"}, headers=H).status_code == 409
    assert not restarted_be.received


def test_grade_event_and_be_delivery(tmp_path):
    client, grader, sender, be, _ = make(tmp_path)
    res = client.post(PATH, json=msg(), headers=H)
    assert res.status_code == 201 and res.json()["risk_level"] == "CAUTION"
    assert len(be.received) == 1 and be.received[0]["auth"] == "Bearer t-be"
    p = be.received[0]["body"]
    assert p["schema_version"] == "ai2-hw-grade-v2" and p["message_type"] == "GRADE_EVENT"
    e = p["events"][0]
    assert e["impact_event_id"] == "id-1" and e["impact_at"] == "2026-12-15T05:12:30.123Z"
    assert e["bridge_id"] == "BRIDGE_DEV" and e["risk_level_ko"] == "주의" and 26 < e["risk_score"] < 49
    assert e["graded_at"].endswith("Z") and e["ind_f1_hz"] == 47.3
    assert p["bridges"][0]["display"]["mode"] == "HOLD"
    assert p["bridges"][0]["models"][0]["hw_state_code"] == "NOT_VALIDATED"
    assert grader.counts() == {"sent": 1}


def test_held_keeps_null_and_text(tmp_path):
    client, _, _, be, _ = make(tmp_path)
    client.post(PATH, json=msg(r=None, hold=True, hold_code="RETAP;MISSING", hold_reason="x"), headers=H)
    e = be.received[0]["body"]["events"][0]
    assert e["risk_level"] == "HELD" and e["risk_score"] is None
    assert e["hold_text"] == "재충격으로 판정 보류, 데이터 누락으로 판정 보류"
    assert e["reason"].startswith("판정 보류")
    client.post(PATH, json=msg(2, r=None), headers=H)
    assert be.received[1]["body"]["events"][0]["hold_text"] == "AI① 점수 없음으로 판정 보류"


def test_duplicate_conflict_and_order(tmp_path):
    client, _, _, be, _ = make(tmp_path)
    for i, t in ((2, "2026-12-15T05:20:00.000Z"), (1, "2026-12-15T05:10:00.000Z"), (3, "2026-12-15T05:30:00.000Z")):
        assert client.post(PATH, json=msg(i, impact_at=t), headers=H).status_code == 201
    again = client.post(PATH, json=msg(1, impact_at="2026-12-15T05:10:00.000Z"), headers=H)
    assert again.status_code == 200 and again.json()["duplicate"] is True and again.json()["conflict"] is False
    other = client.post(PATH, json=msg(1, r=3.5, impact_at="2026-12-15T05:10:00.000Z"), headers=H)
    assert other.status_code == 200 and other.json()["conflict"] is True
    assert len(be.received) == 3
    assert sorted(x["body"]["events"][0]["impact_at"] for x in be.received)[-1] == "2026-12-15T05:30:00.000Z"


def test_be_down_then_retry(tmp_path):
    client, grader, sender, be, clock = make(tmp_path, codes=[503])
    client.post(PATH, json=msg(), headers=H)
    assert grader.counts() == {"pending": 1}
    assert sender.flush(grader) == {"sent": 0, "retry": 0, "failed": 0}
    clock.t = backoff(1) + 0.01
    assert sender.flush(grader)["sent"] == 1 and grader.counts() == {"sent": 1}
    assert [backoff(n) for n in (1, 2, 3, 4, 8)] == [1, 2, 4, 8, 60]


def test_concurrent_flush_posts_once(tmp_path):
    """Background flush and the retry thread must not post the same pending event twice."""
    import threading
    gate, entered = threading.Event(), threading.Event()
    received = []

    def slow(request):
        received.append(1)
        entered.set()
        gate.wait(2)
        return httpx.Response(201)

    grader = Grader(tmp_path / "rt", {})
    sender = BeSender("http://be.test/x", "t", client=httpx.Client(transport=httpx.MockTransport(slow)))
    grader.accept_result(B2Result.model_validate(msg()), msg())
    first = threading.Thread(target=sender.flush, args=(grader,))
    first.start()
    assert entered.wait(2)
    second = threading.Thread(target=sender.flush, args=(grader,))
    second.start()
    gate.set()
    first.join(2), second.join(2)
    assert len(received) == 1 and grader.counts() == {"sent": 1}


@pytest.mark.parametrize("code", [400, 401, 409])
def test_client_errors_not_retried(tmp_path, code):
    client, grader, sender, be, clock = make(tmp_path, codes=[code])
    client.post(PATH, json=msg(), headers=H)
    clock.t = 999
    sender.flush(grader)
    assert grader.counts() == {"failed": 1} and len(be.received) == 1


def test_status_forwarded(tmp_path):
    client, _, _, be, _ = make(tmp_path)
    s = {"message_type": "AI1_STATUS", "message_id": "s1", "bridge_id": "BRIDGE_DEV", "bridge": "TRUSS",
         "status_at": "2026-12-15T05:12:40.000Z", "ai1_state": "OK", "ai1_model_version": "1.0", "demo": False}
    assert client.post(PATH, json=s, headers=H).status_code == 200
    p = be.received[0]["body"]
    assert p["message_type"] == "AI_STATUS" and p["events"] == []
    assert p["bridges"][0] == {"bridge_id": "BRIDGE_DEV", "bridge": "TRUSS",
                               "ai_status_at": "2026-12-15T05:12:40.000Z", "ai1_state": "OK"}


def test_display_modes(tmp_path):
    summary = tmp_path / "s.json"
    summary.write_text(json.dumps({"demo": False, "results": {
        "TRUSS B2_HW_FREEDECAY_FREQ 1.0": {"bridge": "TRUSS", "family": "B2", "state": "HW 적합"}}}))
    states = load_hw_states(summary)
    client, _, _, be, _ = make(tmp_path, states=states)
    client.post(PATH, json=msg(1), headers=H)
    client.post(PATH, json=msg(2, bridge="BOX"), headers=H)
    client.post(PATH, json=msg(3, demo=True), headers=H)
    modes = [x["body"]["bridges"][0]["display"]["mode"] for x in be.received]
    assert modes == ["GRADE", "HOLD", "DEMO"]


def test_auth_and_validation(tmp_path):
    client, *_ = make(tmp_path)
    assert client.post(PATH, json=msg()).status_code == 401
    assert client.post(PATH, json=msg(), headers={"Authorization": "Bearer no"}).status_code == 401
    bad = client.post(PATH, json=msg(impact_at="2026-12-15 05:12:30"), headers=H)
    assert bad.status_code == 422 and "impact_at" in json.dumps(bad.json())
    assert client.post(PATH, json=msg(bridge="X"), headers=H).status_code == 422
    assert client.post(PATH, json={"message_type": "OTHER"}, headers=H).status_code == 422


def test_restart_keeps_duplicates_stable(tmp_path):
    client, _, _, be, _ = make(tmp_path)
    client.post(PATH, json=msg(), headers=H)
    first = be.received[0]["body"]
    client2, grader2, _, be2, _ = make(tmp_path)
    res = client2.post(PATH, json=msg(), headers=H)
    assert res.status_code == 200 and res.json()["duplicate"] is True and be2.received == []
    assert grader2.items["id-1"]["payload"] == first


def test_dry_run_without_be_url(tmp_path):
    client, grader, *_ = make(tmp_path, url=None)
    assert client.post(PATH, json=msg(), headers=H).status_code == 201
    assert grader.counts() == {"pending": 1}

