# AI② 실시간 위험등급 서버 실행 안내

작성일: 2026-12-10 · 작성: AI② · 계약: [연동 계약 v2](AI2_BACKEND_JSON_CONTRACT_v2.md) · 코드: `src/hw_realtime/`

AI①의 `B2_RESULT`(충격 판정)와 `AI1_STATUS`(10초 상태)를 받아, 고정된 v3 규칙으로 위험등급을 매기고 BE로 `GRADE_EVENT`, `AI_STATUS`를 보낸다. 예전 서버(`src/api.py`, XGBoost 방식)와는 별개다.

## 1. 구성

| 파일 | 역할 |
|---|---|
| `contract.py` | 메시지 형식 검사 (계약 3절), 보류 문구표 (계약 6절) |
| `core.py` | 등급 계산 (v3와 같은 함수), 화면 모드, 전송 대기 목록 |
| `sender.py` | BE 전송, 재전송 (1, 2, 4…초, 최대 60초), 400·401·409는 재전송 안 함 |
| `app.py` | AI① 수신 주소 `POST /api/v1/ai1/b2-messages`, 상태 확인 `GET /api/v1/ai2/health` |
| `replay_demo.py` | AI① 합성 CSV를 `B2_RESULT` 메시지로 바꾸고 다시 보내기 (연동 테스트 6번, 연결 확인용) |

## 2. 설정 (환경 변수, 값은 메신저로 받고 저장소에 올리지 않음)

| 변수 | 필수 | 뜻 |
|---|---|---|
| `AI2_INGEST_TOKEN` | 예 | AI①이 AI②에 보낼 때 쓰는 토큰. 없으면 모든 요청이 401 |
| `AI2_BE_INGEST_URL` | 아니오 | BE 수신 주소. 없으면 BE로 보내지 않고 결과만 쌓음 (연습용) |
| `AI2_BE_TOKEN` | 아니오 | BE가 발급한 AI② 토큰 |
| `AI2_RUNTIME_DIR` | 아니오 | 전송 대기 목록 위치. 기본 `.ai2_runtime/` (git에 올리지 않음) |
| `AI2_HW_STATE_FILE` | 아니오 | v3 실측 결과 `hw_summary.json`. 없으면 모든 교량이 "검증 미실시"(`HOLD`) |

## 3. 실행

```bash
cd /Users/gnswl/Documents/INFRIUM/ai2
```
```bash
AI2_INGEST_TOKEN=<AI① 토큰> AI2_BE_INGEST_URL=<BE 주소> AI2_BE_TOKEN=<BE 토큰> .venv/bin/python -m uvicorn --factory src.hw_realtime.app:create_app --host 0.0.0.0 --port 8003
```

- 인증 없는 공개 인터넷에 열지 않는다. 개발 네트워크 안에서만 쓴다.
- 전송 대기 목록에는 **등급 결과만** 남는다 (원시 데이터 없음). 같은 `impact_event_id`는 다시 계산하지 않으므로, 서버를 다시 켜도 BE에 같은 내용이 간다.

## 4. 합성 데이터로 연결 확인 (연동 테스트 6번, 발표에는 쓰지 않음)

센서 없이 AI② 서버와 BE 연결이 끝까지 되는지 확인하는 용도다. **15주차 발표에는 합성 데이터를 쓰지 않는다** (발표는 HW 실측 데이터).

```bash
.venv/bin/python -m src.hw_realtime.replay_demo --data-dir data/raw/ai1_hw_demo_5104184 --post http://127.0.0.1:8003/api/v1/ai1/b2-messages --token <AI① 토큰>
```

- 120건, `demo: true`, `bridge_id`는 `DEMO_BOX`/`DEMO_TRUSS`. `impact_at`은 날짜 09:00 UTC부터 충격마다 60초씩 붙인 **임시 시각**이다 (합성 CSV에 절대 시각이 없음).
- 만든 메시지: `results/model_sets/hw_demo/ai1_b2_messages_demo.jsonl`
- 가짜 BE로 확인한 결과 (2026-12-10): 120건 모두 `201`, 교량마다 정상 40, 주의 10, 위험 10. v3 시연 결과(`results/model_sets/hw_demo/hw_summary.json`)와 같다.

## 5. 테스트

```bash
.venv/bin/python -m pytest -q tests/test_hw_realtime.py
```

| 테스트 | 계약 연동 테스트 |
|---|---|
| v3와 같은 r → 같은 등급·점수 | 1번 |
| 판정 보류 → `HELD`, 점수 `null`, 보류 문구 | 2번 |
| 중복·순서 뒤바뀜, 같은 ID 다른 내용 | 3번 |
| BE 503 뒤 재전송, 400·401·409 재전송 안 함 | 4번 |
| `AI1_STATUS` → `AI_STATUS` | 5번 (AI② 쪽) |
| 합성 시연 메시지 다시 보내기 | 6번 (AI② 쪽) |
| 화면 모드 (`GRADE`, `HOLD`, `DEMO`), 토큰·형식 오류, 재시작 | 추가 |

## 6. 아직 정할 것

- **AI② 서버를 어디서 띄울지** (개발 PC, Pi4, BE 서버 등). AI①이 접속할 수 있어야 한다. 정해지면 주소와 토큰을 AI①에 메신저로 보낸다.
- BE 수신 API 구현 뒤 실제 BE로 2·3·4·5·6번을 함께 확인한다.
