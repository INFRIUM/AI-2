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

## 2. 설정 (환경 변수, 값은 메신저로 받고 저장소에 올리지 않음)

| 변수 | 필수 | 뜻 |
|---|---|---|
| `AI2_INGEST_TOKEN` | 예 | AI①이 AI②에 보낼 때 쓰는 토큰. 없으면 모든 요청이 401 |
| `AI2_BE_INGEST_URL` | 아니오 | BE 수신 주소. 없으면 BE로 보내지 않고 결과만 쌓음 |
| `AI2_BE_TOKEN` | 아니오 | BE가 발급한 AI② 토큰 |
| `AI2_RUNTIME_DIR` | 아니오 | 전송 대기 목록 위치. 기본 `.ai2_runtime/` (git에 올리지 않음) |
| `AI2_HW_STATE_FILE` | 아니오 | v3 실측 결과 `hw_summary.json`. 없으면 모든 교량이 "검증 미실시"(`HOLD`) |

## 3. 실행

**한 번에 실행 (권장):** AI② 서버와 ngrok 터널을 함께 띄운다. Ctrl+C 한 번으로 둘 다 끈다.

```bash
scripts/ai2_realtime_up.sh
```

- 설정은 저장소 폴더의 `.env.ai2_realtime`(권한 600, `.gitignore`의 `.env.*`로 올라가지 않음)에서 읽는다: `AI2_BE_INGEST_URL`, `AI2_BE_TOKEN`, `AI2_INGEST_TOKEN`, `AI2_PUBLIC_DOMAIN`(ngrok 고정 도메인), `AI2_PORT`(기본 8003).
- 주소와 포트는 고정이다: 내부 `http://127.0.0.1:8003`, 외부 `https://<AI2_PUBLIC_DOMAIN>` (ngrok 계정에 주어진 고정 도메인). 다시 켜도 바뀌지 않으므로 AI①에 한 번만 알려 주면 된다.
- AI① 수신 주소: `https://<AI2_PUBLIC_DOMAIN>/api/v1/ai1/b2-messages`. 토큰 없는 요청은 401.
- 로그: `.ai2_runtime/server.log`, `.ai2_runtime/ngrok.log`. 서버 기록(GET/POST 요청 줄, AI① 메시지 내용과 등급, BE 전송 결과, 거절 사유)은 실행한 터미널에도 보인다. 색: 2xx·전송 완료 초록, 4xx·5xx·거절 빨강, 재전송 노랑, 등급은 FE 색(정상 초록, 주의 노랑, 경고 주황, 위험 빨강, 보류 회색). 다른 터미널에서 색까지 보려면 `tail -f .ai2_runtime/server.log | awk -f scripts/ai2_log_color.awk`
- 포트 8003이나 다른 ngrok이 이미 쓰이고 있으면 시작하지 않고 알려 준다.
- AI① 토큰(`AI2_INGEST_TOKEN`)은 AI②가 만들어 AI①에 메신저로 준다.

아래는 변수를 직접 적는 방식이다.

```bash
cd /Users/gnswl/Documents/INFRIUM/ai2
```
```bash
AI2_INGEST_TOKEN=<AI① 토큰> AI2_BE_INGEST_URL=<BE 주소> AI2_BE_TOKEN=<BE 토큰> .venv/bin/python -m uvicorn --factory src.hw_realtime.app:create_app --host 0.0.0.0 --port 8003
```

- 인증 없는 공개 인터넷에 열지 않는다. 개발 네트워크 안에서만 쓴다.
- 전송 대기 목록에는 **등급 결과만** 남는다 (원시 데이터 없음). 같은 `impact_event_id`는 다시 계산하지 않으므로, 서버를 다시 켜도 BE에 같은 내용이 간다.

## 4. 실측 데이터 연동 (2026-12-10 목표)

**합성(가짜) 데이터는 연동 테스트에도 발표에도 쓰지 않는다.** 연동은 HW 실측 데이터로 확인한다.

| 순서 | 할 일 | 담당 |
|---|---|---|
| 1 | BE 개발 서버 주소와 AI② 토큰 받기 (메신저) | BE → AI② |
| 2 | AI② 서버를 띄울 곳 정하고 실행 (3절 명령, `AI2_BE_INGEST_URL`·`AI2_BE_TOKEN` 설정) | AI② |
| 3 | AI② 수신 주소와 AI① 토큰을 AI①에 전달 (메신저) | AI② → AI① |
| 4 | `AI1_STATUS` 10초 → BE `ai_status_at` 갱신 확인 | AI①, AI②, BE |
| 5 | HW 실측 충격 1회 → AI① `B2_RESULT` → AI② → BE 이벤트 저장 확인 (`impact_event_id`, `impact_at` 유지) | HW, AI①, AI②, BE |
| 6 | 같은 충격 재전송 → BE 중복 없음, 판정 보류 충격 → `HELD`·점수 `null` 저장 확인 | AI①, AI②, BE |

- 실측 검증 판정(v3) 전이므로 BE 화면은 `HOLD`("AI 판정 보류")이고 알림은 생기지 않는 것이 정상이다.
- 상태 확인: `GET /api/v1/ai2/health` (`outbox`의 `sent`, `pending`, `failed` 수)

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
| 화면 모드 (`GRADE`, `HOLD`, `DEMO`), 토큰·형식 오류, 재시작 | 추가 (가짜 BE, 코드 확인용) |

## 6. 아직 정할 것

- **AI② 서버를 어디서 띄울지** (개발 PC, Pi4, BE 서버 등). AI①이 접속할 수 있어야 한다. 정해지면 주소와 토큰을 AI①에 메신저로 보낸다.
- BE 수신 API는 구현됨 (#27 7556332779). 4절 순서로 실측 연동을 확인한다.
