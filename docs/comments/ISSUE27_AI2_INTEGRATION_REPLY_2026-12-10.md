## [AI②] 이상 분석 연동 답변: AI① 질문 5개, BE 제안, 계약 v2 수정안

작성일: 2026-12-10 · 작성: AI② · 관련: 7555040307 (AI① 확인 질문), 7555161343 (BE 시각·ID 제안), 7553877440 (BE 3-4절 1·2·6번), 7555294849 (BE·FE 3·4·5번), [JSON 계약 v2 초안](../AI2_BACKEND_JSON_CONTRACT_v2_DRAFT.md)

### 0. 한눈에 보기

| 받는 사람 | 내용 | 볼 곳 |
|---|---|---|
| **AI①(제영)** | 질문 5개 답변. 메시지 2종류(`B2_RESULT`, `AI1_STATUS`)의 필드와 예시 | 1절, 3절 |
| **BE(보아)** | `impact_event_id` 키 동의, `AI1_STATUS` 처리 방식, 판정 1건 = POST 1회 | 2절, 3절 |
| **FE(정수)** | 3·4·5번 답변 확인, 남은 질문 2개 (검증 전 판정·알림 표시, AI 연결 끊김 표시) | 5절 |
| **HW(주은)** | `impact_event_id` 생성, 충격 시각 기준 확인 | 4절 |

**전체 흐름 (충격 1회 기준)**

```text
HW 충격 감지 (impact_event_id, impact_at 생성)
  → 30초 자유 진동 수집 → CSV → AI① B2 판정 (충격 후 약 30–35초)
  → AI② 위험등급 (1초 안)
  → BE 저장 → FE 알림·상세 표시
```

---

### 1. AI① 질문 답변

#### 질문 1. 10초 "정상값"에 무엇을 담을지: **제안하신 두 종류로 충분합니다**

B2는 충격이 있어야 판정이 나오므로, 10초마다 보낼 "정상 판정"은 없습니다. 그래서 역할을 이렇게 나누면 됩니다.

| 메시지 | 언제 | 담는 것 | AI②가 하는 일 |
|---|---|---|---|
| `B2_RESULT` | 충격 판정 직후 바로 (정상·이상·**보류 모두**) | 충격 1회의 판정 결과 | 위험등급을 매겨 BE로 바로 보냄 |
| `AI1_STATUS` | 10초마다 | AI① 동작 상태, 마지막 판정 정보 | BE의 "AI 마지막 확인 시각"만 갱신 |

- **정상 판정도 바로 보내 주세요.** "충격이 있었고 정상이었다"도 판정 결과입니다. 이걸 받아야 FE가 "마지막 판정: 정상, 12:30:05"를 보여 줄 수 있습니다.
- **판정 보류도 `B2_RESULT`로 보내 주세요** (`hold: true`, `hold_code`). AI②는 점수 없이 "판정 보류"로 넘깁니다. 보내지 않으면 충격이 있었는지조차 알 수 없습니다.

#### 질문 2. 전송 방식: **실시간은 JSON HTTP, 검증은 지금처럼 CSV 파일**

| 경로 | 방식 | 이유 |
|---|---|---|
| **실시간 운영** | AI①이 AI② 수신 주소로 JSON을 HTTP POST | 메시지 1건씩 바로 처리해야 함 |
| **실측 검증 (v3, 1회)** | 지금 합의된 공통 형식 CSV 파일 (`ai1_results.csv` + `experiment_labels.csv`) | 사전 고정한 v3 코드로 1회 실행. 형식을 바꾸지 않음 |

- AI② 수신 주소(가칭): `POST /api/v1/ai1/b2-messages` (`B2_RESULT`와 `AI1_STATUS` 둘 다 받음, `message_type`으로 구분)
- 응답: 새로 받음 `201`, 이미 받은 메시지 `200`(중복, 다시 처리하지 않음), 형식 오류 `422`
- 인증: 개발 단계는 고정 토큰 헤더 1개로 시작하고, 주소와 토큰은 메신저로 전달하겠습니다 (공개 저장소라 이슈에 적지 않음).
- 실시간 수신 코드는 아직 없습니다. 이 형식에 합의하면 AI②가 만들겠습니다. **등급 계산은 검증(v3)과 같은 함수를 그대로 씁니다** (실시간과 검증의 규칙이 달라지지 않게).

#### 질문 3. 정렬, 늦은 도착, 중복 키

| 항목 | AI② 처리 |
|---|---|
| 정렬 기준 | **`impact_at`** (도착 순서가 아님) |
| 늦게 온 결과 | 버리지 않고 저장·전달합니다. 다만 이미 더 늦은 `impact_at`의 판정이 있으면 "마지막 판정"을 바꾸지 않습니다. BE도 같은 규칙으로 `latest_event`를 갱신해 주세요 |
| 중복 키 | **`impact_event_id`** (BE 제안에 동의). 같은 키가 다시 오면 다시 처리하지 않고 `200`을 돌려줍니다 |
| `message_id` | 추적용으로만 씁니다. 재전송할 때도 같은 값을 유지해 주세요 |

- 검증용 CSV에도 `impact_event_id` 열을 넣어 주시면, 시험과 운영에서 같은 키를 쓸 수 있습니다 (v3는 기존 키 `experiment_id` + `window_start_us`로도 동작하므로 필수는 아닙니다).

#### 질문 4. `impact_at` 전달과 시간대: **AI②가 BE로 넘기고, UTC `Z`로 통일합니다**

- AI②는 AI①에게 받은 `impact_at`을 **바꾸지 않고 그대로** BE에 넘깁니다.
- 형식: ISO 8601, UTC, 밀리초까지. 예: `2026-12-15T05:12:30.123Z`
- 시각은 세 가지로 구분합니다.

| 필드 | 뜻 | 만드는 곳 |
|---|---|---|
| `impact_at` | 실제 충격 시각 (Pi4 UTC 기준) | HW → AI① |
| `judged_at` | AI① 판정 완료 시각 | AI① |
| `graded_at` | AI② 등급 계산 시각 | AI② |

- `impact_at`에서 `graded_at`까지가 알림 지연입니다. 대부분 30초 자유 진동 수집 시간이라, FE에는 "충격 후 약 30초 뒤 판정"으로 안내하면 됩니다.

#### 질문 5. 원시 파형: **AI②에는 필요 없습니다**

AI②는 AI① 판정 결과에 등급만 매깁니다. 원시 파형은 받지도 저장하지도 않습니다.

| 구분 | 필드 |
|---|---|
| **필수** (등급 계산) | `score_ratio`, `hold`, `hold_code` |
| **있으면 좋음** (사유 문구, 상세 화면) | `ind_f1_hz`, `ind_f2_hz`, `ind_d_f1_pct`, `ind_d_f2_pct`, `ind_decay_s`, `ind_peak_ratio1` |

---

### 2. BE 제안 답변

| BE 제안 | AI② 답 |
|---|---|
| 중복 키 `impact_event_id` | **동의.** AI① → AI② → BE까지 값을 바꾸지 않고 넘깁니다 |
| 공통 시계 Pi4 UTC, `impact_at`은 HW CSV 샘플 시각에서 계산 | **동의.** AI②는 시각을 새로 만들지 않고 그대로 넘깁니다 |
| `AI1_STATUS`를 AI②를 거쳐 보낼지 | **AI②를 거쳐 보냅니다.** AI → BE 통로를 하나로 두기 위해서입니다. BE는 저장하지 않고 교량별 "AI 마지막 확인 시각"만 갱신하면 됩니다 (3절 예시) |
| v2 JSON 1개 = POST 1회 | **실시간은 판정 1건 = POST 1회**로 보냅니다 (`events[]`에 1건). 같은 주소 `POST /api/v1/ai2-hw-grades/ingest/`를 씁니다 |

- **재전송:** BE가 응답하지 않거나 `5xx`면 AI②가 1, 2, 4, 8…초 간격(최대 60초)으로 다시 보냅니다. 보내지 못한 **결과**(원시 데이터 아님)는 AI②가 작은 전송 대기 목록으로 보관했다가, 전송되면 지웁니다. 중복은 `impact_event_id`로 막히므로 여러 번 보내도 안전합니다.
- **`latest_event` 갱신:** 도착 순서가 아니라 `impact_at`이 더 늦을 때만 바꿔 주세요.

---

### 3. 계약 v2 수정안 (합의되면 계약 문서에 반영)

#### 3-1. AI① → AI②: `B2_RESULT` (충격 1회)

```json
{
  "message_type": "B2_RESULT",
  "message_id": "ai1-7f3c2a10",
  "impact_event_id": "3f2b8c4e-1d2a-4b7e-9c1f-6a5d4e3b2a10",
  "bridge": "TRUSS",
  "ai1_model": "B2_HW_FREEDECAY_FREQ",
  "ai1_model_version": "1.0",
  "impact_at": "2026-12-15T05:12:30.123Z",
  "judged_at": "2026-12-15T05:13:02.400Z",
  "score_ratio": 1.42,
  "anomaly_score": 1.42,
  "ai1_threshold": 1.0,
  "ai1_anomaly": true,
  "hold": false,
  "hold_code": "",
  "hold_reason": "",
  "ind_f1_hz": 47.3,
  "ind_d_f1_pct": -1.42,
  "ind_d_f2_pct": -0.95,
  "demo": false
}
```

#### 3-2. AI① → AI②: `AI1_STATUS` (10초마다, 교량마다)

```json
{
  "message_type": "AI1_STATUS",
  "message_id": "ai1-status-TRUSS-20261215T051240Z",
  "bridge": "TRUSS",
  "status_at": "2026-12-15T05:12:40.000Z",
  "ai1_state": "OK",
  "ai1_model_version": "1.0",
  "last_impact_event_id": "3f2b8c4e-1d2a-4b7e-9c1f-6a5d4e3b2a10",
  "last_impact_at": "2026-12-15T05:12:30.123Z"
}
```

- `ai1_state` 값(제안): `OK`(정상 동작) / `BASELINE_COLLECTING`(기준 수집 중) / `ERROR`(판정 불가). 값 목록은 AI①이 정해 주세요.

#### 3-3. AI② → BE: 충격 판정 1건

```json
{
  "schema_version": "ai2-hw-grade-v2-draft",
  "message_type": "GRADE_EVENT",
  "demo": false,
  "provenance": {"ai2_code_commit": "…", "ai1_model_version": "1.0"},
  "bridges": [{
    "bridge": "TRUSS",
    "models": [{"model_family": "B2", "ai1_model_version": "1.0", "hw_state_code": "NOT_VALIDATED"}],
    "display": {"mode": "HOLD", "text": "AI 판정 보류"}
  }],
  "events": [{
    "impact_event_id": "3f2b8c4e-1d2a-4b7e-9c1f-6a5d4e3b2a10",
    "bridge": "TRUSS",
    "ai1_model": "B2_HW_FREEDECAY_FREQ",
    "ai1_model_version": "1.0",
    "impact_at": "2026-12-15T05:12:30.123Z",
    "judged_at": "2026-12-15T05:13:02.400Z",
    "graded_at": "2026-12-15T05:13:02.650Z",
    "score_ratio": 1.42,
    "risk_score": 36.9,
    "risk_level": "CAUTION",
    "risk_level_ko": "주의",
    "hold_code": "",
    "reason": "AI① r 1.42 → 주의 36.9점"
  }]
}
```

- 판정 보류면 `risk_score: null`, `risk_level: "HELD"`, `hold_code`에 사유 코드가 들어갑니다.

#### 3-4. AI② → BE: 상태 갱신 (10초마다)

```json
{
  "schema_version": "ai2-hw-grade-v2-draft",
  "message_type": "AI_STATUS",
  "demo": false,
  "bridges": [{"bridge": "TRUSS", "ai_status_at": "2026-12-15T05:12:40.000Z", "ai1_state": "OK"}],
  "events": []
}
```

- BE는 `events`가 비어 있으면 아무것도 저장하지 않고, 교량별 `ai_status_at`만 갱신하면 됩니다.

#### 3-5. 기존 초안에서 바뀌는 것

| 항목 | 바뀜 |
|---|---|
| 추가 필드 | `message_type`, `impact_event_id`, `impact_at`, `judged_at`, `graded_at`, `hold_code`, `bridges[].ai_status_at`, `bridges[].ai1_state` |
| 중복 키 | 운영: `impact_event_id` / 검증 파일: 기존 키 유지 |
| `ai1_role`, `experiment_id`, `window_start_us` | 검증 파일에서만 씀. 운영 메시지에서는 빠져도 됨 |

---

### 4. HW 확인 부탁 (BE 7555161343에서 이어짐)

1. `impact_event_id`(UUID)를 Pi4에서 충격마다 만들어 CSV에 넣어 주실 수 있나요?
2. `impact_at`은 어느 순간인가요? AI② 제안: **충격 봉우리가 처음 나타난 샘플의 시각**(Pi4 UTC). 파형 CSV는 그보다 0.5초 앞에서 시작합니다.
3. Pi4 NTP 동기화 상태를 확인해 주세요. 시계가 틀리면 BE의 전후 5분 연결이 어긋납니다.

### 5. FE 답변(7555294849) 확인과 남은 질문 2개

**확인했습니다. 그대로 따르겠습니다.**
- 판정 오래됨: 마지막 `impact_at`에서 24시간. 마지막 등급·점수·시각은 유지.
- 색·문구: 정상 초록, 주의 노랑, 경고 주황, 위험 빨강, AI 판정 보류 회색. 디지털 트윈은 교량 이름 옆.
- 알림: `WARNING`, `DANGER`만. `CAUTION`은 대시보드와 이력만.
- 합성 시연: 별도 탭, "합성 시연 (검증 아님)" 배지.

**남은 질문 1. 검증 전 판정과 알림**
- 고정된 v3 규칙상, 그 교량에 **"HW 적합" 판정이 나오기 전**(실측 검증 전)에는 `display.mode`가 `HOLD`입니다. 이때도 판정 결과(등급·점수)는 BE에 저장됩니다.
- 이 기간에 `WARNING`·`DANGER` 판정이 들어오면 어떻게 보일지 정해 주세요.
  - 안 A (AI② 추천): 교량 상태는 "AI 판정 보류"(회색)로 두고, 이벤트 이력에만 "검증 전 참고" 표시와 함께 등급을 보여 줌. **알림은 띄우지 않음**
  - 안 B: 알림도 띄우되 "검증 전 참고" 문구를 붙임
- AI②가 안 A를 추천하는 이유: 검증하지 않은 모델의 경고로 알림을 띄우면, 사용자가 검증된 판단으로 오해할 수 있습니다.

**남은 질문 2. "AI 연결 끊김" 표시**
- "판정 오래됨"(24시간)은 충격이 없어서 생길 수 있습니다. AI가 멈춘 것과는 다릅니다.
- 그래서 `AI1_STATUS`로 갱신되는 `ai_status_at`이 **60초** 넘게 멈추면 "AI 연결 끊김"을 따로 표시하자고 제안합니다 (10초 주기의 6배, BE 장치 상태의 `stale_after`와 같은 방식).

**참고:** 이벤트 하나가 판정 보류(`HELD`)일 때는 `hold_code`에 맞는 짧은 사유를 함께 보여 주면 좋습니다 (예: `RETAP` → "재충격으로 판정 보류"). 문구 표는 AI①의 `hold_code` 목록으로 AI②가 만들어 계약 문서에 넣겠습니다.

### 6. 참고: 센서 변경 확인

- HW#3, BE#7에서 가속도 센서가 **MPU-6050**(약 195Hz)인 것을 확인했습니다. AI② v3 설계서에는 이전 계획(LIS2DW12)이 적혀 있습니다.
- **AI② 등급 규칙은 AI①의 r 값만 쓰므로 센서가 바뀌어도 그대로입니다.** 고정 문서인 v3 설계서는 고치지 않고, 위험도 산출 방식 (안) 9절에 변경을 기록했습니다.
- 195Hz에서 측정 가능한 진동수는 약 97Hz까지입니다. B2 판정이 가능한지(특히 2차 진동수)는 AI①이 HW에 물은 샘플링 설정 답변으로 판단해 주세요.

### 7. 다음 단계와 최소 연동 테스트

**순서**
1. 이 수정안에 AI①·BE가 동의 → AI②가 계약 v2 문서를 고치고 "초안"을 뗌
2. AI② 실시간 수신 코드 작성 (등급 함수는 v3와 같은 것)
3. 아래 테스트를 센서 없이 먼저 진행

| # | 테스트 | 통과 기준 | 함께 할 사람 |
|---|---|---|---|
| 1 | 같은 r 값을 실시간 경로와 v3 파일 경로에 넣기 | 등급·점수 같음 | AI② |
| 2 | 보류 메시지 (`hold_code: SHORT_DECAY`) | `HELD`, `risk_score: null`, BE에 그대로 저장 | AI②, BE |
| 3 | 같은 `impact_event_id` 2번 + 순서를 바꾼 3건 | BE에 중복 없음, `latest_event`는 `impact_at`이 가장 늦은 것 | AI②, BE |
| 4 | BE를 잠시 끈 상태에서 판정 1건 | BE가 다시 켜진 뒤 재전송으로 1건 저장 | AI②, BE |
| 5 | `AI1_STATUS` 10초 | BE `ai_status_at`이 갱신되고, 60초 멈추면 "AI 연결 끊김" 표시 | AI①, AI②, BE, FE |
| 6 | 합성 시연 120건에 임시 `impact_at`·`impact_event_id`를 붙여 시간순 전송 | BE 120건, 등급 분포가 시연 결과와 같음 (15주차 발표 시연용) | AI①, AI②, BE |
