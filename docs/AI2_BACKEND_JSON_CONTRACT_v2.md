# AI② HW 위험등급 연동 계약 v2 (확정)

확정일: 2026-12-10 · 작성: AI② · 관련: #27 · 대상: AI①, AI②, BE, FE, HW

- 합의 근거 (#27): 7555347539 (AI② 수정안), 7555501347 (AI① 동의), 7555775253 (BE 동의·응답 규칙·요청), 7555892179 (AI① `bridge_id` 반영), 7555697946 (HW 요청), 7555294849 (FE 표시 규칙)
- 이전 문서: [v2 초안](AI2_BACKEND_JSON_CONTRACT_v2_DRAFT.md) (2026-12-07, 기록용), [v1](AI2_BACKEND_JSON_CONTRACT_v1.md) (예전 XGBoost 방식, 폐기)
- 등급 규칙: [HW 등급 설계 v3](AI2_HW_GRADE_DESIGN_v3.md) 3절 (고정, 이 계약으로 바꾸지 않음)

## 1. 전체 흐름

```text
HW (Pi4)   충격 감지 → impact_event_id(UUID), impact_at 생성 → 파형 CSV + 메타데이터
  ↓ 파일 (첫 시험) / POST /api/v1/b2/impacts (운영, AI① 수신)
AI①        B2 판정 (충격 후 약 30–35초)
  ↓ POST (AI② 수신): B2_RESULT (충격마다), AI1_STATUS (10초마다)
AI②        위험등급 계산 (v3 규칙)
  ↓ POST /api/v1/ai2-hw-grades/ingest/ (BE 수신): GRADE_EVENT, AI_STATUS
BE         저장, 알림 생성
  ↓
FE         대시보드, 알림, 이벤트 상세
```

| 원칙 | 내용 |
|---|---|
| 판정 단위 | **충격 1회 = 판정 1건, 교량 전체 단위.** 센서 위치별 판정은 없음 |
| 공통 시계 | Pi4 UTC (NTP 동기화 확인됨) |
| 시각 형식 | ISO 8601, UTC, 밀리초, `Z`. 예: `2026-12-15T05:12:30.123Z` |
| 그대로 넘기는 값 | `impact_event_id`, `impact_at`, `bridge_id`, `bridge`는 HW가 만든 값을 AI①·AI②가 **바꾸지 않고** 넘김 |
| 중복 키 | `impact_event_id` (재전송 때도 같은 값) |
| 정렬 | `impact_at` (도착 순서가 아님) |
| 원시 데이터 | AI①·AI②는 저장하지 않음. AI②는 원시 파형을 받지 않음 |

## 2. 공통 식별자와 시각

| 필드 | 자료형 | 만드는 곳 | 뜻 |
|---|---|---|---|
| `impact_event_id` | string (UUID) | HW Pi4 | 충격 1회의 고유 ID. 1초 기록의 `event_id`와 다름 |
| `impact_at` | string (시각) | HW Pi4 | 실제 충격 발생 시각 |
| `judged_at` | string (시각) | AI① | AI① B2 판정 완료 시각 |
| `graded_at` | string (시각) | AI② | AI② 위험등급 계산 시각 |
| `bridge_id` | string | HW (BE 교량 ID) | BE 교량 식별자. 예: `BRIDGE_DEV`. 충격 전후 1초 기록 연결에 씀 |
| `bridge` | string | HW | `BOX` 또는 `TRUSS` (AI 모델 구분용) |

- 알림 지연 = `graded_at` − `impact_at`. 대부분 30초 자유 진동 수집 시간이다.

## 3. AI① → AI② 메시지

- 주소: AI② 수신 주소 (주소와 토큰은 메신저로 전달, 공개 저장소에 적지 않음)
- 인증: `Authorization: Bearer <토큰>`
- 본문: JSON 1건. `message_type`으로 구분

### 3-1. `B2_RESULT` (충격마다, 판정 직후, 정상·이상·보류 모두)

| 필드 | 자료형 | 필수 | 뜻 |
|---|---|---|---|
| `message_type` | string | 예 | `B2_RESULT` |
| `message_id` | string | 예 | 추적용. 재전송 때 같은 값 |
| `impact_event_id`, `impact_at`, `bridge_id`, `bridge` | (2절) | 예 | HW 값 그대로 |
| `judged_at` | string | 예 | AI① 판정 시각 |
| `ai1_model`, `ai1_model_version` | string | 예 | 예: `B2_HW_FREEDECAY_FREQ`, `1.0` |
| `ai1_baseline_id` | string | 예 | AI① 기준 ID |
| `score_ratio` | number/null | 예 | r = 점수 ÷ 임계값. 보류면 `null` 가능 |
| `anomaly_score`, `ai1_threshold` | number/null | 예 | AI① 점수와 임계값 |
| `ai1_anomaly` | boolean | 예 | r > 1 |
| `hold` | boolean | 예 | 판정 보류 여부 |
| `hold_code` | string | 예 | 보류 코드. 여러 개면 `;`로 연결. 보류가 아니면 빈 문자열 |
| `hold_reason` | string | 아니오 | 보류 설명 문장 |
| `ind_f1_hz`, `ind_f2_hz`, `ind_d_f1_pct`, `ind_d_f2_pct`, `ind_decay_s`, `ind_peak_ratio1` | number/null | 아니오 | 상세 화면용 특징값 |
| `top_sensor` | string | 아니오 | 판정을 정한 지표 (참고) |
| `demo` | boolean | 예 | 합성 시연이면 `true` |

```json
{
  "message_type": "B2_RESULT",
  "message_id": "ai1-7f3c2a10",
  "impact_event_id": "3f2b8c4e-1d2a-4b7e-9c1f-6a5d4e3b2a10",
  "impact_at": "2026-12-15T05:12:30.123Z",
  "bridge_id": "BRIDGE_DEV",
  "bridge": "TRUSS",
  "judged_at": "2026-12-15T05:13:02.400Z",
  "ai1_model": "B2_HW_FREEDECAY_FREQ",
  "ai1_model_version": "1.0",
  "ai1_baseline_id": "TRUSS_B2_1.0",
  "score_ratio": 1.42,
  "anomaly_score": 1.42,
  "ai1_threshold": 1.0,
  "ai1_anomaly": true,
  "hold": false,
  "hold_code": "",
  "hold_reason": "",
  "ind_f1_hz": 47.3,
  "ind_f2_hz": 118.6,
  "ind_d_f1_pct": -1.42,
  "ind_d_f2_pct": -0.95,
  "ind_decay_s": 12.4,
  "ind_peak_ratio1": 25.1,
  "top_sensor": "f1 (S1)",
  "demo": false
}
```

### 3-2. `AI1_STATUS` (10초마다, 교량마다)

| 필드 | 자료형 | 필수 | 뜻 |
|---|---|---|---|
| `message_type` | string | 예 | `AI1_STATUS` |
| `message_id` | string | 예 | 추적용 |
| `bridge_id`, `bridge` | string | 예 | 교량 |
| `status_at` | string | 예 | 상태 확인 시각 |
| `ai1_state` | string | 예 | `OK` (정상 동작) / `BASELINE_COLLECTING` (기준 수집 중) / `ERROR` (판정 불가) |
| `ai1_model_version` | string | 예 | 사용 중인 버전 |
| `last_impact_event_id`, `last_impact_at` | string/null | 아니오 | 마지막 판정한 충격 |
| `demo` | boolean | 예 | 합성 시연이면 `true` |

### 3-3. AI② 수신 응답

| 경우 | 응답 | AI① 동작 |
|---|---|---|
| 새 `impact_event_id` 또는 `AI1_STATUS` | `201` (`AI1_STATUS`는 `200`) | 끝 |
| 이미 받은 `impact_event_id` | `200` (`duplicate: true`, 다시 처리하지 않음) | 끝 |
| 형식 오류 | `422` (필드별 사유) | 재전송하지 않고 기록 |
| 토큰 오류 | `401` | 설정 확인 |
| AI② 일시 장애 | `503` 또는 연결 실패 | 1, 2, 4, 8…초 간격 재전송 (최대 60초 간격) |

## 4. AI② → BE 메시지

- 주소: `POST /api/v1/ai2-hw-grades/ingest/` (개발 서버 주소는 메신저로)
- 인증: `Authorization: Bearer <AI② 전용 토큰>` (BE 발급, 메신저로)
- `schema_version`: `ai2-hw-grade-v2`

### 4-1. `GRADE_EVENT` (판정 1건 = POST 1회)

```json
{
  "schema_version": "ai2-hw-grade-v2",
  "message_type": "GRADE_EVENT",
  "demo": false,
  "provenance": {
    "ai2_code_commit": "…",
    "grade_design": "docs/AI2_HW_GRADE_DESIGN_v3.md",
    "grade_design_sha256": "bf18e2a4e72a477d22c73fc984ca4c1678ee44b39a1ec532f66bec7405ff8d53",
    "ai1_model_version": "1.0",
    "ai1_baseline_id": "TRUSS_B2_1.0"
  },
  "bridges": [{
    "bridge_id": "BRIDGE_DEV",
    "bridge": "TRUSS",
    "models": [{"model_family": "B2", "ai1_model": "B2_HW_FREEDECAY_FREQ", "ai1_model_version": "1.0",
                "hw_state": "검증 미실시", "hw_state_code": "NOT_VALIDATED"}],
    "display": {"mode": "HOLD", "text": "AI 판정 보류"}
  }],
  "events": [{
    "impact_event_id": "3f2b8c4e-1d2a-4b7e-9c1f-6a5d4e3b2a10",
    "impact_at": "2026-12-15T05:12:30.123Z",
    "judged_at": "2026-12-15T05:13:02.400Z",
    "graded_at": "2026-12-15T05:13:02.650Z",
    "bridge_id": "BRIDGE_DEV",
    "bridge": "TRUSS",
    "ai1_model": "B2_HW_FREEDECAY_FREQ",
    "ai1_model_version": "1.0",
    "score_ratio": 1.42,
    "risk_score": 36.9,
    "risk_level": "CAUTION",
    "risk_level_ko": "주의",
    "hold_code": "",
    "hold_text": "",
    "reason": "AI① r 1.42 → 주의 36.9점",
    "hold_reason": "",
    "ind_f1_hz": 47.3,
    "ind_f2_hz": 118.6,
    "ind_d_f1_pct": -1.42,
    "ind_d_f2_pct": -0.95,
    "ind_decay_s": 12.4,
    "ind_peak_ratio1": 25.1
  }]
}
```

**`events[]` 필드**

| 필드 | 자료형 | null | 필수 | 뜻 |
|---|---|---|---|---|
| `impact_event_id`, `impact_at`, `judged_at`, `graded_at`, `bridge_id`, `bridge` | string | 아니오 | 예 | 2절 |
| `ai1_model`, `ai1_model_version` | string | 아니오 | 예 | AI① 모델과 버전 |
| `score_ratio` | number | 예 | 예 | AI① r |
| `risk_score` | number | 예 | 예 | 0–100. **판정 보류면 `null`** |
| `risk_level` | string | 아니오 | 예 | `NORMAL` / `CAUTION` / `WARNING` / `DANGER` / `HELD` |
| `risk_level_ko` | string | 아니오 | 예 | 정상 / 주의 / 경고 / 위험 / 판정 보류 |
| `hold_code` | string | 아니오 | 예 | AI① 보류 코드 그대로. 보류가 아니면 빈 문자열 |
| `hold_text` | string | 아니오 | 예 | 보류 화면 문구 (6절). 보류가 아니면 빈 문자열 |
| `reason` | string | 아니오 | 예 | 등급 사유 문구 |
| `hold_reason`, `ind_*` 6개 | string/number | 예 | 아니오 | 상세 화면용 (AI① 값 그대로) |

**B2 등급 (v3 3절, 고정)**

| 등급 | 조건 | 점수 | 색 (FE) | 알림 (BE) |
|---|---|---|---|---|
| `NORMAL` 정상 | r ≤ 1 | 0–26 | 초록 | 없음 |
| `CAUTION` 주의 | 1 < r ≤ 2 | 26 초과–49 | 노랑 | 없음 (대시보드·이력만) |
| `WARNING` 경고 | 2 < r ≤ 3 | 49 초과–79 | 주황 | 있음 (조건은 7절) |
| `DANGER` 위험 | r > 3 | 79 초과–100 | 빨강 | 있음 (조건은 7절) |
| `HELD` 판정 보류 | AI① 보류 또는 r 없음 | `null` | 회색 | 없음 |

### 4-2. `AI_STATUS` (AI1_STATUS를 받을 때마다)

```json
{
  "schema_version": "ai2-hw-grade-v2",
  "message_type": "AI_STATUS",
  "demo": false,
  "bridges": [{"bridge_id": "BRIDGE_DEV", "bridge": "TRUSS",
               "ai_status_at": "2026-12-15T05:12:40.000Z", "ai1_state": "OK"}],
  "events": []
}
```

- BE는 저장하지 않고 교량별 `ai_status_at`, `ai1_state`만 갱신한다.

### 4-3. BE 응답과 AI② 동작 (BE 7555775253)

| 경우 | BE 응답 | AI② 동작 |
|---|---|---|
| 새 `impact_event_id` | `201` | 전송 대기 목록에서 지움 |
| 같은 ID + 같은 내용 | `200` (`duplicate: true`) | 지움 |
| 같은 ID + 다른 내용 | `409` | 재전송하지 않고 기록. 같은 충격을 다른 내용으로 다시 보내지 않는다 |
| 형식 오류 | `400` (필드별 사유) | 재전송하지 않고 기록 |
| 토큰 오류 | `401` | 재전송하지 않고 기록, 토큰 확인 |
| `AI_STATUS` | `200` | 끝 |
| 연결 실패, `5xx` | | 1, 2, 4, 8…초 간격 재전송 (최대 60초 간격). 보내지 못한 **결과**만 보관 (원시 데이터 아님) |

## 5. 교량 상태와 화면 모드

`bridges[].models[].hw_state_code`는 v3 실측 검증 결과다. 실측 검증 전에는 `NOT_VALIDATED`다.

| `hw_state_code` | 뜻 |
|---|---|
| `HW_SUITABLE` | HW 적합 (최소 데이터 수 충족, 오경보·큰 손상 탐지·점수 순서 기준 모두 만족) |
| `HW_UNSUITABLE` | HW 부적합 |
| `DATA_SHORTAGE` | 데이터 부족 |
| `NOT_VALIDATED` | 검증 미실시 (실측 검증 전 포함) |

| `display.mode` | 조건 | 화면 |
|---|---|---|
| `GRADE` | 실측, 그 교량 B2가 `HW_SUITABLE` | 등급·점수 표시 |
| `HOLD` | 실측, `HW_SUITABLE` 아님 (검증 전 포함) | 교량 상태 "AI 판정 보류"(회색). 이벤트 이력에는 "검증 전 참고"로 등급 표시 |
| `DEMO` | `demo: true` | 합성 시연 탭, "합성 시연 (검증 아님)" 배지. **현재 합성 데이터를 쓰지 않으므로 시연 탭은 만들지 않아도 됨** (2026-12-10) |

## 6. 판정 보류 문구 (`hold_code` → `hold_text`)

AI① `hold_code` 목록(#27 AI① 4절 답변, AI-1 `src/ai1_hw_b2.py`의 `HOLD_CODES`) 기준. 코드가 여러 개면 문구를 ", "로 잇는다.

| `hold_code` | `hold_text` |
|---|---|
| `SHORT_DECAY` | 자유 진동이 짧아 판정 보류 |
| `RETAP` | 재충격으로 판정 보류 |
| `BAND_EDGE` | 진동수 범위 끝이라 판정 보류 |
| `WEAK_PEAK` | 진동 신호가 약해 판정 보류 |
| `MISSING` | 데이터 누락으로 판정 보류 |
| `SATURATION` | 센서 포화로 판정 보류 |
| `INSUFFICIENT_DAYS` | 정상 기준 데이터 부족으로 판정 보류 |
| (목록에 없는 코드) | 판정 보류 (코드: 원래 값) |

AI①이 코드를 추가하면 버전을 올리고 #27에 알린다. AI②는 이 표를 갱신한다.

## 7. 표시와 알림 규칙 (FE·BE 합의)

1. **알림:** `demo: false`, `display.mode: GRADE`, 등급 `WARNING`·`DANGER`일 때만 만든다. 같은 충격에는 1건. 실측 검증 전(`HOLD`)에는 알림을 만들지 않는다 (안 A, AI①·AI②·BE 찬성, FE 최종 확인).
2. **세 가지 "새 판정 없음" 상태를 구분한다.**

| 상태 | 데이터 | 화면 |
|---|---|---|
| 첫 판정 전 | 그 교량 이벤트가 하나도 없음 | "판정 이력 없음" (FE 7556255275) |
| 충격 없음 | 새 이벤트 없음, `ai_status_at`은 10초마다 갱신 | 마지막 등급·점수·`impact_at` 유지. 마지막 `impact_at`에서 **24시간** 지나면 "판정 오래됨" |
| 분석했지만 보류 | 이벤트 있음, `risk_level: HELD`, `hold_code`·`hold_text` | 회색 "AI 판정 보류" + `hold_text` |
| AI 멈춤 | `ai_status_at` 갱신이 멈춤 | **60초** 지나면 "AI 연결 끊김" (BE `is_ai_stale`) |

3. `risk_score: null`을 0으로, `HELD`를 `NORMAL`로 바꾸지 않는다.
4. 마지막 판정은 `impact_at`이 더 늦을 때만 바꾼다 (늦게 도착한 판정은 이력에만).
5. 상시 계측(1초 기록)과 AI 판정은 따로 표시한다.
6. 합성 시연은 실측과 섞지 않는다 (별도 탭, 기본 조회에서 제외). 2026-12-10부터 합성 데이터를 쓰지 않는다.

## 8. 검증용 파일 경로 (실측 검증 1회)

- 실시간 경로와 별개로, v3 실측 검증은 AI① 공통 형식 CSV(`ai1_results.csv`, `experiment_labels.csv`)로 1회 실행한다. 형식은 바꾸지 않는다.
- AI①은 검증용 CSV에도 `impact_event_id` 열을 넣는다. v3는 기존 키(`experiment_id` + `window_start_us`)로도 동작한다.
- v3 실행 결과의 `hw_state_code`가 실시간 메시지 `bridges[].models[]`에 반영된다. v3는 15주차까지 실측 판정을 기다리고, 없으면 "검증 미실시"로 둔다.

## 9. 아직 남은 것

> 2026-12-10 AI② 결정: 합성 데이터는 발표와 연동 테스트에 쓰지 않는다. 연동은 HW 실측 데이터로 2026-12-10 안에 확인한다. `demo`, `DEMO` 정의는 BE·FE 구현과의 호환을 위해 남겨 두지만 현재 쓰지 않는다.

| 항목 | 담당 |
|---|---|
| AI② 실시간 수신·전송 코드, 수신 주소와 토큰을 AI①에 전달 | AI② |
| BE 수신 API 구현, 개발 서버 주소와 토큰 전달 | BE |
| AI② 전송기 (`B2_RESULT`, `AI1_STATUS`) | AI① |
| 충격 메타데이터에 `bridge_id`, `impact_event_id`, `impact_at` 생성 | HW |
| 알림 안 A 최종 확인 | FE |
