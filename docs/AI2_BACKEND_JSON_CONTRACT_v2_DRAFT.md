# AI② → 백엔드·프론트 HW 위험등급 JSON 계약 v2 초안

작성일: 2026-12-07 · 작성: AI② · 관련: #25, [HW 등급 설계 v3](AI2_HW_GRADE_DESIGN_v3.md), [합성 시연 결과](AI2_HW_DEMO_RESULT_v1.md) · 코드: `src/model_sets/hw_platform_json.py`

> **2026-12-10: [확정본](AI2_BACKEND_JSON_CONTRACT_v2.md)으로 대체됨. 이 초안은 기록용이다.**
>
> **초안이다.** 전달 방식, 표시 문구, 색, "판정 오래됨" 기준은 백엔드·프론트와 정한 뒤 확정한다. 아래 예시는 합성 시연 결과에서 만든 것이며 **검증 결과가 아니다.**

## 0. v1과의 관계

- [v1](AI2_BACKEND_JSON_CONTRACT_v1.md)(2026-10-29)은 예전 방식(XGBoost 구조 상태 분류 NORMAL/D1/D2/D3, 특징값 22개, `risk_score` 항상 `null`) 기준이다. 지금 개발 방향(교량별 전문 모델 세트, AI① 이상탐지 결과에 AI② 위험등급)과 맞지 않는다.
- v2는 **HW 축소 교량의 B2(충격 후 자유 진동) 위험등급**을 플랫폼에 전달하는 형식이다. v1 문서는 기록으로 남겨 둔다.
- 역할: AI①이 이상탐지(r = 점수 ÷ 임계값)를 하고, AI②는 그 결과에 위험점수·위험등급과 판정 상태를 붙인다.

## 1. 파일 하나의 구조

```json
{
  "schema_version": "ai2-hw-grade-v2-draft",
  "demo": true,
  "status": "합성 시연 (검증 아님): v3 규칙을 AI① 합성 데이터에 적용",
  "provenance": { "design": "...", "design_sha256": "...", "code_commit": "...", "ai1_commit": "...", "input_md5": {}, "run_at": "..." },
  "bridges": [ { "bridge": "BOX", "models": [], "display": {}, "latest_event": {} } ],
  "events": [ { } ]
}
```

| 필드 | 자료형 | 의미 |
|---|---|---|
| `schema_version` | string | `ai2-hw-grade-v2-draft` (확정 시 `ai2-hw-grade-v2`) |
| `demo` | boolean | `true`면 합성 시연. 실측과 구분해 표시해야 한다 |
| `status` | string | 결과 성격 문구 |
| `provenance` | object | 추적용: v3 설계 SHA-256, AI② 코드 커밋, AI-1 커밋, 입력 MD5, 실행 시각 |
| `bridges` | array | 교량별 현재 상태 (2절) |
| `events` | array | 충격 1회마다 판정 (3절) |

## 2. `bridges[]` (교량별 상태)

| 필드 | 자료형 | 의미 |
|---|---|---|
| `bridge` | string | `BOX` 또는 `TRUSS` |
| `models[]` | array | 모델별 HW 판정 상태: `model_family`(`B2`/`A1`), `ai1_model`, `ai1_model_version`, `hw_state`(한글), `hw_state_code` |
| `display.mode` | string | `GRADE` / `HOLD` / `DEMO` (아래 표) |
| `display.text` | string | 화면 문구 |
| `latest_event` | object/null | 기준(`train`)을 뺀 마지막 판정 (3절 형식) |

**`hw_state_code` (v3 5절)**

| 코드 | 한글 | 뜻 |
|---|---|---|
| `HW_SUITABLE` | HW 적합 | 최소 데이터 수를 채우고 오경보·큰 손상 탐지·점수 순서 기준을 모두 만족 |
| `HW_UNSUITABLE` | HW 부적합 | 최소 데이터 수를 채웠으나 기준 하나 이상 불만족 |
| `DATA_SHORTAGE` | 데이터 부족 | 결과는 있으나 측정 수가 최소 미만 |
| `NOT_VALIDATED` | 검증 미실시 | 그 교량에 그 모델의 AI① 결과가 없음 |

**`display.mode` (v3 7절)**

| 모드 | 조건 | 플랫폼 표시 |
|---|---|---|
| `GRADE` | 실측 결과이고, 그 교량에 `HW_SUITABLE` 모델이 있음 | 위험등급·점수 표시 |
| `HOLD` | 실측 결과이고, `HW_SUITABLE` 모델이 없음 | **"AI 판정 보류"** + 기본 계측 모니터링만 |
| `DEMO` | 합성 시연 | 등급을 보여 주되 **"합성 시연 (검증 아님)"**을 함께 표시 |

## 3. `events[]` (충격 1회 판정)

| 필드 | 자료형 | null | 의미 |
|---|---|---|---|
| `bridge` | string | 아니오 | `BOX`/`TRUSS` |
| `ai1_model`, `ai1_model_version` | string | 아니오 | AI① 모델과 버전 |
| `experiment_id` | string | 아니오 | AI① 측정 ID |
| `window_start_us` | integer | 아니오 | 측정 안 충격 시작 시각(μs). `experiment_id`와 함께 키 |
| `date` | string | 아니오 | 측정 날짜 |
| `ai1_role` | string | 아니오 | `train` / `test_normal` / `damage` (검증용 구분, 운영 화면에서는 숨겨도 됨) |
| `score_ratio` | number | 예 | AI① r. 1 초과면 AI① 이상 |
| `risk_score` | number | 예 | 0–100. **판정 보류면 `null`** |
| `risk_level` | string | 아니오 | `NORMAL` / `CAUTION` / `WARNING` / `DANGER` / `HELD` |
| `risk_level_ko` | string | 아니오 | 정상 / 주의 / 경고 / 위험 / 판정 보류 |
| `reason` | string | 아니오 | 사유 문구 (예: "AI① r 3.9 → 위험 98.0점") |

**B2 등급과 점수 (v3 3절)**

| 등급 | 조건 | 점수 |
|---|---|---|
| 정상 | r ≤ 1 | 0–26 |
| 주의 | 1 < r ≤ 2 | 26 초과–49 |
| 경고 | 2 < r ≤ 3 | 49 초과–79 |
| 위험 | r > 3 | 79 초과–100 |

점수 눈금 26·49·79는 「시설물의 안전 및 유지관리 실시 세부지침(안전점검·진단 편)」(2021.12) 표 1.31 등급 경계의 위치만 빌렸다.

## 4. 반드시 지킬 것

1. `risk_score: null`을 0으로, `HELD`를 `NORMAL`로 바꾸지 않는다. 점수가 낮다는 뜻이 아니라 판정하지 않았다는 뜻이다.
2. `display.mode`가 `HOLD`면 등급을 보여 주지 않고 "AI 판정 보류"를 표시한다.
3. `demo: true` 결과는 실측 결과와 섞어 저장·표시하지 않는다.
4. B2는 충격이 있을 때만 새 판정이 생긴다. 충격 사이에는 `latest_event`의 등급·점수와 판정 시각을 표시한다.
5. 상시 계측(가속도, 온도, 통신 상태)은 AI 판정과 따로 표시한다.

## 5. 예시

- [합성 시연 JSON](../results/model_sets/hw_demo/ai2_hw_platform.json): 교량 2개, 판정 120건. `demo: true`, `display.mode: DEMO`.
- 만드는 명령:

```bash
.venv/bin/python -m src.model_sets.hw_platform_json --out-dir results/model_sets/hw_demo
```

## 6. 백엔드·프론트에 확인할 것

| # | 질문 |
|---|---|
| 1 | 전달 방식: 결과 파일(이 JSON)을 백엔드가 읽는지, HTTP로 보내는지, 큐인지 |
| 2 | 판정 시각: 실측에서 `date` + `window_start_us` 대신 절대 시각(ISO 8601)이 필요한지. 필요하면 HW·AI①과 시각 기준을 맞춘다 |
| 3 | "판정 오래됨" 표시 기준 시간 |
| 4 | 등급별 색과 화면 문구, 디지털 트윈에 표시할 위치 (교량 전체 또는 센서 위치) |
| 5 | `DEMO` 결과 표시 방식 (배지, 별도 화면 등) |
| 6 | 저장할 필드와 보존 기간 |
