## [AI②] SHOCK_EVENT 수신 구현 및 로컬 검증

2026-12-10 · AI② · [AI① 필드 기준 및 전송 방식 확인](https://github.com/INFRIUM/AI-2/issues/27#issuecomment-7559803486)

### 1. 수신 및 저장

- 기존 `POST /api/v1/ai1/b2-messages`와 AI①→AI② Bearer 인증을 사용합니다. `message_type: SHOCK_EVENT`로 충격 이벤트를 받습니다.
- 이벤트 구간에서 `peak_g / threshold_g`가 가장 컸던 센서를 `top_sensor`로 받습니다. AI①이 그 시점에 기록한 `max_peak_g`, `threshold_g`, `score_ratio`를 그대로 저장합니다.
- 이번 구현 범위는 AI② 수신과 로컬 SQLite 저장입니다. 기존 B2 구조 상태 판정과 상태 메시지 처리는 계속 같은 경로에서 동작합니다.

| 요청 | AI② 응답 |
| --- | --- |
| 새 이벤트 | HTTP 201 |
| 같은 `shock_event_id`와 같은 내용으로 재전송 | HTTP 200, `duplicate: true` |
| 같은 `shock_event_id`로 다른 내용 전송 | HTTP 409 |
| 인증 또는 형식 오류 | 각각 HTTP 401, 422 |
| 저장소 오류 | HTTP 503 |

### 2. 확인 결과와 전송 시점

- 로컬 전체 테스트 136개 및 하위 테스트 65개가 통과했습니다. 같은 저장 디렉터리로 수신기를 다시 생성한 뒤에도 재전송이 중복 처리되는 것을 확인했습니다.
- 현재 로컬 검증까지 완료했습니다. 운영 수신기에 반영하고 수신을 확인한 뒤 이 이슈에 전송 시작 시점을 공유하겠습니다. 그때까지 충격 이벤트는 AI①에 기록해 주세요.
