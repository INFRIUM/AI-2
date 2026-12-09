## [AI②] SHOCK 등급 산출 및 BE 전달 구현

2026-12-10 · AI② · [BE 요청](https://github.com/INFRIUM/AI-2/issues/27#issuecomment-7560533692)

### SHOCK 등급 기준

SHOCK의 `score_ratio`는 충격 피크를 해당 센서의 임계값으로 나눈 값입니다. 이 비율에 기존 B2 등급 경계와 점수 환산식을 적용했습니다.

| SHOCK `score_ratio` | 등급 | 점수 |
| --- | --- | --- |
| `r ≤ 1` | 정상 `NORMAL` | 0~26 |
| `1 < r ≤ 2` | 주의 `CAUTION` | 26 초과~49 |
| `2 < r ≤ 3` | 경고 `WARNING` | 49 초과~79 |
| `r > 3` | 위험 `DANGER` | 79 초과~100, `r ≥ 4`에서 100 |

SHOCK 등급의 근거는 순간 충격의 임계값 초과 정도입니다. B2는 충격 후 교량의 고유진동수 변화를 근거로 판정합니다.

### BE 전달과 확인 상태

- AI②는 `SHOCK_EVENT`를 받으면 `shock_event_id`를 `impact_event_id`로, `start_at`을 `impact_at`으로 매핑해 기존 `GRADE_EVENT` 경로로 전송합니다.
- 실측 이벤트는 `ai1_model: SHOCK`, `display.mode: GRADE`로 보냅니다. 등급 사유에 센서, 피크, 임계값을 담습니다. BE의 기존 규칙에서 경고·위험은 알림 대상입니다.
- 전체 로컬 테스트 141개가 통과했습니다. 등급 경계, 모의 BE 전송, 수신기 재생성 후 같은 이벤트의 중복 처리를 확인했습니다.
- 현재 로컬 검증까지 완료했습니다. 운영 반영 후 실측 SHOCK 1건에 대해 AI② 수신, BE 저장, FE 알림을 순서대로 확인하면 됩니다. AI②에서 수신 가능 시점을 이 이슈에 공유하겠습니다.
