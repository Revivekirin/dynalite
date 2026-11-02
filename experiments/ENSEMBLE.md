# ALOHA 공식 ensemble 기준선

실행 코드: `ensemble_aloha.py` · durable queue: `campaign_ensemble_aloha.py` · 자동 집계/검증: `report_ensemble_aloha.py`.
모델·데이터는 기존 HF cache를 재사용하며 신규 다운로드나 학습 없음.

공식 `aloha/deploy.py`의 main planning config를 사용. action 10회, 후보 8개(seed 195–202), 미래 3개, 미래별 value 5개. 실제 미래 step은 **1·3·5회**, value step은 **1·2·3·4·5회**. 후보당 value 15개를 공식 `majority_mean`에 직접 전달하며, 0.05 초과 예측이 과반일 때 해당 예측 평균, 실패 다수일 때 0 반환. 공식 deterministic VAE 옵션 포함.

공식 구성과 동등한 latent-only 경로를 먼저 검증한 뒤 다음 비교 수행.

| 비교 | 범위 | 고정/변경 |
| --- | --- | --- |
| 공식 full ensemble | 관측 540개 | 공식 seed·step·집계 |
| value 잡음 민감도 | 동일 540개 | 미래 고정, value seed에 1,000 추가 |
| 미래 계산 cap 1·3 | 동일 540개 | 각 원래 미래 경로의 min(cap, 원래 step)에서 clean estimate 사용, value ensemble 유지 |
| 공통 value seed | 관측 60개 | 후보별 미래 고정, 후보 간 같은 value seed 사용 |
| value seed 교환 | 동일 60개 | 후보별 미래 고정, 후보 간 value seed 순환 교환 |
| future 잡음 민감도 | 동일 60개 | future seed에 10,000 추가, value seed 유지 |
| 추론 시간 | 관측 20개 | official/full/cap1/cap3을 동일 GPU에서 직접 재실행, 실행 순서 무작위화 |

기존 180 episodes × 시점 3개를 그대로 사용. 5개 instruction별 서로 다른 episode 12개에서 중간 시점 선택 → 제어 실험 60개. 그중 instruction별 4개 → 시간 측정 20개. 전체 index 목록을 실행 전 `configs/aloha_ensemble_v2/CONTRACT.json`에 고정. 같은 episode의 시점을 독립 표본으로 세지 않고 episode 단위 bootstrap으로 구간 산출.

smoke는 별도 episode 5개로 수행. 실제 native future와 latent 경로, native value 재평가, 실제 prefix 조기 종료, 후보 8개 전체 추론 재실행 결과가 정확히 일치해야 full 실행 허용. compact audit 보존 후 일회성 smoke 출력·로그 삭제.

```bash
PYTHON=/home/hoon/vla/vendor/cosmos-policy/.venv/bin/python
RUN=/home/hoon/vla/runs/dynalite_aloha_ensemble_v2_20261103

$PYTHON experiments/campaign_ensemble_aloha.py --root "$RUN" --configs configs/aloha_ensemble_v2 --python "$PYTHON" --phase smoke
$PYTHON experiments/campaign_ensemble_aloha.py --root "$RUN" --configs configs/aloha_ensemble_v2 --python "$PYTHON" --phase full
```

실제 실행은 tmux에서 지속. `FULL_STATUS.json`에 worker별 진행률·ETA, `REPORT.json`·`REPORT.md`에 2분 간격 중간 집계. 각 관측 결과를 fsync한 뒤 완료 처리. full 시작 시 smoke worker hash, 고정 코드 hash, 공식 vendor commit/수정 여부, 데이터 bank hash 검사. 완료 시 모든 worker 성공·540개 index의 누락/중복·후보 수·15-value 수·재실행 일치를 검증하고 `FULL_COMPLETE.json` 생성. `passed: true` 및 최종 보고서의 `complete: true` 확인 후 결과 사용.

실제 외부 GPU 작업을 피하고 `GPU숫자` 더미만 있는 GPU는 사용. 더미 tmux는 유지. 실패 worker를 자동으로 무한 재시도하지 않음. 재개 전 기존 프로세스와 실패 원인을 확인한 뒤 해당 실패의 `EXIT.json`을 명시적으로 정리하면 완료 관측부터 이어서 실행.

`official` 시간에는 미래 VAE 이미지 복원 포함, `full/cap`에는 행동 선택에 필요한 latent 계산만 포함. 네 GPU에서 독립 관측을 나누어 계산하며 각 GPU의 후보 8개는 직렬 실행. **논문의 8-GPU 병렬 serving latency 재현이나 실제 로봇 성공률 검증으로 해석하지 않음.** cap은 원래 sampler를 일찍 멈추는 비교이며 새 1-step 모델이나 adaptive 규칙이 아님. 이전 v1과 입력 처리 및 ensemble이 다르므로 이번 실행 내부의 비교를 기준으로 해석.
