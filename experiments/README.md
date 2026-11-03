# ALOHA 첫 계산량 실험

후속 공식 ensemble 실행은 [공식 ensemble 기준선](ENSEMBLE.md) 참조. 아래 내용과 `aloha_v1` 코드는 완료된 첫 실험의 설정을 보존.

후속 value 예산 분석·seed 반복 실행은 [고정 미래의 value seed 반복](VALUE_SEEDS.md) 참조.

공식 ALOHA base policy로 후보 행동 8개를 생성하고, rollout-refined ALOHA planning checkpoint로 미래와 V(s′) 평가. 행동 생성 10회, 미래 예측 5회, value 5회가 기준. 미래 예측의 동일한 5회 경로에서 1–5회째 clean estimate 비교.

공식 best-of-8 모델의 구성 요소를 사용하되, 첫 분석에서는 future/value ensemble을 고정한 단순 설정 사용. 논문의 3-future/5-value ensemble 전체 재현 결과가 아님. 서로 다른 future seed 2개와 value seed 2개는 안정성 진단용 반복이며, 독립적인 환경 표본으로 세지 않음.

## 고정 표본과 검증

- 공개 데모 185개 중 시각적 지시 5종별 마지막 episode 1개씩은 smoke 전용
- 본 실험 180 episodes × 시점 3개 = 관측 540개, future 잡음 2개 = 1,080개 관측/잡음 조합
- 개발 32 episodes / 평가 148 episodes. 이번 단계는 고정 계산량 비교이며 adaptive 규칙은 아직 실행하지 않음
- 각 조합: 동일 후보 8개, 동일 sampler 경로, prefix 5개, value 잡음 2개
- smoke: 계측 전후 공식 최종 출력, 실제 prefix 종료 결과, value 반복 결과, end-to-end replay의 행동·점수 일치 확인
- profile: 사전에 정한 매 13번째 관측에서 1/3/5회 planner를 같은 GPU로 직접 재실행. 후보 생성·미래 예측·value·선택 시간 포함. 단일 value seed 기준이며 실행 순서 무작위화
- 비교: Top-1 일치율, 순위 상관, 전체 계산 점수 기준 손실, 최상위 동점 수, episode 단위 bootstrap 구간
- 별도 진단: 최종 순위의 future/value 잡음 민감도, 후보 간 미래 표현 교환. 교환 입력은 분포 밖일 수 있음

공개 데모는 checkpoint 학습에 사용된 자료. 기존 planner와 선택이 일치해도 실제 로봇 성공률의 증거가 아님. 이 실험에서 실물 로봇이나 시뮬레이터를 제어하지 않음.

## 환경과 실행

검증 환경: `/home/hoon/vla/vendor/cosmos-policy/.venv/bin/python`. 공식 소스는 `18a2accadf4e7a3531e56754102af5a24d2316da`. 모델·데이터 revision과 서버 경로는 `configs/aloha_v1/CONTRACT.json`에 기록. `prepare_aloha.py`는 필요한 공식 체크포인트와 데이터만 HF cache에 저장하며 학습은 수행하지 않음.

```bash
PYTHON=/home/hoon/vla/vendor/cosmos-policy/.venv/bin/python
RUN=/home/hoon/vla/runs/dynalite_aloha_v1_20261030

$PYTHON experiments/prepare_aloha.py --output /home/hoon/vla/data/dynalite_aloha_v1
$PYTHON experiments/campaign_aloha.py --root "$RUN" --configs configs/aloha_v1 --python "$PYTHON" --phase smoke
$PYTHON experiments/audit_aloha_smoke.py --root "$RUN"
$PYTHON experiments/campaign_aloha.py --root "$RUN" --configs configs/aloha_v1 --python "$PYTHON" --phase full
```

full은 smoke audit 통과 및 worker source hash 일치 시에만 시작. 실제 작업 중인 외부 GPU를 피하고 `GPU숫자` 더미 프로세스는 빈 GPU로 취급. 더미 tmux는 조작하지 않음. 한 GPU에 worker 한 개를 배치.

`FULL_STATUS.json`에 작업별 진행률·ETA, 각 `full_part*/STATE.json`에 완료 조합 수와 예상 남은 시간 기록. worker는 완료 행을 fsync한 뒤 상태를 갱신하고, 같은 config로 재실행하면 완료 행을 건너뜀. 재실행 전 기존 supervisor/worker 종료 확인 필요. 실패 기록은 확인 후 명시적으로 정리해야 하며 무한 재시도하지 않음.

`REPORT.json`·`REPORT.md`는 2분마다 갱신. 모두 끝나면 1,080개 조합의 누락·중복·후보·prefix 수를 검증한 뒤 최종 보고서와 `FULL_COMPLETE.json` 저장. 검증 중 실패하면 완료로 표시하지 않음. 결과·모델·데이터·대규모 로그는 Git 밖에 보관.

smoke 완료 후에는 compact한 `SMOKE_AUDIT.json`만 보존하고 일회성 smoke 출력·로그 삭제. 제출용 TeX/PDF는 실험 코드와 별개로 유지.

## 완료 결과 정리

[첫 실험 결과](../docs/results/aloha_v1/README.md)에 전체 표·그림·추가 진단 보관. 원래 자동 집계는 실행 폴더의 `REPORT.json`에 보존.

아래 명령은 GPU 추론 없이 완료 표본·설정·원시 결과의 hash를 대조하고 공유용 Markdown·JSON·그림을 생성.

```bash
$PYTHON experiments/summarize_aloha_completed.py --run "$RUN" --output docs/results/aloha_v1
```
