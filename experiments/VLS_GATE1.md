# VLS Gate 1

실행 전 고정한 조건: `configs/vls_gate1/CONTRACT.json`. 기존 ensemble 실험은 변경하지 않고 `vls-gate1` branch / 별도 worktree에서 실행. 새 체크포인트·데이터 다운로드 및 학습 없음. 가설·연구 결과는 별도 Notion 페이지에서 관리.

## 입력과 개입

기존 v3 관측 60개를 재사용. 언어 지시 5종별 서로 다른 episode 12개. 각 관측에서 후보 0·4 및 미래 3개를 선택해 총 360개 미래 조건 구성. 기존 저장 미래를 고정한 채 native 5-step value 경로 8개를 재현. 기존 모든 8개 마지막 value가 정확히 일치해야 처리.

기준 경로는 잡음 block 0·1, donor 경로는 block 2–7. σ는 원래 경로의 80·42.2911·20.9724·9.61825·4 유지.

| 개입 | 고정 | 변경 |
| --- | --- | --- |
| Value 좌표 permutation | 미래 조건, Value 평균·좌표값 집합·norm, 보조 입력 | Value frame 안의 좌표 순서 |
| Auxiliary swap | 미래 조건, Value frame 전체 | 현재 상태·행동 frame 1–5의 noisy 입력을 같은 σ의 donor 경로 값으로 교체 |
| Joint | 미래 조건, Value 평균·좌표값 집합·norm | 위 두 개입 함께 적용 |

각 개입은 donor 6개 기준으로 실행. 초기 σ=80에서는 원래 Gaussian 입력의 조건·평균을 보존하는 개입. 중간 상태 교체는 원래 결합 분포 밖일 수 있으므로 별도 stress 진단으로 취급.

## 즉시 응답과 최종 응답

- 즉시: 기준 경로 2개 × σ 5개에서 clean Value 평균 확인. clipping 전·후와 좌표 표준편차 기록
- 최종: 동일한 초기 Value 평균을 유지한 개입 입력을 원래 5-step sampler로 끝까지 재실행
- 음성 대조: 같은 입력 재실행 및 조건으로 고정된 frame 0·6–9만 변경. 전체 출력이 bit-exact해야 통과
- 양성 대조: Value frame 전체에 ±σ/112를 더해 평균만 변경. 12,544개의 독립 Gaussian 좌표 평균의 noise scale에 해당하는 단위
- 초기 입력 override도 원래 native 출력과 bit-exact해야 통과

원래 DiT forward 호출을 직접 계수. 조건당 native anchor 40회 + 즉시 개입·대조 220회 + 최종 재실행 200회 = 460회. 이 계수는 가속 구현의 overhead 측정이 아님. 데이터 batch를 얻는 base-policy 호출은 별도.

## 판정과 범위

같은 평균의 응답 범위가 R이면 모든 테스트 입력을 하나의 deterministic scalar 값으로 근사할 때 최악 오차는 최소 R/2. 이 하한을 ε=0.0001 및 0.0005·0.001과 비교. 0.0001은 이전 후보 점수 차이를 고려한 탐색 정밀도이지 실제 성공률의 허용치가 아님.

보고서는 관측별 후보 2개·미래 3개·기준 잡음 2개에서 가장 큰 하한을 사용. 중앙값·95백분위·초과 관측 비율을 기록. 20% 초과 관측은 사전 지정한 widespread 반례 표시용 기준이며 통계적 보증이 아님. 중간 응답과 최종 응답, clipping 전·후를 분리. 반례 부재가 모든 입력에서의 충분성이나 하나의 posterior law 존재를 증명하지 않음.

## 실행

```bash
PYTHON=/home/hoon/vla/vendor/cosmos-policy/.venv/bin/python
RUN=/home/hoon/vla/runs/vls_gate1_20261103

$PYTHON experiments/campaign_vls_gate1_aloha.py --root "$RUN" --configs configs/vls_gate1 --python "$PYTHON" --phase smoke
$PYTHON experiments/campaign_vls_gate1_aloha.py --root "$RUN" --configs configs/vls_gate1 --python "$PYTHON" --phase full
```

smoke는 지시별 1개 미래 조건, 총 5개. source/입력 불변량/대조군/원본 재현 검증 후 같은 worker hash에서만 full 시작. GPU숫자 더미는 사용 가능한 GPU로 취급하고 더미 tmux는 유지. 외부 실제 작업이 있는 GPU는 피함.

`gate1.jsonl`은 조건마다 fsync. `STATE.json`·`HEARTBEAT.json`에 진행률·ETA, `REPORT.json`·`REPORT.md`는 2분 간격 갱신. 두 기준 경로의 실제 noisy 입력과 clean Value frame을 `states/`에 저장해 후속 분석에 재사용. 완료 시 360조건의 누락·중복, 원본 value 재현, 모든 대조군, NFE·평균·저장 상태 hash/내용을 검증한 후 완료 표시.

## 완료 결과의 CPU 분석·그래프

`FULL_COMPLETE.json`의 통과 여부와 원시 JSONL hash를 확인한 뒤 실행. 모델 로딩·새 GPU 실행 없음. 한글 TTF 파일 경로를 `--font`로 지정.

```bash
CUDA_VISIBLE_DEVICES='' "$PYTHON" experiments/plot_vls_gate1_aloha.py \
  --run "$RUN" --font /path/to/NotoSansKR-Regular.ttf
```

`figures/`에 최종 응답 오차 하한과 허용오차별 반례 비율의 PNG·SVG, 원시 hash·집계값을 포함한 `FIGURE_DATA.json` 생성. 관측별 최대값과 360개 미래 조건·720개 기준 경로의 반례 수를 구분. 최종 Value clipping 전·후 일치 여부도 확인.

`PARTIAL_AGGREGATION_DIAGNOSTIC.json`은 저장 값만 사용하는 사후 참고 분석. 후보 0·4의 미래별 다섯 번째 draw만 교체하고 나머지는 유지한 채 공식 `majority_mean`으로 재집계. 관측·기준 잡음·donor의 반복 조합은 독립 episode가 아니며, 이 분석을 학습된 가속기의 오류율·전체 planner 재실행·실제 성공률로 해석하지 않음. 연구 결과와 진행 판단은 Notion에서 관리.

## NFE 정정

공식 `CosmosPolicySampler`는 설정 step 1·2·3·4·5에서 실제 forward 1·1·3·4·5회. 따라서 미래당 value는 14 NFE, 후보당 value 42 NFE, action+future 포함 61 NFE. 이전 45·64는 설정 step 합계이며 실제 NFE와 다름. 기존 선택 일치율·실측 시간에는 영향 없음. 이전 원시 결과·고정 소스는 provenance를 위해 유지.
