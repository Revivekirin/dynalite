# 고정 미래의 value seed 반복과 계산 예산

기존 공식 ensemble 결과를 재사용하는 CPU 분석과, 관측 60개의 value 잡음 반복을 분리 실행.
공식 v2 코드·설정·원시 결과는 변경하지 않음. 새 모델·데이터 다운로드나 학습 없음.

## 고정 설계

- 관측: v2에서 사전 지정한 60개 index. instruction 5종별 서로 다른 episode 12개, episode당 중간 시점 하나. worker당 15개
- 후보: seed 195–202의 행동 8개. 미래 3개는 공식 step 1·3·5 및 기존 seed 유지
- value: 후보별 seed에 offset 0·1000·2000·…·7000을 더한 8묶음. 묶음마다 공식 15-value `majority_mean`
- 같은 행동 hash·미래 경로·처음 두 value 묶음의 15개 원시 값이 v2와 정확히 일치해야 정상 처리
- 묶음 실행 순서는 관측·후보별 사전 고정 난수로 무작위화
- 저장: 행동 배열 (8×50×14), 미래 경로의 1·3·최종 clean estimate, value 원시 예측과 점수, 입력 ID·hash

관측당 고정 미래를 유지한 상태에서 value 잡음만 변경. 미래 잡음의 안정성, 실제 로봇 성공률, 새 설정의 latency는 별도 질문.

## CPU value 예산 분석

각 미래의 기존 value 예측은 step 1·2·3·4·5. 다음 부분집합을 실행 전에 고정.

| 후보당 value 수 | 각 미래에서 선택할 원래 step | value denoiser 호출 수 |
| --- | --- | ---: |
| 3 | 3 | 9 |
| 6 | 3·1 | 12 |
| 15 | 1·2·3·4·5 | 45 |

예측 개수를 바꿔도 개별 예측의 seed·step은 변경하지 않음. 동일한 공식 집계 함수를 선택한 예측 전체에 적용. 비교축은 미래 full/cap1/cap3 × value 3/6/15. 선택한 부분집합에 대한 진단이며 모든 가능한 저예산 조합의 우열을 주장하지 않음.

기존 관측 540개의 저장 값으로 같은 잡음 기준과 별도 잡음 기준을 각각 비교. 호출 수는 계산량 지표이며 속도 실측이 아님. CPU float32 집계에서 반올림 차이 가능; value 15개는 원래 GPU 점수를 사용.

## 반복 안정성 분석

- primary: 짝수 block 0·2·4·6과 홀수 block 1·3·5·7의 점수 평균을 각각 구한 뒤 선택 비교
- 보조: 그룹당 1·2·4묶음에 대해 서로 겹치지 않는 모든 그룹 쌍을 비교. 관측당 각각 28·210·35개 분할 평균
- 공식 `majority_mean`을 묶음마다 적용한 뒤 묶음 점수 평균. 120개 raw value를 한 번에 집계하는 다른 방식과 구분
- 분할을 독립 표본으로 세지 않음. 통계 표본은 episode가 서로 다른 관측 60개, bootstrap도 관측 단위
- 저예산 설정의 추가 비교 기준은 새로운 block 2–7 여섯 묶음의 평균. 기존 설정의 value 잡음과 공유하지 않는 진단용 기준이며 정답은 아님
- 행동 차이: 관절별 학습 데이터 action 표준편차로 나눈 trajectory RMS. 실제 동작·성공의 동등성을 판정하는 임계값은 설정하지 않음

후속 자원 배정용 gate는 4묶음 그룹 간 평균 선택 일치 80%. 실행 전 고정한 실용적 기준이며 통계적 확증 기준이 아님. 통과해도 고정 미래 조건의 value 안정성만 의미. 완료 결과를 확인한 뒤 future 잡음 반복·실측·DiT 표현 분석의 우선순위 결정.

## 실행·검증

```bash
PYTHON=/home/hoon/vla/vendor/cosmos-policy/.venv/bin/python
RUN=/home/hoon/vla/runs/dynalite_aloha_seed_v3_20261103
SOURCE=/home/hoon/vla/runs/dynalite_aloha_ensemble_v2_20261103

CUDA_VISIBLE_DEVICES='' $PYTHON experiments/value_budget_aloha.py --source "$SOURCE" --output "$RUN/offline_budget"
$PYTHON experiments/campaign_value_seed_aloha.py --root "$RUN" --configs configs/aloha_seed_v3 --python "$PYTHON" --phase smoke
$PYTHON experiments/campaign_value_seed_aloha.py --root "$RUN" --configs configs/aloha_seed_v3 --python "$PYTHON" --phase full
```

smoke는 별도 episode 5개, 공식 future 일치·반복 value 일치·저장 tensor roundtrip 검증. 통과한 worker hash에서만 full 시작. 일회성 smoke tensor·로그는 compact audit 보존 후 삭제.

기존 실제 GPU 작업을 피하고 GPU숫자 더미만 있는 GPU는 사용. 더미 tmux는 유지. 완료 행 fsync와 관측별 tensor 저장·hash 검증, worker 상태·ETA 기록. 실패를 무한 재시도하지 않으며, 재개 시 완료 관측 유지.

`REPORT.json`·`REPORT.md`는 2분마다 갱신. full 완료 시 60개 index·8후보·8묶음·15-value·원본 재현·tensor hash/내용 검사 후 `FULL_COMPLETE.json` 저장. `complete: true`와 `passed: true` 확인 후 최종 결과 사용.

## 완료 결과의 그래프 재생성

`plot_value_seed_aloha.py`는 완료된 원시 결과 hash를 대조한 뒤 seed 평균의 선택 안정성, 독립 value 잡음 기준의 계산 예산 비교, 관측별 행동 거리 분포 생성. GPU 추론 없이 Matplotlib 사용. 한글 표시를 위해 정적 한글 폰트 파일 경로 지정.

```bash
CUDA_VISIBLE_DEVICES='' $PYTHON experiments/plot_value_seed_aloha.py --run "$RUN" --font /path/to/Korean-Regular.ttf
```

결과는 실행 폴더의 `figures/`에 PNG·SVG와 `FIGURE_DATA.json`으로 저장. 그래프의 수치·원시 결과 hash를 함께 보존. 행동 거리 그림은 모든 점이 보이도록 축 범위를 설정하고, 반복 분할의 후보 쌍을 독립 관측으로 표시하지 않음. 연구 해석과 통합 문서는 Notion에서 관리.
