# DynaLite

**좋은 행동을 고르기 위해, 미래를 얼마나 자세히 예측해야 할까?**

Cosmos Policy의 미래 예측 계산량과 행동 선택의 안정성을 분석하는 6주 프로젝트. ALOHA 공개 체크포인트를 이용한 오프라인 분석이 기본 범위이며, 실물 로봇 평가는 제외.

- [최종 연구 계획 · Markdown](docs/research-plan.md)
- [최종 연구 계획 · HTML](docs/research-plan.html) — 파일을 브라우저에서 열어 보기
- [VLS 연구·실험 설명 · HTML](docs/vls-research.html) — 연구 질문, 실제 후보 선별 사례, 실측 결과와 후보 수 비교를 담은 단일 파일
- [VLS 관련 연구·다음 방향 · HTML](docs/vls-related-work-roadmap.html) — PSP 포함 핵심 문헌, Cosmos 구조 가설, 프로파일링 이후의 판단 순서
- [ALOHA 첫 실험 결과](docs/results/aloha_v1/README.md) — 180 episodes, 관측 540개. 계산 절감과 평가 잡음 민감도 분석
- [공식 ensemble 기준선 실행](experiments/ENSEMBLE.md) — 3-future/5-value 설정, 잡음 민감도와 계산 절감 비교
- [Value 예산·seed 반복 실행](experiments/VALUE_SEEDS.md) — 저장된 예측의 예산 분석, 관측 60개·잡음 8묶음 반복
- [정훈 제출본](paper/pdf/jeonghoon.pdf) · [지혜님 수정 추천본](paper/pdf/jihye.pdf) · [지혜님 변경 표시본](paper/pdf/jihye_review.pdf)
- [정훈 LaTeX](paper/proposal/jeonghoon.tex) · [지혜님 LaTeX](paper/proposal/main.tex) · [변경 표시 LaTeX](paper/proposal/jihye_review.tex)
- [지혜님 원본 PDF](paper/original/jihye.pdf) — 마지막으로 전달받은 파일을 그대로 보존
- [원본 양식](paper/template/) — 제공된 ZIP을 그대로 압축 해제한 폴더

## 편집과 PDF 미리보기

`paper/proposal/`의 파일을 수정하고 저장하면 세 버전을 자동 컴파일하고 PDF 미리보기를 갱신.

```bash
python scripts/preview.py
```

브라우저에서 <http://127.0.0.1:8765> 접속. 기본 화면은 정훈 제출본이며, 버튼으로 지혜님 수정 추천본·변경 표시본 전환. 같은 화면의 ‘연구 계획’ 링크로 HTML 열기. 종료는 `Ctrl+C`. 다른 포트는 `--port 8766`으로 지정.

Python 3와 [Tectonic](https://tectonic-typesetting.github.io/en-US/install.html) 필요. 컴파일러 탐색 순서: `TECTONIC` 환경변수가 있으면 해당 실행 파일, 없으면 `PATH`의 `tectonic` 또는 `.tools/tectonic`. TeX 패키지는 첫 빌드 시 Tectonic이 받아 캐시하며, 모델·데이터 다운로드 기능은 없음.

```bash
# 컴파일러 경로를 직접 지정하는 경우
TECTONIC=/path/to/tectonic python scripts/preview.py

# PDF만 한 번 생성
python scripts/preview.py --once
```

결과: `paper/pdf/jeonghoon.pdf`, `paper/pdf/jihye.pdf`, `paper/pdf/jihye_review.pdf`. 컴파일 성공 시 공유용 PDF도 갱신되므로 TeX 변경과 함께 커밋. 컴파일 오류가 발생하면 화면에 오류를 표시하고 마지막 정상 PDF 유지. 진단 로그가 있는 `build/`는 Git 추적 제외.

Codex LaTeX 편집기에서는 `paper/proposal/` 폴더를 열어 편집. 위 로컬 미리보기는 편집기의 내장 컴파일 지원 여부와 무관하게 사용 가능. Overleaf에서는 `paper/proposal/` 파일들을 업로드한 뒤 주 문서를 선택.

| 수정 대상 | 파일 |
| --- | --- |
| 공통 초록 | `paper/proposal/sections/abstract.tex` |
| 지혜님 역할 | `paper/proposal/sections/role_jihye.tex` |
| 정훈 역할 | `paper/proposal/sections/role_jeonghun.tex` |
| 변경 표시 방식 | `paper/proposal/revisions.tex` — 빨간 취소선: 삭제, 파란색: 추가 |
| 참고문헌 | `paper/proposal/references.bib` |
| 참고문헌 변경 표시 | `paper/proposal/references_review.tex` — 서지 정보 변경 시 함께 갱신 |

지혜님 원본 PDF의 제목과 네 문단 초록을 기준으로 복원. 제목은 *Towards Efficient Planning with Video World Models*, 부제는 원본 양식의 프로젝트 유형 선택에 맞춰 `UNIST AI50201 Custom Project`로 표기. 지혜님 원본에 없던 `Custom`은 변경 표시본에서 파란색으로 표시. 참고문헌은 Cosmos Policy, Adaptive-WAM, Fast-WAM, DINO-WM 4편으로 구성하며, 공식 서지 정보의 전체 저자와 본문 인용을 포함. DINO-WM은 이미지 복원 없이 시각적 특징을 예측해 planning을 수행하는 선행 사례로 초록에 한 문장 추가.

최소 수정의 이유는 평가 범위 명확화. 기록된 ALOHA 관측을 활용하며, 실제 로봇 성공률 대신 전체 계산을 수행한 planner 대비 행동 선택의 일관성을 비교한다는 표현으로 조정. 정훈 개인 역할은 원문의 구조를 유지하며 baseline 구현·runtime 평가 중심으로 작성. 지혜님 역할은 평가 표현만 최소 수정.

변경 표시본은 삭제를 빨간 취소선, 추가를 파란색으로 표시. 정훈 이름의 `Jeonghun` → `Jeonghoon` 정정도 변경 표시본에 표시하며, 학과(`Department of Computer Science and Engineering`) 정정은 일반 검정색으로 반영. 지혜님 작성자 정보는 원문 유지. 원본 양식의 글꼴·여백·목록·참고문헌 스타일을 유지하고, 취소선용 `ulem`은 변경 표시본에만 사용. 세 버전 모두 초록 뒤에 단 나눔을 넣어 `1 Team Organization`을 오른쪽 단 맨 위에서 시작.

## 저장소 범위

현재 포함 항목: 연구 계획, 원본 양식, 수정 제출본, 문서 미리보기 도구, [ALOHA 계산량 실험 코드](experiments/README.md). 공개 ALOHA base policy와 planning checkpoint로 중간 clean estimate·행동 순위·동일 GPU 추론 시간 비교.

향후 실험 코드·설정·작은 결과 요약도 이 저장소에서 관리. 체크포인트·데이터셋·대규모 실행 로그는 Git 외부 보관. 기존 실험 폴더 전체를 복사하지 않음.
