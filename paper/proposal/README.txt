DynaLite — AI50201 proposal

제출 대상
- main.tex: 지혜님 개인 제출본
- jeonghun.tex: 정훈님 개인 제출본
- sections/abstract.tex: 두 제출본이 공유하는 초록
- sections/role_*.tex: 개인별 역할
- settings.tex: Custom/Default 분류 설정. 현재 Custom으로 가정.

범위
- 공개 ALOHA base-policy + rollout-refined planning checkpoint의 오프라인 분석.
- 실제 로봇 사용 계획 제외.
- 제출본은 ALOHA 오프라인 분석에 집중. RoboCasa의 1-step 결과는 선행연구 설명에만 사용.
- 최종 계산의 행동 순위는 비교 기준이며 실제 행동 품질의 정답으로 간주하지 않음.
- 규칙 개발/평가 episode 분리는 중단 기준의 검증을 위한 것. 기존 checkpoint가 공개 데모를 학습에 사용했으므로, 이 분리만으로 pretrained 모델의 미관측 환경 일반화를 주장하지 않음.
- 역할 분담은 초안 기준: 지혜님 — 중간 표현·value/ranking 분석, 정훈님 — baseline·runtime·통제 평가. 팀 협의에 맞춰 role 파일에서 수정 가능.

편집 및 빌드
Codex LaTeX 편집기 또는 Overleaf에서 main.tex를 주 문서로 선택.
정훈님 제출본은 jeonghun.tex를 주 문서로 선택.
로컬 TeX Live 설치 시:
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
  latexmk -pdf -interaction=nonstopmode -halt-on-error jeonghun.tex

원본 ZIP의 acl.sty와 acl_natbib.bst는 그대로 사용.
공유 Git 저장소에는 이 폴더를 paper/proposal/ 아래에 배치하는 구성 권장.
체크포인트·데이터셋·raw 로그는 저장소 외부 보관.

공식 자료
- Base policy: https://huggingface.co/nvidia/Cosmos-Policy-ALOHA-Predict2-2B
- Planning model: https://huggingface.co/nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B
- 공개 ALOHA 데이터: https://huggingface.co/datasets/nvidia/ALOHA-Cosmos-Policy
- 기반 video model: nvidia/Cosmos-Predict2-2B-Video2World
- 논문 및 선행연구: references.bib의 공식 arXiv 링크
