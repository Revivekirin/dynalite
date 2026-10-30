DynaLite — AI50201 proposal

문서 구성
- jeonghoon.tex → ../pdf/jeonghoon.pdf: 정훈 개인 제출본, 기본 미리보기
- main.tex → ../pdf/jihye.pdf: 지혜님 수정 추천본
- jihye_review.tex → ../pdf/jihye_review.pdf: 지혜님 변경 표시본
- revisions.tex: 삭제는 빨간 취소선, 추가는 파란색으로 표시
- references.bib: 전체 저자와 출판 정보를 포함한 참고문헌 4편
- references_review.tex: 참고문헌 변경 표시. 서지 정보 수정 시 정식 BibTeX 출력과 함께 갱신
- sections/abstract.tex: 세 버전이 공유하는 초록
- sections/role_*.tex: 개인별 역할

복원 기준과 수정 이유
- ../original/jihye.pdf: 마지막으로 전달받은 지혜님 PDF를 바이트 그대로 보존.
- 제목: Towards Efficient Planning with Video World Models.
- 부제: 원본 양식의 프로젝트 유형 선택에 맞춰 UNIST AI50201 Custom Project로 표기. 지혜님 원본에 없던 Custom은 변경 표시본에서 파란색으로 표시.
- 원문의 네 문단 초록과 문장 대부분 유지. 기록된 ALOHA 관측을 사용한다는 범위와 DINO-WM의 특징 예측 기반 planning 사례 한 문장 추가.
- 실제 로봇 성공률 평가로 읽힐 수 있는 표현을 full-budget planner 대비 행동 선택 일관성으로 최소 수정.
- 정훈 역할은 원문의 구조를 유지하며 baseline 구현·runtime 평가 중심으로 개인화.
- 지혜님 역할은 원문을 유지하며 planning performance 표현만 action-selection consistency로 조정.
- 참고문헌은 Cosmos Policy, Adaptive-WAM, Fast-WAM, DINO-WM 4편. 공식 arXiv·PMLR 서지 정보로 저자·출판 정보를 보완하고 본문에 모두 인용.
- 변경 표시본에는 추가된 저자·본문 문장·인용과 DINO-WM 참고문헌 전체를 파란색으로 표시하고, 논문명 대문자 표기 수정도 빨간 취소선과 파란색으로 표시.
- 정훈 이름은 변경 표시본에서 Jeonghun을 빨간 취소선, Jeonghoon을 파란색으로 표시. 제출본에는 수정된 이름만 사용. 학과(Department of Computer Science and Engineering)는 변경 표시 없이 일반 검정색으로 정정.
- 지혜님 작성자 이름·학과·이메일은 원문 유지.

범위
- 공개 ALOHA base-policy + rollout-refined planning checkpoint의 오프라인 분석.
- 실제 로봇 사용 계획 제외.
- 제출본은 ALOHA 오프라인 분석에 집중. 원본 양식의 초록·팀 구성·개인별 기여 항목으로 구성.
- 최종 계산의 행동 순위는 비교 기준이며 실제 행동 품질의 정답으로 간주하지 않음.
- 규칙 개발/평가 episode 분리는 중단 기준의 검증을 위한 것. 기존 checkpoint가 공개 데모를 학습에 사용했으므로, 이 분리만으로 pretrained 모델의 미관측 환경 일반화를 주장하지 않음.
- 역할 분담은 팀 협의에 맞춰 role 파일에서 수정 가능.

편집 및 빌드
Codex LaTeX 편집기 또는 Overleaf에서 main.tex를 주 문서로 선택.
정훈님 제출본은 jeonghoon.tex를 주 문서로 선택.
지혜님 변경 표시본은 jihye_review.tex를 주 문서로 선택.
저장소 루트에서 python scripts/preview.py 실행 시 세 버전 자동 컴파일.
로컬 TeX Live 설치 시:
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
  latexmk -pdf -interaction=nonstopmode -halt-on-error jeonghoon.tex
  latexmk -pdf -interaction=nonstopmode -halt-on-error jihye_review.tex

원본 ZIP의 acl.sty와 acl_natbib.bst는 그대로 사용.
글꼴·크기·여백·목록 구조 유지. ulem은 변경 표시본의 취소선에만 사용.
세 버전 모두 초록 뒤의 단 나눔으로 Team Organization을 오른쪽 단 맨 위에서 시작.
공유 Git 저장소에는 이 폴더를 paper/proposal/ 아래에 배치하는 구성 권장.
체크포인트·데이터셋·raw 로그는 저장소 외부 보관.

공식 자료
- Base policy: https://huggingface.co/nvidia/Cosmos-Policy-ALOHA-Predict2-2B
- Planning model: https://huggingface.co/nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B
- 공개 ALOHA 데이터: https://huggingface.co/datasets/nvidia/ALOHA-Cosmos-Policy
- 기반 video model: nvidia/Cosmos-Predict2-2B-Video2World
- 논문 및 선행연구: references.bib의 공식 arXiv·PMLR 링크
