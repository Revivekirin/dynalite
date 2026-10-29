# DynaLite

**좋은 행동을 고르기 위해, 미래를 얼마나 자세히 예측해야 할까?**

Cosmos Policy의 미래 예측 계산량과 행동 선택의 안정성을 분석하는 6주 프로젝트. ALOHA 공개 체크포인트를 이용한 오프라인 분석이 기본 범위이며, 실물 로봇 평가는 제외.

- [최종 연구 계획 · Markdown](docs/research-plan.md)
- [최종 연구 계획 · HTML](docs/research-plan.html) — 파일을 브라우저에서 열어 보기
- [제출본 LaTeX](paper/proposal/main.tex) · [정훈 제출본](paper/proposal/jeonghoon.tex)
- [지혜님 PDF](paper/pdf/jihye.pdf) · [정훈 PDF](paper/pdf/jeonghoon.pdf)
- [원본 양식](paper/template/) — 제공된 ZIP을 그대로 압축 해제한 폴더

## 편집과 PDF 미리보기

`paper/proposal/`의 파일을 수정하고 저장하면 두 제출본을 자동 컴파일하고 PDF 미리보기를 갱신.

```bash
python scripts/preview.py
```

브라우저에서 <http://127.0.0.1:8765> 접속. 지혜님·정훈 버튼으로 제출본 전환. 같은 화면의 ‘연구 계획’ 링크로 HTML 열기. 종료는 `Ctrl+C`. 다른 포트는 `--port 8766`으로 지정.

Python 3와 [Tectonic](https://tectonic-typesetting.github.io/en-US/install.html) 필요. 컴파일러 탐색 순서: `TECTONIC` 환경변수가 있으면 해당 실행 파일, 없으면 `PATH`의 `tectonic` 또는 `.tools/tectonic`. TeX 패키지는 첫 빌드 시 Tectonic이 받아 캐시하며, 모델·데이터 다운로드 기능은 없음.

```bash
# 컴파일러 경로를 직접 지정하는 경우
TECTONIC=/path/to/tectonic python scripts/preview.py

# PDF만 한 번 생성
python scripts/preview.py --once
```

결과: `paper/pdf/jihye.pdf`, `paper/pdf/jeonghoon.pdf`. 컴파일 성공 시 공유용 PDF도 갱신되므로 TeX 변경과 함께 커밋. 컴파일 오류가 발생하면 화면에 오류를 표시하고 마지막 정상 PDF 유지. 진단 로그가 있는 `build/`는 Git 추적 제외.

Codex LaTeX 편집기에서는 `paper/proposal/` 폴더를 열어 편집. 위 로컬 미리보기는 편집기의 내장 컴파일 지원 여부와 무관하게 사용 가능. Overleaf에서는 `paper/proposal/` 파일들을 업로드한 뒤 주 문서를 선택.

| 수정 대상 | 파일 |
| --- | --- |
| 공통 초록 | `paper/proposal/sections/abstract.tex` |
| 지혜님 역할 | `paper/proposal/sections/role_jihye.tex` |
| 정훈 역할 | `paper/proposal/sections/role_jeonghun.tex` |
| 제출 유형 | `paper/proposal/settings.tex` — 현재 `Custom` 가정 |
| 참고문헌 | `paper/proposal/references.bib` |

원본 양식의 개인별 제출 안내에 따라 공통 초록과 개인별 이름·기여 부분을 분리. 역할 분담은 협의에 따라 수정 가능.

## 저장소 범위

현재 포함 항목: 연구 계획, 원본 양식, 수정 제출본, 문서 미리보기 도구. 연구 모델 실행 코드는 아직 미구현.

향후 실험 코드·설정·작은 결과 요약도 이 저장소에서 관리. 체크포인트·데이터셋·대규모 실행 로그는 Git 외부 보관. 기존 실험 폴더 전체를 복사하지 않음.
