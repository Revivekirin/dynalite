DynaLite proposal sources

original/jihye.pdf is a byte-for-byte copy of Jihye's latest supplied PDF.
proposal/ restores that document's title, four-paragraph abstract, and three
references, with only the evaluation-scope recommendations described below.
  jeonghoon.tex: Jeonghoon Park's individual submission
  main.tex: clean recommendation for Jihye Kim
  jihye_review.tex: the same recommendation with visible changes
  revisions.tex: red deletions with strikethrough; blue additions
  sections/abstract.tex: shared abstract
  sections/role_*.tex: individual contributions

The title is Towards Efficient Planning with Video World Models.
The original subtitle is UNIST AI50201 Project, without a Custom assumption.
The original reference list is retained without added authors or in-text
citations. No settings.tex is needed.

The recommendations clarify offline evaluation using recorded ALOHA
observations and action-selection consistency against the full-budget planner,
rather than implying measured physical-robot task success. Jeonghoon's role
follows the original structure with baseline implementation and runtime
evaluation; Jihye's role has only the minimal consistency-wording change.
Jeonghoon's name and Department of Computer Science and Engineering are
corrected in normal black text, without change marks. Jihye's author header
remains unchanged.

template/ contains exactly the four files extracted from the supplied ZIP.
Do not edit template/: make proposal changes under proposal/.
TEMPLATE_SOURCE.json records original archive and file hashes.
The original acl.sty and acl_natbib.bst are used unchanged in proposal/.
Preserve the template's typography, spacing, and list structures; edit only
content. Do not change formatting to force a page count. The ulem package is
loaded only for strikethrough in the change-marked review PDF.

Compiled PDFs are generated under paper/pdf/:
  jeonghoon.pdf: individual submission (default preview)
  jihye.pdf: clean recommendation
  jihye_review.pdf: recommendation with red deletions and blue additions
Run python scripts/preview.py from the repository root for live updates of all
three versions. The original PDF is never overwritten by the build.
The original template includes the bibliography style; proposal/main.tex
does not declare it twice.
