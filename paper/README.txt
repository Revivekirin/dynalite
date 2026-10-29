DynaLite proposal sources

proposal/ contains the revised, editable submission.
  main.tex: Jihye Kim
  jeonghoon.tex: Jeonghoon Park
  sections/abstract.tex: shared scientific scope
  settings.tex: course category (Custom assumed)

template/ contains exactly the four files extracted from the supplied ZIP.
Do not edit template/: make proposal changes under proposal/.
TEMPLATE_SOURCE.json records original archive and file hashes.
The original acl.sty and acl_natbib.bst are used unchanged in proposal/.
Preserve the template's typography, spacing, and list structures; edit only
content and citations. Do not change formatting to force a page count.

Compiled PDFs are generated under paper/pdf/jihye.pdf and
paper/pdf/jeonghoon.pdf and shared alongside their sources.
Run python scripts/preview.py from the repository root for live updates.
The original template includes the bibliography style; proposal/main.tex
does not declare it twice.
