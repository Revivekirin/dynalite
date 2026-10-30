DynaLite proposal sources

original/jihye.pdf is a byte-for-byte copy of Jihye's latest supplied PDF.
proposal/ restores that document's title and four-paragraph abstract, with
the evaluation-scope recommendations and bibliography corrections below.
  jeonghoon.tex: Jeonghoon Park's individual submission
  main.tex: clean recommendation for Jihye Kim
  jihye_review.tex: the same recommendation with visible changes
  revisions.tex: red deletions with strikethrough; blue additions
  references_review.tex: review-only bibliography matching ACL BibTeX output
  sections/abstract.tex: shared abstract
  sections/role_*.tex: individual contributions

The title is Towards Efficient Planning with Video World Models.
The subtitle is UNIST AI50201 Custom Project, selecting the project type required
by the original template. The review marks the added word Custom in blue.
The four references are Cosmos Policy, Adaptive-WAM, Fast-WAM, and DINO-WM, with full
authors and publication metadata verified from official arXiv and PMLR records.
All four are cited in the abstract. One added sentence introduces DINO-WM as an
example of planning with predicted visual features without image reconstruction.
No settings.tex is needed.
The review marks added authors, references, and abstract text in blue;
title capitalization corrections also show the original text in red strikethrough.
When changing references.bib, update references_review.tex to match its accepted
ACL BibTeX output. Clean submissions use the unmodified bibliography style directly.

The recommendations clarify offline evaluation using recorded ALOHA
observations and action-selection consistency against the full-budget planner,
rather than implying measured physical-robot task success. Jeonghoon's role
follows the original structure with baseline implementation and runtime
evaluation; Jihye's role has only the minimal consistency-wording change.
The review marks the name correction from Jeonghun to Jeonghoon with a red
strikethrough and a blue replacement. Department of Computer Science and
Engineering is corrected in normal black text, without change marks.
Clean PDFs use only the corrected name. Jihye's author header remains unchanged.

template/ contains exactly the four files extracted from the supplied ZIP.
Do not edit template/: make proposal changes under proposal/.
TEMPLATE_SOURCE.json records original archive and file hashes.
The original acl.sty and acl_natbib.bst are used unchanged in proposal/.
Preserve the template's typography, spacing, and list structures. The requested
column break after the abstract starts Team Organization at the top of the
right column in all three versions. Do not change formatting to force a page count.
The ulem package is
loaded only for strikethrough in the change-marked review PDF.

Compiled PDFs are generated under paper/pdf/:
  jeonghoon.pdf: individual submission (default preview)
  jihye.pdf: clean recommendation
  jihye_review.pdf: recommendation with red deletions and blue additions
Run python scripts/preview.py from the repository root for live updates of all
three versions. The original PDF is never overwritten by the build.
The original template includes the bibliography style; proposal/main.tex
does not declare it twice.
