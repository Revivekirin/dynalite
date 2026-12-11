# AI50201 final report

This folder contains the files extracted from the
[official ACL ZIP](https://github.com/acl-org/acl-style-files/archive/d5adc823ff0f80f98c80405ca0ab66c68e684409.zip).
The original example is [acl_latex.tex](acl_latex.tex).
Use [final.tex](final.tex) for the course report.

## Course report requirements

Use ACL format with **6–8 pages of main text**, excluding the references and
appendix. Include Title, Abstract, Introduction (goal and hypotheses),
Related Work, Approach, Experimental Setup, Results and Analysis,
Limitations, Conclusion, and References. In Results and Analysis,
distinguish observations from hypothesized causes and support both with evidence.

## Preview

Run from this directory.

| Command | PDF |
| --- | --- |
| ./build.sh | [build/final.pdf](build/final.pdf) |
| ./watch.sh | [build/final.pdf](build/final.pdf), rebuilt when sources are saved |
| ./build.sh example | [build/acl_latex.pdf](build/acl_latex.pdf), the original ACL example |

Use Ctrl+C to stop the watcher. A failed rebuild keeps the previous preview.
The three proposal PDFs are in [../proposal/](../proposal/).
