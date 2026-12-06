# ACL template provenance

`acl.sty` and `acl_natbib.bst` are the unmodified official files from https://github.com/acl-org/acl-style-files
(commit d5adc823ff0f80f98c80405ca0ab66c68e684409, 2026-06-29). `main.tex` follows `acl_latex.tex` of that repository
(two-column, `\usepackage[review]{acl}`). They were inspected before use (no shell escape, file writes or network calls; the
only URLs are in comments). Check the venue's current call for papers for the page limit and the exact style version
before submitting.

No LaTeX engine was installed on the machine that produced this draft, so `main.tex` has NOT been compiled. Compile with
`pdflatex main && pdflatex main` (the bibliography is disabled until references are verified).
