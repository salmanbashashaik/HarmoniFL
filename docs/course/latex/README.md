# HarmoniFL course report

[View the current PDF](../HarmoniFL_Report.pdf)

The E13 report documents the system and uses synthetic results. The [study summary](../calibration-report.md) and [training order and handoff study](../report.md) describe the experiments.

## Course documents

[Open the course package and demonstration guide](../deliverables.md). The three written documents use the same project style. The individual recording slides use Beamer.

| Main file | PDF to review |
| --- | --- |
| `final_report.tex` | [Technical documentation](../HarmoniFL_Report.pdf) |
| `proposal.tex` | [Research proposal](../HarmoniFL_Proposal.pdf) |
| `literature_review.tex` | [Individual literature review](../Krish_Patel_Literature_Review.pdf) |
| `recording.tex` | [Recording slides](../Krish_Patel_Recording_Slides.pdf) |

## Build on macOS and Windows

Install a full TeX distribution once, then reopen your terminal.

- **macOS** — install [MacTeX](https://www.tug.org/mactex/) and use Terminal.
- **Windows** — install [TeX Live for Windows](https://www.tug.org/texlive/windows.html) with the full scheme and use PowerShell.

From the repository root on either system, run

```text
cd docs/course/latex
latexmk -pdf -interaction=nonstopmode -halt-on-error final_report.tex
```

To build all four PDFs after entering this directory, run `latexmk -pdf -interaction=nonstopmode -halt-on-error final_report.tex proposal.tex literature_review.tex recording.tex`. Open `final_report.pdf` in that folder. The build runs pdfLaTeX and BibTeX as needed. No Python, patient data, or training run is required. If the command is missing, check that `latexmk -v`, `pdflatex --version` and `bibtex --version` work in the same terminal after restarting it.

## Edit and preview

- Edit `final_report.tex` for the title, authors, sections, captions and equations.
- Edit the TikZ drawings under `figures/` and the bibliography in `references.bib`.
- Run the same build command after edits. For automatic rebuilds while editing, use `latexmk -pdf -pvc final_report.tex` and stop with Ctrl+C. If a viewer locks the PDF on Windows, close it and rebuild.
- To remove temporary files while keeping the PDF, run `latexmk -c final_report.tex`. Git ignores local build products. After reviewing the rebuilt PDF, refresh the shared copy with the command for your platform and commit it alongside the source changes.

| Platform | Run from this directory |
| --- | --- |
| macOS | `cp final_report.pdf ../HarmoniFL_Report.pdf` |
| Windows PowerShell | `Copy-Item final_report.pdf ../HarmoniFL_Report.pdf` |

For other documents, substitute the main file and matching PDF name from the table above. The proposal and review use `course_header.tex`. Keep `literature.bib` and `references.bib` in the same folder.

For Overleaf, upload the contents of this directory with its subfolders intact. Select the desired main file above and pdfLaTeX as the compiler.

## Update the synthetic results

The checked-in `results/numbers.tex` supplies table rows, plotted values and headline numbers. To refresh it after updating the synthetic Markdown tables, run the command for your system from this directory with Python 3.10 or later.

| Platform | Command |
| --- | --- |
| macOS | `python3 refresh_numbers.py` |
| Windows | `py -3 refresh_numbers.py` |

The script reads [the main results](../../results/calibration_study_synthetic.md), [size and clipping experiments](../../results/calibration_size_and_clipping.md) and [checkpoint scores](../report.md). It assumes the table structure of [the original snapshot](https://github.com/salmanbashashaik/HarmoniFL/tree/5854ceae86c5608904bcb242698bfa8567cbecc2).

Run `git diff -- results/numbers.tex` and review the values. Check the prose, fixed plot scales, labels and revision links in the TeX sources manually. Rebuild and inspect the PDF before committing the changes including `results/numbers.tex`. Keep credentialed data out of this workflow.

## Layout credits

The report adapts the [single-column final report by Krish Patel](https://github.com/KrishPatel13/query-runtime-transfer/blob/f44fbb792cd78ad9fa409f7ec79ef54d5972f265/final_report.tex) (2026) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The layout keeps the title rules and section styling. This version changes the course footer, report content and diagrams, and uses natbib with BibTeX in place of the original watml bibliography setup. The accompanying project.sty retains its original authors' notices and terms.
