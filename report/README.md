# Project report (Persian, LaTeX)

The report source for the CAD course: «پیاده‌سازی سخت‌افزاری شبکهٔ عصبی چندلایه با آموزش روی تراشه».

## Compiling

The report needs **XeLaTeX**, because `xepersian` does not work with pdfLaTeX or LuaLaTeX. All fonts are bundled in `fonts/`, so nothing else has to be installed.

**Overleaf (easiest):**
1. *New Project → Upload Project*, then choose `report.zip`.
2. *Menu → Compiler → XeLaTeX*. Main document: `main.tex`.
3. Recompile once more so the table of contents, the lists and the cross-references fill in.

**Local (TeX Live or MiKTeX, with `xepersian`, `pgfplots` and `tikz`):**
```sh
xelatex main.tex
xelatex main.tex
```
Run it twice. No BibTeX or biber is needed: the bibliography is a plain `thebibliography`.

## Before submitting

- **University name:** edit `\university{...}` near the top of `main.tex`.
- **Logo:** save the university logo as `figures/logo.png`. Until then, the cover page shows a placeholder box.
- **Repository link:** the report cites `https://github.com/Bardiya-basafa/Hardware-Neural-Network` as the source-code link (`\repourl` in `main.tex`). Make sure the instructor can open it.

## Layout

| Path | Contents |
|---|---|
| `main.tex` | Preamble, fonts, cover page, front matter; `\input`s the sections |
| `sections/00-abstract.tex` … `09-principles.tex` | One file per report section |
| `figures/*.png` | ModelSim waveform captures |
| `data/*.csv` | Learning curves, the sigmoid look-up table and the 2-D datasets (read by pgfplots) |
| `fonts/` | Vazirmatn (SIL OFL) and DejaVu Sans Mono (DejaVu licence) |
| `tools/` | Scripts that produced the data and the figures, plus `lint_tex.py` |

## Reproducing the data and figures (Windows, ModelSim ASE 2020.1, run from the repository root)

```sh
# numbers for the result tables (logs in build/modelsim/)
vsim -c -do sim/regress.do

# data/sigmoid_lut.csv, data/ds_CIRCLE.csv, data/ds_BLOBS3.csv
python report/tools/make_data.py

# raw per-epoch scores from ModelSim, once per dataset (XOR PARITY3 CIRCLE BLOBS3 SEG7).
# Set OUT to a separate folder: the default (report/data) would overwrite the final CSVs.
vsim -c -do "set DS XOR; set OUT build/curves; do report/tools/learning_curves.do"

# compare with tools/nn_model.py and write report/data/curve_*.csv
python report/tools/curves_crosscheck.py build/curves build/modelsim

# one waveform figure (run where the compiled 'work' library is)
powershell -ExecutionPolicy Bypass -File report/tools/capture_wave.ps1 -Do report/tools/capture_w1_neuron.do -Out report/figures/wave_neuron.png
```

Each script documents its arguments in its first lines. The capture script opens and closes ModelSim windows on screen.

## Checking the sources without a TeX engine

```sh
python report/tools/lint_tex.py
```

This checks brace and environment balance, that every `\ref` has a `\label`, the citations against the bibliography (including IEEE first-citation order), that every figure and table has a caption, label and reference, the image and CSV files and the CSV column names, the font files, the package order, Arabic ي/ك, and that listings are ASCII-only.
