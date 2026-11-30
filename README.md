# Phishing URL Detection Using Machine Learning and Lexical Features

CAP 5150 course project — Sri Vardhan Reddy Gutta, University of Central Florida.

This project compares Logistic Regression, Random Forest, and XGBoost using 13 features computed directly from a URL string. It does not fetch the websites being classified. The evaluation includes five-fold development validation, a reserved random test set, a hostname-disjoint holdout, and an HTTPS feature ablation.

## Results

The cleaned PhiUSIIL dataset contains 235,370 unique URLs. The random test contains 47,074 URLs; the hostname holdout contains 38,256 URLs and has zero shared hostname strings with its training subset.

| Model | Random-test accuracy | Phishing recall | False positives | Missed phishing URLs |
|---|---:|---:|---:|---:|
| Logistic Regression | 99.371% | 98.572% | 9 | 287 |
| Random Forest | 99.586% | 99.130% | 20 | 175 |
| XGBoost | 99.590% | 99.120% | 16 | 177 |

These are results for a static dataset, not a claim of production reliability. Every legitimate URL in the cleaned dataset uses HTTPS; only 48.632% of phishing URLs do. Removing HTTPS reduces recall substantially, especially for Logistic Regression. Hostname separation does not remove possible registered-domain or campaign relationships. There is no external-dataset or chronological evaluation.

## Reproduce

Use Python 3.12 and create a virtual environment:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python download_data.py
python evaluate.py
python cross_validate.py
python make_report_assets.py
python verify_results.py
```

All scripts run from the repository root. Feature extraction and training are local. `download_data.py` downloads the source dataset from UCI and verifies its checksum. The raw CSV is intentionally excluded from version control.

Both holdout protocols retain the model settings established for the milestone. Five-fold validation uses only the 188,296-URL development pool; the reserved random test is excluded. Hostname grouping is performed inside that development pool. All splits and models use seed 42. No hyperparameter search or threshold tuning is performed. The phishing decision threshold is 0.5.

## Files

- `features.py`: deterministic URL features and shared imports.
- `evaluate.py`: fixed model settings, random test, hostname holdout, and ablations.
- `cross_validate.py`: five-fold development-pool validation.
- `final_results.json`, `cv_results.json`: recorded results, counts, dataset checksum, and versions.
- `make_report_assets.py`: generates LaTeX tables and the ablation plot from result files.
- `verify_results.py`: checks confusion counts and derived metrics.
- `report.tex`, `references.bib`, `*_table.tex`, `ablation.pdf`: report source and assets.
- `CAP5150_Final_Report_Sri_Vardhan_Reddy_Gutta.pdf`: report for review and submission.

Compile the report using a standard TeX Live installation with `acmart`, TikZ, and the ACM bibliography style:

```sh
pdflatex report
bibtex report
pdflatex report
pdflatex report
```

The main report is six pages; references follow separately. The course-provided final template's preamble is retained, with TikZ added for the methodology figure.

## Data

Prasad, A. and Chandra, S. (2024). [PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). UCI Machine Learning Repository. Dataset license: CC BY 4.0. The source label is 1 for legitimate and 0 for phishing; the experiment reverses it so phishing is positive.

CSV SHA-256: `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`.

Full bibliographic references are included in `references.bib` and the report.
