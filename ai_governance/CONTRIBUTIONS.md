# Contributions

The pipeline is split into 3 modules, one owner per student. Every student writes at least one entry in `PROMPT_LOG.md` and one in `AI_AUDIT.md`.

| Module | Owner | Scope |
| --- | --- | --- |
| 1. Data and preprocessing | Aaron Dinguirard | Download, cleaning, log-returns, stationarity tests (ADF, KPSS), cointegration tests on the training period, feature construction at time t, chronological split |
| 2. Baseline and AutoML | Maël Paget | Naive baselines, linear models in scikit-learn pipelines, walk-forward validation, hyperparameter search, metrics with confidence intervals |
| 3. Advanced models and report | Ruben Salaun | Models from Step 3 of the guidelines (ensembles, one model outside the course with a reference paper), comparison with the baseline, LaTeX report |

## Log of work per module

Notebooks 02 to 06 and `src/models.py`, `src/walkforward.py`, `src/cointegration.py` were first written by Aaron (2026-11-25 and 2026-11-29). From 2026-12-06 each module owner reviews, corrects and extends the code of their module, and answers for it at the oral defence.

| Date | Module | Author | Work done |
| --- | --- | --- | --- |
| 2026-11-24 | 1 | Aaron | Data download script, repository setup for governance files |
| 2026-11-25 | 1, 2 | Aaron | Notebook 01 (quality checks, ADF/KPSS, correlations, Engle-Granger), notebook 02 (zero, mean, OLS and Ridge baselines on 2022), `src/features.py`, `src/metrics.py` |
| 2026-11-29 | 2, 3 | Aaron | Notebooks 03 (AutoML, walk-forward, classification), 04 (neural network, ensemble, relative target), 05 (rolling cointegration), 06 (final test 2023-2024, trading rule with costs); `src/models.py`, `src/walkforward.py`, `src/cointegration.py` |
| 2026-12-06 | 3 | Ruben | Review of notebooks 03 to 06 against their printed outputs. Notebook 07: independent recomputation of the `sector_lag*` columns and extension of the network grid beyond its edge (training period only). Verification of the references on Crossref. English LaTeX report in `report/`. PROMPT_LOG P03, AI_AUDIT A07-A08 |
| 2026-12-06 | 2 | Maël | Corrected grid-edge check in `src/walkforward.py`, extended searches and audit (notebook 03, section 7), Diebold-Mariano test with HAC variance and Holm correction (`src/metrics.py`, notebook 03, section 8), limitations of AutoML v0.1 (notebook 03, section 9); AI_AUDIT A09, PROMPT_LOG P04 |
| 2026-12-08 | 1, 3 | Aaron | Notebook 08: every model on 2022 and 2023-2024 with regression, direction (precision, recall, F1, F2, MCC, AUC, Brier) and risk metrics (Sharpe, Sortino, Calmar, drawdown); `src/comparison.py`; LaTeX tables in `report/tables/` |
| 2026-12-09 | 2 | Maël | Reproducibility check on a fresh clone of `main` (commit f640eee) on Windows (Codespaces was not available because of a problem with my Git setup), with a new Python 3.12.10 environment and `pip install -r requirements.txt`. Notebooks 01 to 08 were executed in order with `jupyter nbconvert --execute` into a folder outside the repository: no error, 5.0 minutes in total. The printed outputs match the committed ones except for run times, the order of two rows with the same p-value and floating-point differences in the last digits. The run rewrites 10 figures in `report/figures/` and the three `results/comparison_*.csv` files with the same values. They were restored and not committed. Audit reference in notebook 03 corrected (A07 to A09). Module 2 paragraph for the comparative results in `report/sections/module2_comparison.tex` |
| 2026-12-09 | 3 | Ruben | Report: section 5 "Comparative results" built on notebook 08 (error, direction and risk metrics, Holm correction), new abstract and discussion, check of every number of the report against the notebook outputs, turnover defined in the text. PROMPT_LOG P05, AI_AUDIT A10 |
