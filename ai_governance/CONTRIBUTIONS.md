# Contributions

The pipeline is split into 3 modules, one owner per student. Every student writes at least one entry in `PROMPT_LOG.md` and one in `AI_AUDIT.md`.

| Module | Owner | Scope |
| --- | --- | --- |
| 1. Data and preprocessing | Aaron Dinguirard | Download, cleaning, log-returns, stationarity tests (ADF, KPSS), cointegration tests on the training period, feature construction at time t, chronological split |
| 2. Baseline and AutoML | [to assign] | Naive baselines, linear models in scikit-learn pipelines, walk-forward validation, hyperparameter search, metrics with confidence intervals |
| 3. Advanced models and report | [to assign] | Models from Step 3 of the guidelines (ensembles, one model outside the course with a reference paper), comparison with the baseline, LaTeX report |

## Log of work per module

| Date | Module | Author | Work done |
| --- | --- | --- | --- |
| 2026-11-24 | 1 | Aaron | Data download script, repository setup for governance files |
| 2026-11-25 | 1, 2 | Aaron | Notebook 01 (quality checks, ADF/KPSS, correlations, Engle-Granger), notebook 02 (zero, mean, OLS and Ridge baselines on 2022), `src/features.py`, `src/metrics.py` |
| 2026-11-29 | 2, 3 | Aaron | Notebooks 03 (AutoML, walk-forward, classification), 04 (neural network, ensemble, relative target), 05 (rolling cointegration), 06 (final test 2023-2024, trading rule with costs); `src/models.py`, `src/walkforward.py`, `src/cointegration.py` |
