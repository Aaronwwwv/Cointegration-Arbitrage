# Contributions

The pipeline is split into 3 modules, one owner per student. Every student writes at least one entry in `PROMPT_LOG.md` and one in `AI_AUDIT.md`.

| Module | Owner | Scope |
| --- | --- | --- |
| 1. Data and preprocessing | Aaron Dinguirard | Download, cleaning, log-returns, stationarity tests (ADF, KPSS), cointegration tests on the training period, feature construction at time t, chronological split |
| 2. Baseline and AutoML | Maël [NOM DE FAMILLE] | Naive baselines, linear models in scikit-learn pipelines, walk-forward validation, hyperparameter search, metrics with confidence intervals |
| 3. Advanced models and report | Ruben [NOM DE FAMILLE] | Models from Step 3 of the guidelines (ensembles, one model outside the course with a reference paper), comparison with the baseline, LaTeX report |

## Log of work per module

Notebooks 02 to 06 and `src/models.py`, `src/walkforward.py`, `src/cointegration.py` were first written by Aaron (2026-11-25 and 2026-11-29). From 2026-12-06 each module owner reviews, corrects and extends the code of their module, and answers for it at the oral defence.

| Date | Module | Author | Work done |
| --- | --- | --- | --- |
| 2026-11-24 | 1 | Aaron | Data download script, repository setup for governance files |
| 2026-11-25 | 1, 2 | Aaron | Notebook 01 (quality checks, ADF/KPSS, correlations, Engle-Granger), notebook 02 (zero, mean, OLS and Ridge baselines on 2022), `src/features.py`, `src/metrics.py` |
| 2026-11-29 | 2, 3 | Aaron | Notebooks 03 (AutoML, walk-forward, classification), 04 (neural network, ensemble, relative target), 05 (rolling cointegration), 06 (final test 2023-2024, trading rule with costs); `src/models.py`, `src/walkforward.py`, `src/cointegration.py` |
| 2026-12-07 | 2 | Maël | Corrected grid-edge check in `src/walkforward.py`, extended searches and audit (notebook 03, section 7), Diebold-Mariano test with HAC variance and Holm correction (`src/metrics.py`, notebook 03, section 8), limitations of AutoML v0.1 (notebook 03, section 9); AI_AUDIT A07, PROMPT_LOG P03 |
