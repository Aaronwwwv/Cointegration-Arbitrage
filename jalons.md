## Project milestones
One line per step of the project: what was done, where and why.

### History
- 2026-11-19 | Aaron | Repository initialised with the structure of the ML-2026 guidelines. Choice of topic: predicting one stock from correlated stocks of the same sector.
- 2026-11-24 | Aaron | requirements (statsmodels, scipy, yfinance 1.8.0), .gitignore for data/, download script for 10 US banks 2015-2024, PROMPT_LOG and AI_AUDIT templates, CONTRIBUTIONS in English.
- 2026-11-25 | Aaron | Notebook 01 (data quality, stationarity, correlation, cointegration on 2015-2021) and notebook 02 (baselines on 2022: no model beats the zero forecast). src/features.py, src/metrics.py, README, PROMPT_LOG P01, AI_AUDIT A01-A03.
- 2026-11-29 | Aaron | Step 3: notebooks 03 to 06. No model beats the train mean on the test period 2023-2024. PROMPT_LOG P02, AI_AUDIT A04-A06.
- 2026-12-06 | Ruben | Notebook 07 (independent check of the sector columns, network grid extended beyond its edge, training period only), references verified on Crossref, English LaTeX report in report/ (10 pages, numbers taken from notebooks 01 to 07), CONTRIBUTIONS updated, PROMPT_LOG P03, AI_AUDIT A07-A08.
- 2026-12-06 | Ruben | scope.md: business objectives, data, targets, split, success criterion, out of scope and risks in one page (step 1 content, previously only in the README and the report).
- 2026-12-06 | Maël | Corrected `on_grid_edge` (grids of two values were never checked), extended grids and audit (notebook 03, section 7), Diebold-Mariano test with HAC variance and Holm correction (`src/metrics.py`, notebook 03, section 8), limitations of AutoML v0.1 (notebook 03, section 9), one sentence corrected in notebook 06, CONTRIBUTIONS, AI_AUDIT A09, PROMPT_LOG P04.
- 2026-12-06 | Aaron | Merged the branches of Maël and Ruben (P03/P04 and A07 renumbered, entries removed by the merge restored). Data snapshot committed in data/raw/ so that the whole group runs on the same prices. Source of the equal-weight ensemble in notebook 04 made precise.
- 2026-12-06 | Maël | PROMPT_LOG P04 completed with the constrained follow-up on diebold_mariano and holm (code kept, rewrite rejected). Wording corrected in notebook 03 (gradient-boosting max_iter = 300 is the upper edge; justification of the HAC variance), in AI_AUDIT A09 and in the docstring of diebold_mariano.
- 2026-12-08 | Ruben | Report updated with the module 2 audit (corrected grid-edge check and extended grids, Diebold-Mariano test with Holm correction over 16 variants), the working-paper source of the equal-weight ensemble (Krauss et al., 2016) and the versioned data snapshot. Notebook 07 re-run on the snapshot: same outputs. README sentence on data corrected.
- 2026-12-08 | Aaron | Notebook 08 (comparison of all models on error, direction and risk metrics), tables for the report in report/tables/.
- 2026-12-09 | Maël | Reproducibility check of notebooks 01 to 08 on a fresh clone and a new Python 3.12 environment (no error, same outputs, files rewritten by the run restored). Notebook 03 now points to AI_AUDIT A09 for the grid-edge fix. Module 2 paragraph for the comparative results in report/sections/module2_comparison.tex.
