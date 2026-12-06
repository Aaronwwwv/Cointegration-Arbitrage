## Jalons du projet
Ici on met toutes les étapes du projet, après chaque modification on ajoute une courte description de ce qu'on a fait, où on l'a fait et pourquoi on l'a fait. 

### Historique
- 2026-11-19 | Aaron | Initialisation du repo, structure conforme aux guidelines ML-2026, réflexion sur le sujet (prédiction d'un stock à partir de stocks corrélés dans un secteur).
- 2026-11-24 | Aaron | requirements (statsmodels, scipy, yfinance 1.8.0), .gitignore for data/, download script for 10 US banks 2015-2024, PROMPT_LOG and AI_AUDIT templates, CONTRIBUTIONS in English.
- 2026-11-25 | Aaron | Notebook 01 (data quality, stationarity, correlation, cointegration on 2015-2021) and notebook 02 (baselines on 2022: no model beats the zero forecast). src/features.py, src/metrics.py, README, PROMPT_LOG P01, AI_AUDIT A01-A03.
- 2026-11-29 | Aaron | Step 3: notebooks 03 to 06. No model beats the train mean on the test period 2023-2024. PROMPT_LOG P02, AI_AUDIT A04-A06.
- 2026-12-07 | Maël | Correction de `on_grid_edge` (grilles à 2 valeurs ignorées), grilles élargies et audit (nb 03 section 7), test de Diebold-Mariano HAC et correction de Holm (`src/metrics.py`, nb 03 section 8), tableau des limites de la v0.1 (nb 03 section 9), correction d'une phrase du nb 06, README (version de Python), CONTRIBUTIONS, AI_AUDIT A07, PROMPT_LOG P03.
