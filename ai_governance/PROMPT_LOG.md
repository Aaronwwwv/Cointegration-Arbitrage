# Prompt log

High-stakes interactions with AI tools (4 to 6 entries, at least one per student). Each entry keeps the prompt, what the model returned, and what we kept or changed.

Tools used in this project: Claude (Anthropic), Qwen. Every entry names the tool used.

---

### P01. Constraining the data and baseline pipeline (leakage, stationarity, split)
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-24
- **Tool:** Claude (Anthropic)
- **Decision at stake:** target definition, feature timing, train/validation/test split, statistical tests run before modelling, baseline choice.
- **Iteration:** the first project setup (2026-11-19, Claude and Qwen) only received the topic in one line: "Stock/Crypto prediction inferred by stocks/cryptos correlation". The output proposed class-imbalance handling and SMOTE, and gradient boosting and LSTM as models, without defining the target, the forecast horizon or the split. None of this applies to a regression on daily returns.
- **Prompt (verbatim excerpt, original in French):**
```text
RIGUEUR SCIENTIFIQUE (à appliquer et à vérifier à chaque étape)
- Prédire des rendements, pas des prix. Tester la stationnarité (ADF, KPSS). Distinguer corrélation
  et cointégration (Engle-Granger, Johansen). Estimer le hedge ratio sur le train uniquement.
- Aucun découpage aléatoire : découpage temporel, validation walk-forward. Scaler, imputation et
  sélection de variables ajustés sur le train seulement.
- La moyenne du secteur doit exclure l'action cible (sinon fuite de données).
- Toujours comparer à une baseline naïve (persistance, moyenne historique). Métriques : RMSE,
  précision directionnelle, et si on simule une stratégie, un Sharpe après coûts de transaction.
  Attention au biais de survie et aux tests multiples.
- Pas de promesse de rentabilité. Les résultats incertains sont présentés avec leur incertitude.
- Graines fixées (random_state=42), dépendances épinglées, chemins relatifs.
```
  Follow-up instruction for the dataset: "on prédit t+1 à partir de données inférieures ou égales à t".
- **Constraints given:** data schema (daily adjusted close, one column per ticker), leakage boundary (features at t or earlier, target at t+1, peer average without the target, scaler inside the training fold), assumptions to test (unit root with ADF and KPSS, cointegration with Engle-Granger), reference models (zero and historical mean), metrics with uncertainty.
- **What the model returned:** `src/features.py` (feature matrix indexed by decision date t, leave-one-out sector mean, a `check_no_lookahead` assertion), a chronological split 2015-2021 / 2022 / 2023-2024, notebook 01 (missing values, ADF/KPSS, correlations, Engle-Granger with Bonferroni), notebook 02 (zero, train mean, OLS, Ridge in a `Pipeline` with `TimeSeriesSplit`, block-bootstrap confidence intervals, a deliberate leakage control).
- **What we kept, changed or rejected, and why:** kept the structure and the tests. Rejected two interpretations that the model wrote before seeing the outputs, and one hyperparameter grid that was too narrow (see AI_AUDIT A01 and A02). Kept the test period untouched for the final comparison.
