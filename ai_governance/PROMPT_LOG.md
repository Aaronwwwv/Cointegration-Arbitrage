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

---

### P02. Step 3 experiments under standing leakage and evaluation rules
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-29
- **Tool:** Claude (Anthropic)
- **Decision at stake:** which advanced models to run, how to validate them without touching the test period, and when the test period may be used.
- **Iteration:** the request itself was short ("look at the repository, tell me what to do, Step 3 today"). The constraints came from a standing instruction file (`AGENTS.md`, kept outside the repository because it also holds personal writing rules), written after P01 so that every session starts from the same rules.
- **Prompt (verbatim excerpt of the standing rules, original in French):**
```text
- Cible = log-rendement en t+1. Variables = uniquement des informations disponibles à la clôture du jour t.
- Découpage chronologique uniquement. Jamais de train_test_split aléatoire, jamais de KFold mélangé.
  Validation par TimeSeriesSplit ou walk-forward.
- Scaler, imputation, sélection de variables, hedge ratio et tests de cointégration sont ajustés sur le
  train seulement. Utiliser un Pipeline scikit-learn.
- Toujours comparer à des baselines naïves : rendement nul, moyenne historique du train.
- Une précision directionnelle au-dessus de 60 % sur des grandes capitalisations est suspecte : chercher
  une fuite avant de célébrer.
- Signaler le biais de survie et les tests multiples.
- Quand toi ou un autre agent commet une vraie erreur [...] prépare une entrée pour AI_AUDIT.md.
  N'invente jamais d'erreur ni de résultat.
```
  Plus, for this session: models and hyperparameters must be frozen and written to `results/` before the 2023-2024 test period is opened, and the test is evaluated once.
- **Constraints given:** data schema unchanged from P01; leakage boundary (features at t or earlier, every preprocessing step inside a `Pipeline`, a generic lookahead test for engineered features); evaluation against both zero and the train mean, with block-bootstrap intervals; grid-edge check on every selected hyperparameter; one reference paper to be verified before citing it.
- **What the model returned:** notebooks 03 (AutoML v0.1: engineered features, `SelectKBest`, Ridge, Lasso, LinearSVR, random forest, gradient boosting, classification version, monthly walk-forward), 04 (neural network and ensemble following Krauss, Do and Huck, 2017, relative target), 05 (monthly rolling Engle-Granger with Bonferroni), 06 (single evaluation on 2023-2024 with a cost-adjusted trading rule), and `src/models.py`, `src/walkforward.py`, `src/cointegration.py`.
- **What we kept, changed or rejected, and why:** kept the protocol. Rejected the first version of the lookahead test (A04), the first LinearSVR grid (A05) and one unsupported sentence (A06). Added a comparison with the train mean on the test period after seeing that every model beating zero did so through the positive drift of 2023-2024. The reference was checked on the publisher's record (DOI 10.1016/j.ejor.2016.10.031) before being cited.

---

### P03. Module 3: review of Step 3, independent checks and report
- **Author:** Ruben Salaun
- **Date:** 2026-11-24 (first prompt), 2026-12-06 (follow-ups)
- **Tool:** Claude
- **Decision at stake:** what module 3 adds on top of notebooks 03 to 06 without touching the test period again, and which references the report may cite.
- **Iteration:** the first prompt set standing rules for the whole module. Follow-ups on 2026-12-06 asked to clone the GitHub repository, summarise in full what the other members had done, check whether the group was on time for the deadlines, and say whether the planning and the task assignment still matched what had been agreed at the start, then to write a first draft of what this deliverable required, which the user would then review and edit (both paraphrased, exact wording not kept).
- **Prompt (verbatim excerpt, original in French):**
```text
2. Un modèle hors du programme du cours (par exemple un réseau LSTM ou un réseau de neurones simple),
   justifié par un article scientifique. Pistes à vérifier toi-même avant de les citer :
   - Krauss, Do et Huck (2017), European Journal of Operational Research [...]
   - Gu, Kelly et Xiu (2020), Review of Financial Studies, « Empirical Asset Pricing via Machine Learning » ;
   - Gatev, Goetzmann et Rouwenhorst (2006), Review of Financial Studies, « Pairs Trading ».
   Ne cite jamais un article dont tu n'as pas vérifié l'existence, les auteurs et l'année.
[...]
RÈGLES SCIENTIFIQUES (à vérifier à chaque étape)
- Jamais de découpage aléatoire. Validation par TimeSeriesSplit ou walk-forward.
- Scaler et toute normalisation (y compris pour le LSTM) ajustés sur la partie entraînement seulement.
- Un modèle ne compte que si son gain de MSE par rapport au zéro a un intervalle à 95 % qui exclut 0.
  Si un score devient très bon, cherche une fuite avant tout.
- Signaler le biais de survie (10 banques qui existent encore aujourd'hui) et les tests multiples.
FAÇON DE TRAVAILLER
- Tu proposes, je vérifie et je décide.
- Avant d'écrire une interprétation, regarde la sortie réelle du code. N'écris jamais un commentaire avant le résultat.
- N'invente aucune fonction de bibliothèque, aucun chiffre, aucune référence.
```
- **Constraints given:** no new evaluation on 2023-2024; numbers in the report copied from executed notebook outputs only; every reference checked on its DOI record before citation; seeds fixed at 42 and relative paths.
- **What the model returned:** a first plan for a new notebook with its own test evaluation (rejected, see AI_AUDIT A07); a review of notebooks 03 to 06 against their printed outputs; notebook 07 (independent recomputation of the `sector_lag*` columns, network grid extended beyond its edge on 2015-2021 only); a check of the candidate references on Crossref; a draft of the LaTeX report and its compiled PDF; drafts of AI_AUDIT A07 and A08, of the CONTRIBUTIONS row, of the jalons line and of the README lines.
- **What we kept, changed or rejected, and why:** I rejected the first plan (A07): it duplicated notebooks 03 to 06 and would have used the test period a second time. I kept notebook 07, which shows that the `sector` columns are leave-one-out and correctly timed and that the edge of the network grid is a flat plateau, so the frozen hyperparameters stayed as they were. In the draft of the report I corrected the sentences that did not match the outputs: a gap written as 3e-5 instead of 7e-5, "seven candidates" where there were six models plus the zero forecast, a vague "regional bank failures" that I replaced by the failure of Silicon Valley Bank in March 2023, and "equal weights" in the description of the Krauss et al. ensemble, which I removed because we had not checked it in the paper (Aaron later restored it with the 2016 working paper as source). Gu, Kelly and Xiu (2020) exists (DOI 10.1093/rfs/hhaa009), but the report does not use it, so it is not cited. I did not implement an LSTM, because the reference network is feed-forward and the training set has about 1,700 rows.

---

### P04. Audit of module 2 and statistical comparison of many model variants
- **Author:** Maël Paget
- **Date:** 2026-12-06 (audit), 2026-12-06 (constrained follow-up)
- **Tool:** Claude (Anthropic)
- **Decision at stake:** whether the hyperparameter selections of AutoML v0.1 (module 2) can be trusted, and how to decide that a model beats the zero forecast when 16 variants are compared on the same 251 validation days.
- **Iteration:** the first request was bare. It gave the repository archive and the two course documents with one instruction (verbatim, original in French): "Dis moi ce qui est déjà fait, ce qui doit encore être fait pour clore la semaine 3. Analyse précise en détail vérifie tout". It named no test, no assumption and no leakage rule. The model returned an inventory of the repository and several flaws, among them the grid-edge check (AI_AUDIT A09), and a Diebold-Mariano function with a Holm correction that it proposed without being asked. Its code had been tested only on synthetic data, because the real prices are not in the repository. Before using that function, we sent the constrained prompt below.
- **Prompt (verbatim, original in French):**
```text
Contexte : src/metrics.py du dépôt Cointegration-Arbitrage. Données : y = log-rendement de JPM en t+1
sur la validation 2022 (251 jours, index = date de décision t) ; prévisions de 16 variantes alignées
sur le même index ; référence = prévision nulle.
Tâche : vérifier les fonctions diebold_mariano (différentiel de pertes quadratiques, variance de
Newey-West, p-value unilatérale) et holm, ligne par ligne.
Contraintes :
- aucune donnée de 2023-2024 n'est utilisée, et aucun hyperparamètre n'est modifié à partir de ces tests ;
- hypothèses à vérifier explicitement : stationnarité du différentiel de pertes, autocorrélation
  (justifier le nombre de retards), taille d'échantillon suffisante pour l'approximation normale ;
- cas limites : prévisions identiques (différentiel nul), valeurs manquantes ;
- solution de repli si une hypothèse ne tient pas : correction de Harvey, Leybourne et Newbold (1997)
  pour petit échantillon, ou bootstrap par blocs déjà présent dans metrics.py ;
- ne donne aucun résultat chiffré : je l'exécute moi-même.
```
- **Constraints given:** data schema (forecasts indexed by decision date t, target at t+1, 251 days), leakage boundary (no test data, no tuning from these tests), assumptions to check (stationarity and autocorrelation of the loss differential, normal approximation), edge cases, fallback procedures.
- **What the model returned:** the model checked both functions line by line on simulated data, not on ours. It found the computation correct on clean inputs (statistic equal to mean(d) / sqrt(LRV/n) with a Bartlett kernel; `holm` identical to `multipletests`). It flagged robustness gaps: a missing value makes `diebold_mariano` return NaN, and `holm` then drops that test from the family without warning; there is no check of shape or index alignment; the identical-forecast check uses a tolerance on d instead of on the forecasts. On the assumptions, it noted that against a zero reference d_t = 2 y_t a_t - a_t^2, so the HAC variance is needed for heteroskedasticity and persistent forecasts rather than for an autocorrelation of returns; that 4 lags follow from n = 251 and must be fixed in advance; that for a near-constant forecast the test against zero is a bet on the sign of the 2022 drift; and that the Harvey-Leybourne-Newbold correction changes almost nothing for one-day forecasts. It returned a rewritten `metrics.py` with stricter input checks, a NaN option for `holm`, a bootstrap p-value, a Clark-West test and a diagnostics function.
- **What we kept, changed or rejected, and why:** kept the corrected `on_grid_edge`, after checking that it flags the edge values listed in A09. Kept `diebold_mariano` and `holm` unchanged: in notebook 03 the 16 forecasts are one-dimensional series on the 2022 index, no p-value is missing (16 variants tested) and no forecast is identical to zero, so none of the robustness gaps affected section 8. Changed the justification of the HAC variance in the docstring and in section 8, following the d_t = 2 y_t a_t - a_t^2 argument. Rejected the rewritten file: its five new functions were tested only on simulated data, are not needed for the reported results, and adding a bootstrap p-value or a Clark-West test after seeing the results would mean choosing the test after the fact. Rejected the HLN correction, negligible for one-day forecasts. Rejected one remark: the model called the docstring inconsistent, but its example compares the Lasso with the train mean, where the forecasts are identical, not with the zero forecast. The model also referred to statsmodels 0.15, while the project pins 0.14.2.

---

### P05. Final report: comparative results section and number check
- **Author:** Ruben Salaun
- **Date:** 2026-12-09
- **Tool:** Claude (Anthropic)
- **Decision at stake:** how to present the comparison of notebook 08 in the report, which metrics to read first, and whether every number in the final report matches a notebook output.
- **Iteration:** the prompt asked for a plan of the new section before any writing. The model proposed the plan and four choices (keep the existing `\toprule` macros instead of installing booktabs, scale the wide tables, drop the trading table that duplicated notebook 08, include the module 2 paragraph only if the file exists). We accepted the four and asked it to write.
- **Prompt (verbatim excerpt, original in French):**
```text
1. Ajouter au rapport une section « Comparative results » après « Final evaluation on 2023--2024 » : les trois tableaux avec \input{tables/...} (packages booktabs nécessaires), la figure, le texte de la section 6 du notebook 08 réécrit pour le rapport, et le paragraphe de Maël avec \input{sections/module2_comparison}. Intègre la sous-section « Number of comparisons » existante dans cette nouvelle section plutôt que de répéter. Explique pourquoi on lit MCC et balanced accuracy avant F1 et F2 : « always up » a le meilleur F2 dans les deux périodes.
2. Mettre à jour le résumé, la discussion et la conclusion pour qu'ils reprennent les trois familles de métriques et le résultat : aucun modèle ne fait mieux que la moyenne historique, après correction de Holm.
3. Vérifier chaque chiffre du rapport contre une sortie de notebook. Fais la liste des chiffres vérifiés et de ceux qui ne correspondent pas, puis corrige le rapport (jamais les notebooks des autres).
[...]
- Tu proposes, je vérifie et je décide. Chaque chiffre du rapport vient d'une sortie de notebook que tu as lue. Aucune référence non vérifiée.
- N'exécute pas les notebooks en place dans le dépôt (voir AI_AUDIT A08) : sortie dans un dossier temporaire.
```
- **Constraints given:** numbers copied only from executed outputs of notebooks 01 to 08 and from `results/`; notebooks of other members not modified; the paragraph declaring AI use kept; no em dashes, no decorative bold, headings that state the content of the section.
- **What the model returned:** section 5 "Comparative results" (three tables of notebook 08, the R² and Sharpe figure, one subsection per group of metrics, the former "Number of comparisons" merged in, and `\InputIfFileExists{sections/module2_comparison}`, replaced by `\input` once the file was on `main`); a new abstract and a new first paragraph of the discussion; a script that matched every decimal number of the report against the outputs of notebooks 01 to 08 and the files of `results/` (258 numbers, one not found: "Python 3.12", which comes from the README), then a manual check of the integers and percentages.
- **What we kept, changed or rejected, and why:** kept the structure and the order of the metrics (balanced accuracy and MCC before F1 and F2). Rejected two sentences of the first draft: one described the turnover of gradient boosting as a share of days with a position change (AI_AUDIT A10), the other named only the network and the logistic regression as sharing the F2 of "always up", while every forecast that predicts an up day on every day shares it, the train mean and Lasso included. Wrote 0.50 for the turnover of LinearSVR where section 6 of notebook 08 says 0.51 (the value in `results/comparison_risk_test.csv` is 0.505). Corrected "notebooks 01 to 07" to "01 to 08". Removed the trading table of section 4.5, which repeated rows of the new risk table, and kept its "long JPM, short peers" row in the text.

---

### P06. Defense dashboard
- **Author:** Aaron Dinguirard
- **Date:** 2026-12-11
- **Tool:** Claude (Anthropic)
- **Decision at stake:** how to show the results live during the defense without changing any number of the report.
- **Iteration:** three rounds on the look of the page (dark theme, menu, transitions, hover on the charts). The data and the computations did not change between rounds.
- **Prompt (verbatim excerpt, original in French):**
```text
Fais un dashboard pour la soutenance, avec des boutons cliquables pour montrer les résultats en direct.
Garde les données et les démos : fuite, bascule de référence, curseur de frais, choix de la métrique,
corrélation avec ou sans 2020, prix.
```
- **Constraints given:** every number shown comes from the frozen parameters in `results/` and from the code in `src/`; no new model and no new tuning; the test period used as in notebook 08.
- **What the model returned:** `docs/index.html` (one page, charts drawn in the browser) and `docs/build_data.py`, which writes `docs/data.json` from the walk-forward forecasts of notebook 08 and the 2022 leakage demo of notebook 02.
- **What we kept, changed or rejected, and why:** kept the page after checking that it gives back the numbers of the report (R² of gradient boosting against zero 1.15 %, R² of the cheating model 0.83, buy and hold wealth 1.427, best MCC 0.064). Rebuilt `docs/data.json` from a clean run of `docs/build_data.py`: the file is byte for byte the same. Rejected a first version with long sentences on every section: the page only carries numbers and short labels, the explanations are given orally.
