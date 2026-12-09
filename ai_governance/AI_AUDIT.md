# AI audit: errors caught and corrected

At least 4 substantive errors found in AI outputs (at least one per student). Only real errors observed in this project are listed.

---

### A01. Interpretation written before the result, contradicted by the data
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-24
- **Tool and prompt:** Claude, PROMPT_LOG P01
- **Error:** in `01_data_exploration.ipynb`, the markdown cells were drafted before the code ran. They stated that the lag-1 correlation between peer returns and JPM's next return was "close to zero", that excess kurtosis was "driven by March 2020", and that the cointegration spread drifted "after 2021".
- **Why it is wrong:** the executed outputs showed lag-1 correlations between -0.09 and -0.16 on 2015-2021, which is not close to zero. The spread z-score stayed between -1.9 and 2.9 in 2022 and only moved to 5 to 9 from 2023. The kurtosis claim had not been checked.
- **How we detected it:** by reading every printed table against the text before accepting the notebook.
- **Fix:** added a robustness table (Pearson with and without 2020, Pearson on 2015-2019, Spearman). The negative correlation comes from 2020: without that year it lies between -0.03 and +0.03. Kurtosis falls from 10-17 to about 2-4 without 2020. The spread text now gives the yearly z-score range. This changed the modelling plan: we added a model trained without 2020 to test whether the baseline depends on that year.
- **Before:**
```text
It is close to zero and mostly negative for every bank.
```
- **After:**
```python
robust = pd.DataFrame({
    "pearson_2015_2021": lag1_corr(train),
    "pearson_without_2020": lag1_corr(train[train.index.year != 2020]),
    "pearson_2015_2019": lag1_corr(train.loc[:"2019"]),
    "spearman_2015_2021": lag1_corr(train, "spearman"),
})
```
- **Impact on results:** the "reversal" signal that a model would learn from 2015-2021 is identified as a 2020 effect. In notebook 02, OLS built on it is significantly worse than predicting zero in 2022 (MSE gain interval [-35.9, -6.5] x 1e-6).

### A02. Ridge penalty selected at the edge of the search grid
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-24
- **Tool and prompt:** Claude, PROMPT_LOG P01
- **Error:** the grid for Ridge was `np.logspace(-1, 5, 25)`. For the model trained without 2020, `GridSearchCV` returned alpha = 1e5, the largest value tested.
- **Why it is wrong:** an optimum on the boundary of the grid is not an optimum. The true best alpha may be larger, and the reported model was an artefact of where the grid stopped.
- **How we detected it:** compared `best_params_` with the grid limits after the run.
- **Fix:** extended the grid to `np.logspace(-1, 8, 37)`. Cross-validation then picks 1e8, again the edge. With that much shrinkage the model is a constant, so we report this as a finding: without 2020, the 33 lagged features add nothing measurable on 2015-2021.
- **Before:**
```python
alphas = np.logspace(-1, 5, 25)
```
- **After:**
```python
alphas = np.logspace(-1, 8, 37)
```
- **Impact on results:** ridge_no2020 R² against zero on 2022 moved from -0.46% to -0.49%. The conclusion changed from "Ridge with a strong penalty" to "no usable linear signal without 2020".

### A03. Setup instructions claimed data was ignored by Git when it was not
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-24
- **Tool and prompt:** Claude and Qwen, initial repository setup on 2026-11-19
- **Error:** `agent.md` stated that `data/` only contains `.gitkeep` and that data files are ignored. The `.gitignore` (standard Python template) had no rule for `data/`.
- **Why it is wrong:** running the download script and then `git add .` would have committed `prices.csv` (about 0.5 MB) and any later data file, against the project rule not to version raw data.
- **How we detected it:** searched `.gitignore` for `data` before the first download.
- **Fix:** added `data/*` and `!data/.gitkeep` to `.gitignore`. The data is rebuilt with `src/download_data.py`, which records the download date and yfinance version.
- **Before:**
```text
(no rule for data/ in .gitignore)
```
- **After:**
```text
data/*
!data/.gitkeep
```
- **Impact on results:** none on metrics. Prevents raw data from entering the repository.

### A04. Lookahead test that could not detect a t+1 leak
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-29
- **Tool and prompt:** Claude, PROMPT_LOG P02
- **Error:** to check the engineered features (rolling momentum, volatility, dispersion), the AI wrote a generic test: rebuild the features with the data cut at day d, and compare the row of day d. To keep the target of day d, the cut was placed at d+1.
- **Why it is wrong:** keeping day d+1 in the truncated data means a feature equal to the return of d+1, the most common leak in this project, is identical in both versions. The test passes on exactly the error it was written to catch.
- **How we detected it:** we planted a leaky column (JPM return of t+1) and ran the test on it. It printed "LEAK NOT CAUGHT".
- **Fix:** instead of cutting the data, every return after day d is replaced by random noise before rebuilding. A row of day d that changes used information from after d. The planted leak is now rejected on the first sampled date.
- **Before:**
```python
nxt = returns.index[returns.index.get_loc(d) + 1]
X_cut, _ = builder(returns.loc[:nxt])
```
- **After:**
```python
noisy = returns.copy()
after = noisy.index > d
noisy.loc[after] = rng.normal(0, 0.02, size=(after.sum(), noisy.shape[1]))
X_noisy, _ = builder(noisy)
```
- **Impact on results:** none on the reported metrics (the real features were clean), but notebooks 03 to 06 now rely on a test that has been shown to catch a t+1 leak.

### A05. LinearSVR tolerance expressed in the wrong unit
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-29
- **Tool and prompt:** Claude, PROMPT_LOG P02
- **Error:** the AutoML grid for LinearSVR used `epsilon` in [0, 0.005, 0.01] and `C` in [1e-5, 10], with the raw daily log-return as target.
- **Why it is wrong:** epsilon is the width of the band where errors are ignored, in the unit of the target. The daily standard deviation of JPM is about 0.018, so epsilon = 0.01 told the model to ignore errors up to half a standard deviation. The search also picked C = 1e-5, the edge of the grid, and liblinear printed "failed to converge" in every fold.
- **How we detected it:** convergence warnings in the notebook output, and the `params_on_grid_edge` column added after A02.
- **Fix:** standardise the target with `TransformedTargetRegressor`, so that epsilon is expressed in standard deviations, use epsilon in [0, 0.25, 0.5, 1, 2] and C in [1e-6, 1], and raise `max_iter`.
- **Before:**
```python
Pipeline([("scale", StandardScaler()), ("model", LinearSVR(max_iter=20000))])
{"model__C": np.logspace(-5, 1, 7), "model__epsilon": [0.0, 0.005, 0.01]}
```
- **After:**
```python
TransformedTargetRegressor(regressor=Pipeline([("scale", StandardScaler()),
                           ("model", LinearSVR(max_iter=100000))]), transformer=StandardScaler())
{"regressor__model__C": np.logspace(-6, 0, 7), "regressor__model__epsilon": [0.0, 0.25, 0.5, 1.0, 2.0]}
```
- **Impact on results:** no more convergence warnings. Walk-forward LinearSVR on 2022 went from significantly worse than zero (MSE-gain interval [-14.00, -1.54] x 1e-6) to not distinguishable from zero ([-10.50, 0.32]). The selected C (1e-4) is no longer on the edge.

### A06. Directional accuracy credited to a constant forecast
- **Author:** Aaron Dinguirard
- **Date:** 2026-11-29
- **Tool and prompt:** Claude, PROMPT_LOG P02
- **Error:** in notebook 05, the AI wrote that the 53.8% directional accuracy of the cointegration forecast on 2022 "is explained by that constant" (the positive intercept), before printing the numbers that would support it.
- **Why it is wrong:** the printed shares showed the forecast is positive on 82% of days, not always, and that an always-positive forecast scores 52.2%. The constant explains most of the score, not all of it.
- **How we detected it:** added a cell printing the share of positive forecasts and of positive spread returns, and compared it with the text.
- **Fix:** the text now gives both numbers and the difference (about 4 days out of 251, binomial p = 0.13). The same check was then applied in notebooks 04 and 06, where the relative models do predict a positive value every day and their score equals the share of days JPM beat its peers (52.6% in 2022, 55.7% in 2023-2024).
- **Before:**
```text
Its 53.8% directional accuracy (binomial p = 0.13) is explained by that constant.
```
- **After:**
```text
It predicts a positive spread return on 82% of days. A forecast that is always positive would have
scored 52.2% in 2022 [...]. The model scores 53.8%, about 4 more correct days out of 251, which is
not significant (binomial p = 0.13).
```
- **Impact on results:** none on metrics. Prevents an unsupported claim in the report.

### A07. Plan built on a stale local clone, with a second look at the test period
- **Author:** Ruben Salaun
- **Date:** 2026-12-06
- **Tool and prompt:** Claude, PROMPT_LOG P03
- **Error:** the AI read the repository from a clone made at commit 82e4273 and never fetched the remote. It told the user that notebooks 03 and later, the neural network and the second module's models did not exist yet, and proposed a new `notebooks/04_advanced.ipynb` ending with a single evaluation on 2023-2024.
- **Why it is wrong:** `origin/main` already held commit 689f2ed (2026-11-29) with notebooks 03 to 06, including the final test. The proposed notebook would have duplicated that work and evaluated the frozen models on 2023-2024 a second time. Looking at the test period again after seeing its results is a form of test-set tuning, even when no hyperparameter is changed.
- **How we detected it:** the user asked to clone the repository and summarise what the other members had done. `git fetch` reported `behind 1`, and `git log origin/main` showed the commit.
- **Fix:** fast-forwarded the clone, dropped the plan, and replaced it by a review of the existing notebooks against their printed outputs. The test period is not evaluated again. The report quotes the outputs of notebook 06 only.
- **Before:**
```powershell
git clone https://github.com/Aaronwwwv/Cointegration-Arbitrage.git   # then work, no fetch
```
- **After:**
```powershell
git fetch --all
git status -sb            # "## main...origin/main [behind 1]"
git pull --ff-only
```
- **Impact on results:** none on metrics. It prevented a duplicated notebook and a second use of the test set.

### A08. Notebook execution overwrote versioned figures
- **Author:** Ruben Salaun
- **Date:** 2026-11-24
- **Tool and prompt:** Claude, PROMPT_LOG P03
- **Error:** to check that notebooks 01 and 02 run, the AI executed them in place with `jupyter nbconvert --execute`. Each notebook saves its figures with `plt.savefig` into `report/figures/`.
- **Why it is wrong:** six tracked PNG files were regenerated. A figure that changes silently between the report and the repository breaks the rule that every number and figure in the report comes from a recorded notebook output.
- **How we detected it:** `git status` listed six modified files in `report/figures/` after the run.
- **Fix:** restored them with `git checkout -- report/figures`, then ran notebooks only with an output directory outside the repository and compared `git status` afterwards.
- **Before:**
```powershell
jupyter nbconvert --to notebook --execute notebooks/01_data_exploration.ipynb --inplace
```
- **After:**
```powershell
jupyter nbconvert --to notebook --execute notebooks/01_data_exploration.ipynb --output-dir $env:TEMP\nbcheck
git status --short        # must stay empty
```
- **Impact on results:** none. The figures were restored before any commit.

### A09. Grid-edge check that skipped every grid of two values
- **Author:** Maël Paget
- **Date:** 2026-12-07
- **Tool and prompt:** Claude, PROMPT_LOG P02 (the function was written in the Step 3 session). Flaw found during the audit of PROMPT_LOG P04.
- **Error:** `on_grid_edge` in `src/walkforward.py`, written after A02 to flag hyperparameters selected at the edge of their grid, only checked grids with more than two values and only fully numeric grids. Every tree hyperparameter has a grid of two values, and the `select__k` grid contains `"all"`, so none of them was ever checked.
- **Why it is wrong:** the check reported no edge where there were several, and the notebooks relied on it. Notebook 03 stated that the search included "a check that no selected value sits on the edge of its grid", and notebook 04 printed `edge: []` for gradient boosting on the relative target. In fact, with the stored selections:
  - gradient boosting (raw target): learning_rate 0.01, max_depth 3, max_iter 100 and min_samples_leaf 200 are all edge values;
  - gradient boosting (relative target): learning_rate 0.01, max_depth 2, max_iter 100 and min_samples_leaf 200 are all edge values;
  - gradient boosting (classification): learning_rate 0.01, max_depth 3, max_iter 100 and min_samples_leaf 50 are all edge values;
  - random forest: max_features 0.6 and min_samples_leaf 200;
  - Lasso: select__k 5, the smallest k tried.
- **How we detected it:** the repository audit of PROMPT_LOG P04 pointed at the condition `len(values) > 2`. We confirmed it ourselves: applied to the stored selections of gradient boosting and random forest, the function returned an empty list, although the selected values are the limits of their grids.
- **Fix:** the check now covers grids of two values and the numeric part of mixed grids (for `select__k`, only the lower edge is flagged, since `"all"` is above every numeric k). Section 7 of notebook 03 compares the old and the corrected check on every stored selection, then re-runs Lasso, random forest, gradient boosting and the logistic regression with grids extended on the side of the edge. The new selections are saved in `results/selected_params_03_v2.json`. The 2023-2024 test was evaluated once with the first selections and is not reopened.
- **Before:**
```python
if len(values) > 2 and all(isinstance(x, (int, float)) for x in values):
    if v in (min(values), max(values)):
        edges.append(k)
```
- **After:**
```python
nums = [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)]
if len(nums) < 2 or not isinstance(v, (int, float)) or isinstance(v, bool):
    continue
has_extra = len(nums) < len(values)
if v == min(nums) or (v == max(nums) and not has_extra):
    edges.append(k)
```
- **Impact on results:** the extended searches select edge values again, mostly on the side of more regularisation (Lasso k = 2, with both coefficients set to 0; random forest depth 2, 30% of features, leaves of 500 days; gradient boosting stumps with learning rate 0.005 and leaves of 500 days, but 300 iterations, the largest value tried), so the forecasts move closer to a constant. R² against zero on 2022: random forest -1.56% to -0.64% (single fit) and -1.25% to -0.67% (walk-forward), gradient boosting -1.38% to -0.81% and -1.33% to -0.89%, Lasso unchanged at -0.39%. No MSE-gain interval excludes 0, and the Diebold-Mariano test with Holm correction rejects nothing (smallest one-sided p-value 0.766). The conclusion "no model beats the zero forecast on 2022" holds. The 2023-2024 test was not reopened.

### A10. Turnover read as a share of days with a position change
- **Author:** Ruben Salaun
- **Date:** 2026-12-09
- **Tool and prompt:** Claude, PROMPT_LOG P05
- **Error:** in the first draft of the trading paragraph, the model wrote that gradient boosting "changes position on 0.54 days in one on average", reading the column `avg_daily_turnover` of notebook 08 as the share of days on which the position changes.
- **Why it is wrong:** `strategy_stats` in `src/metrics.py` defines the turnover as the mean of the absolute change of position, `np.abs(np.diff(np.concatenate([[0.0], position])))`. A switch from +1 to -1 counts as 2, so a turnover of 0.545 means a switch on about 27% of days, half of what the sentence said. The same reading would have doubled the trading frequency of every rule in the comparison.
- **How we detected it:** on rereading the draft, the sentence did not match the cost formula of the same function (`turnover * legs * cost_bps`), which charges 5 bp per unit of position change. We read the definition in `src/metrics.py`.
- **Fix:** the sentence now gives the turnover as a number, and the report states its definition next to the cost.
- **Before:**
```latex
Gradient boosting changes position on 0.54 days in one on average and loses part of the return to costs (Sharpe 0.90).
```
- **After:**
```latex
Turnover is the average absolute change of position per day, so a switch from long to short counts as 2.
[...] Gradient boosting has an average daily turnover of 0.54 and loses part of the return to costs (Sharpe 0.90).
```
- **Impact on results:** none on the metrics. It prevents a wrong description of how often the rules trade.
