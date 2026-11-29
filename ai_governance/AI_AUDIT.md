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
