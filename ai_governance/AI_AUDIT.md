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
