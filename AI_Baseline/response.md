I haven't run this script, because you asked me not to use any tools. Everything below comes only from the column list and the 20 sample rows you gave. The script prints what it drops at each step, so you can check that my guesses about the data hold for the full file.

## Decisions

### 1. Columns to drop
- **`fingerprint` would leak the answer.** It is literally `id-price` (`7299311-5800000`), so a model given it would read the price straight from it. It must be removed.
- **`id`**: a listing number tells you nothing about the car. If ids are handed out in order, a model could also pick up when a listing was posted instead of learning about the car.
- **`title`**: this is just brand + model + year, which are already separate columns.
- **`ad_date`, and `color`/`class` if mostly empty**: these are blank in all 20 sample rows. The script drops any column that is more than 90% missing. If `color` or `class` turn out to be mostly filled, they are kept as categories automatically.

### 2. Cleaning and new features
- **`km`**: text like `"42,000 KM"` becomes a number. A reading of **0 km on a car more than 1 year old** (like the 1993 Swift) almost certainly means "not entered", so it is set to missing rather than read as a brand-new car. LightGBM handles missing values natively. Readings above 1,000,000 km are treated as typos.
- **`city`**: `"Tagamo3 - New Cairo, Cairo"` is split into an **area** and a **governorate**. The governorate gives a coarse, well-populated regional signal; the area captures neighbourhood effects (New Cairo vs Sohag).
- **`brand_model`**: "Peugeot Other" and "BMW Other" are different things, so `model` only makes sense paired with its brand.
- **`km_per_year`**: this shows how hard the car was driven relative to its age. Trees can't easily build ratios like this on their own.
- **Duplicates**: scraped sites often contain the same car re-posted. Once `id` is gone, identical rows are almost certainly the same listing. If they stayed, copies could land in both the training and test sets and make the scores look better than they are.
- **Sanity filters**: prices below 30,000 EGP or above 100M EGP, and years outside 1950 to the latest year, are dropped as data-entry errors. The script prints how many rows each filter removes.
- **Rare categories** (fewer than 5 training rows) are merged into `__rare__`, using counts from the training set only. This stops the model memorising one-off models, and new models in the test set fall back to the same bucket. `brand` still carries information for those cars.

### 3. Target: predict log(price)
Prices in your sample range from 90k to 5.8M EGP, a 65× spread. Price differences scale with the car: being 50k EGP off matters a lot on a Lanos and very little on a Cayenne. Training on `log1p(price)` lets the model treat errors as percentages, which matches how car prices behave. It also matches MAPE, and stops a handful of luxury cars from dominating the training. Predictions are converted back to EGP before scoring.

### 4. Model: LightGBM with its built-in category handling
- Price depends on interactions: how fast a car loses value depends on the brand, and mileage matters more on newer cars. Gradient-boosted trees learn these patterns without you having to specify them.
- `brand_model` has hundreds of values. One-hot encoding would create a huge, mostly-empty table. LightGBM's built-in category handling groups the values sensibly, and the `cat_smooth` setting stops rare values from overfitting.
- It is fast enough on about 15k rows to try many settings with cross-validation.

### 5. Tuning
- `RandomizedSearchCV` tries 40 setting combinations with 5-fold cross-validation, **on the training set only**.
- It scores by mean absolute error on the log scale, which is roughly the average percentage error.
- It also tests the loss function itself: L2, L1 and Huber. L1 and Huber are more robust to the odd mispriced listing, which is common on classifieds sites.

### 6. Evaluation
- 20% of the data is held out and never touched during tuning.
- The script prints MAE, RMSE, R² and MAPE in EGP.
- It also prints a **simple baseline** to put the model's scores in context: the median price for the same brand + model + year.

## Script

```python
"""
Used-car price prediction for Hatla2ee listings (used_cars.csv).
Requires: pandas, numpy, scikit-learn, scipy, lightgbm
    pip install pandas numpy scikit-learn scipy lightgbm
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)

RANDOM_STATE = 42
CSV_PATH = "used_cars.csv"

# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")

# ----------------------------------------------------------------------------
# 2. Drop leaking / redundant / empty columns
# ----------------------------------------------------------------------------
# fingerprint = "<id>-<price>"  -> contains the target. MUST go.
# id         -> an identifier, not a car property
# title      -> brand + model + year, already present
# ad_date    -> empty in the sample; scrape-time info, not a car property
df = df.drop(columns=["id", "fingerprint", "title", "ad_date"], errors="ignore")

missing_share = df.isna().mean()
sparse_cols = [c for c in df.columns if c != "price" and missing_share[c] > 0.90]
if sparse_cols:
    print(f"Dropping mostly-empty columns (>90% missing): {sparse_cols}")
    df = df.drop(columns=sparse_cols)

# ----------------------------------------------------------------------------
# 3. Parse and clean
# ----------------------------------------------------------------------------
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["km"] = pd.to_numeric(
    df["km"].astype(str).str.replace(r"[^\d]", "", regex=True), errors="coerce"
)
df["transmission"] = pd.to_numeric(df["transmission"], errors="coerce")

REF_YEAR = int(df["year"].max())  # proxy for "now" since ad_date is empty
print(f"Reference year (newest model year in data): {REF_YEAR}")

n0 = len(df)
df = df[df["price"].notna()]
df = df[(df["price"] >= 30_000) & (df["price"] <= 100_000_000)]
df = df[df["year"].isna() | df["year"].between(1950, REF_YEAR + 1)]
print(f"Removed {n0 - len(df):,} rows with missing/implausible price or year")

# 0 km on a car older than ~1 year means "not filled in", not "brand new"
zero_km_old = (df["km"] == 0) & (df["year"] < REF_YEAR - 1)
df.loc[zero_km_old, "km"] = np.nan
df.loc[df["km"] > 1_000_000, "km"] = np.nan
print(f"Set {int(zero_km_old.sum()):,} suspicious 0-km readings to missing")

# ----------------------------------------------------------------------------
# 4. Feature engineering
# ----------------------------------------------------------------------------
# "Tagamo3 - New Cairo, Cairo" -> area="Tagamo3 - New Cairo", governorate="Cairo"
# "Sohag"                      -> area="Sohag",               governorate="Sohag"
city = df["city"].fillna("Unknown").astype(str)
parts = city.str.rsplit(",", n=1)
df["governorate"] = parts.str[-1].str.strip()
df["area"] = parts.str[0].str.strip()
df = df.drop(columns=["city"])

# Model names only make sense together with the brand ("Other" especially)
df["brand"] = df["brand"].fillna("Unknown").astype(str).str.strip()
df["model"] = df["model"].fillna("Unknown").astype(str).str.strip()
df["brand_model"] = df["brand"] + " | " + df["model"]
df = df.drop(columns=["model"])

# Usage intensity
df["km_per_year"] = df["km"] / (REF_YEAR - df["year"] + 1).clip(lower=1)

# Re-posted listings: identical in every remaining field -> same car
n0 = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n0 - len(df):,} duplicate listings -> {len(df):,} rows remain")

# ----------------------------------------------------------------------------
# 5. Feature lists, target, split
# ----------------------------------------------------------------------------
NUM_COLS = ["year", "km", "km_per_year", "transmission"]
CAT_COLS = ["brand", "brand_model", "fuel", "governorate", "area"]
CAT_COLS += [c for c in ["color", "class"] if c in df.columns]  # if populated

for c in CAT_COLS:
    df[c] = df[c].fillna("Unknown").astype(str).str.strip()

X = df[NUM_COLS + CAT_COLS].copy()
y = df["price"].astype(float)
y_log = np.log1p(y)  # train on log-price (multiplicative errors, skewed target)

X_train, X_test, y_train_log, y_test_log = train_test_split(
    X, y_log, test_size=0.20, random_state=RANDOM_STATE
)
y_test = np.expm1(y_test_log)
print(f"Train: {len(X_train):,}  Test: {len(X_test):,}")

# Collapse rare categories using TRAIN counts only, then fix category sets
MIN_COUNT = 5
for c in CAT_COLS:
    counts = X_train[c].value_counts()
    keep = counts[counts >= MIN_COUNT].index.tolist()
    if "__rare__" not in keep:
        keep.append("__rare__")
    X_train[c] = X_train[c].where(X_train[c].isin(keep), "__rare__")
    X_test[c] = X_test[c].where(X_test[c].isin(keep), "__rare__")
    X_train[c] = pd.Categorical(X_train[c], categories=keep)
    X_test[c] = pd.Categorical(X_test[c], categories=keep)
    print(f"  {c:12s}: {len(keep):4d} levels kept")

# ----------------------------------------------------------------------------
# 6. Metrics helper + simple baseline
# ----------------------------------------------------------------------------
def report(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    print(f"\n=== {name} ===")
    print(f"MAE  : {mae:,.0f} EGP")
    print(f"RMSE : {rmse:,.0f} EGP")
    print(f"R²   : {r2:.4f}")
    print(f"MAPE : {mape:.2f}%")

def baseline_predict(Xtr, ytr_log, Xte):
    """Median log-price of same brand_model+year -> brand_model -> global."""
    t = pd.DataFrame({"bm": Xtr["brand_model"].astype(str).values,
                      "year": Xtr["year"].values, "y": ytr_log.values})
    by_bm_year = t.groupby(["bm", "year"])["y"].median()
    by_bm = t.groupby("bm")["y"].median()
    glob = t["y"].median()
    preds = []
    for bm, yr in zip(Xte["brand_model"].astype(str), Xte["year"]):
        if (bm, yr) in by_bm_year.index:
            preds.append(by_bm_year[(bm, yr)])
        else:
            preds.append(by_bm.get(bm, glob))
    return np.expm1(np.array(preds))

report("Baseline: median price of same brand+model+year",
       y_test, baseline_predict(X_train, y_train_log, X_test))

# ----------------------------------------------------------------------------
# 7. LightGBM + randomized hyperparameter search (CV on train only)
# ----------------------------------------------------------------------------
base_model = lgb.LGBMRegressor(
    random_state=RANDOM_STATE,
    subsample_freq=1,
    n_jobs=1,          # parallelism handled by the search
    verbose=-1,
)

param_dist = {
    "objective":         ["regression", "regression_l1", "huber"],
    "n_estimators":      randint(300, 2500),
    "learning_rate":     loguniform(0.01, 0.1),
    "num_leaves":        randint(15, 128),
    "max_depth":         [-1, 6, 8, 10, 12],
    "min_child_samples": randint(5, 60),
    "subsample":         uniform(0.6, 0.4),
    "colsample_bytree":  uniform(0.5, 0.5),
    "reg_alpha":         loguniform(1e-3, 5),
    "reg_lambda":        loguniform(1e-3, 20),
    "cat_smooth":        uniform(1, 50),
    "min_data_per_group": randint(5, 100),
}

search = RandomizedSearchCV(
    base_model,
    param_distributions=param_dist,
    n_iter=40,
    scoring="neg_mean_absolute_error",   # on log scale ≈ relative error
    cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    refit=True,
)
search.fit(X_train, y_train_log)

print("\nBest CV MAE (log scale): {:.4f}  (~{:.1f}% typical error)".format(
    -search.best_score_, (np.exp(-search.best_score_) - 1) * 100))
print("Best params:")
for k, v in sorted(search.best_params_.items()):
    print(f"  {k}: {v}")

best_model = search.best_estimator_

# ----------------------------------------------------------------------------
# 8. Held-out evaluation
# ----------------------------------------------------------------------------
pred_test = np.expm1(best_model.predict(X_test))
report("Tuned LightGBM (held-out 20%)", y_test, pred_test)

# Per-segment sanity check: relative error by price band
bands = pd.qcut(y_test, q=5)
seg = pd.DataFrame({"band": bands,
                    "ape": np.abs(pred_test - y_test) / y_test * 100})
print("\nMAPE by price quintile:")
print(seg.groupby("band", observed=True)["ape"].mean().round(2).to_string())

# Feature importance (gain)
imp = pd.Series(
    best_model.booster_.feature_importance(importance_type="gain"),
    index=best_model.booster_.feature_name(),
).sort_values(ascending=False)
print("\nFeature importance (gain, normalised):")
print((imp / imp.sum()).round(4).to_string())
```

## Reading the results and next steps
- **Compare against the baseline.** The model is only adding value to the extent it beats "median price of the same car and year". The remaining gain comes from mileage, transmission, location, and smoother estimates for rare models.
- **MAPE by price band** shows whether a good overall number hides weak spots, typically very cheap old cars or rare luxury models.
- **Down-payment listings.** Some Egyptian listings advertise a down payment instead of the full price, which shows up as a new car priced far too low. If the per-band errors show a cluster of big misses on cheap-looking new cars, filter rows whose price is far below the median for their brand, model and year, using the training set only.
- **Averages from log predictions.** Converting a log-scale prediction back gives roughly the median price, not the mean. That is right for MAPE and MAE. If you need unbiased totals (summing many cars), multiply the predictions by a correction factor estimated on the training data.
- **For production**, retrain on all the data with the best settings found, apply the same cleaning to new listings, and keep the rare-category handling.
