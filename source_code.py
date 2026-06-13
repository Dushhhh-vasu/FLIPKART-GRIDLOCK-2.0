# %%


import sys
!{sys.executable} -m pip install lightgbm catboost geohash2

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import geohash2  # pip install geohash2
import warnings
warnings.filterwarnings("ignore")

# %%
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")
 
print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")
print("\nMissing values:\n", train.isnull().sum())

# %%
# ── FEATURE ENGINEERING ──────────────────────────────────────────

# Fix timestamp to minutes for proper sorting
def ts_to_minutes(ts):
    h, m = str(ts).split(":")
    return int(h) * 60 + int(m)

train["minutes"] = train["timestamp"].apply(ts_to_minutes)
test["minutes"]  = test["timestamp"].apply(ts_to_minutes)

# Sort so lags make sense
train = train.sort_values(["geohash", "day", "minutes"]).reset_index(drop=True)

# 1. Lag feature — demand at same geohash, previous day, same time
lag_map = train.groupby(["geohash", "minutes"])["demand"].mean()  # mean across days as proxy
train["demand_lag_sametime"] = train.set_index(["geohash", "minutes"]).index.map(lag_map)
test["demand_lag_sametime"]  = test.set_index(["geohash", "minutes"]).index.map(lag_map)

# 2. Geohash mean demand (how busy is this location overall)
geo_mean = train.groupby("geohash")["demand"].mean()
train["geo_mean_demand"] = train["geohash"].map(geo_mean)
test["geo_mean_demand"]  = test["geohash"].map(geo_mean)

# 3. Hour-level mean demand (how busy is this hour overall)
train["minutes_mean_demand"] = train["minutes"].map(train.groupby("minutes")["demand"].mean())
test["minutes_mean_demand"]  = test["minutes"].map(train.groupby("minutes")["demand"].mean())

# 4. Is peak hour (7-10am, 5-8pm)
def is_peak(mins):
    h = mins // 60
    return 1 if (7 <= h <= 10) or (17 <= h <= 20) else 0

train["is_peak"] = train["minutes"].apply(is_peak)
test["is_peak"]  = test["minutes"].apply(is_peak)

# 5. Is night (10pm - 6am)
def is_night(mins):
    h = mins // 60
    return 1 if (h >= 22 or h <= 6) else 0

train["is_night"] = train["minutes"].apply(is_night)
test["is_night"]  = test["minutes"].apply(is_night)

# %%
# ── FIT ENCODERS ON COMBINED TRAIN+TEST ──────────────────────
cat_cols = ["RoadType", "Weather", "LargeVehicles", "Landmarks"]
encoders = {}
for col in cat_cols:
    enc = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).fillna("Unknown").astype(str)
    enc.fit(combined)
    encoders[col] = enc

# ── PREPROCESS FUNCTION ───────────────────────────────────────
def preprocess(df):
    df = df.copy()

    def decode_geohash(gh):
        try:
            lat, lon, _, _ = geohash2.decode_exactly(gh)
            return pd.Series([lat, lon])
        except:
            return pd.Series([np.nan, np.nan])

    df[["lat", "lon"]] = df["geohash"].apply(decode_geohash)

    df["hour"]           = df["minutes"] // 60
    df["minute_of_hour"] = df["minutes"] % 60
    df["hour_sin"]       = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]       = np.cos(2 * np.pi * df["hour"] / 24)
    df["day_sin"]        = np.sin(2 * np.pi * df["day"] / 7)
    df["day_cos"]        = np.cos(2 * np.pi * df["day"] / 7)

    df["Temperature"] = df.groupby("Weather")["Temperature"].transform(
        lambda x: x.fillna(x.median())
    )
    df["Temperature"] = df["Temperature"].fillna(df["Temperature"].median())

    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")

    # ← uses shared encoders now, not separate ones
    for col in cat_cols:
        df[col + "_enc"] = encoders[col].transform(df[col].astype(str))

    df["demand_lag_sametime"] = df["demand_lag_sametime"].fillna(df["geo_mean_demand"])
    df["minutes_mean_demand"] = df["minutes_mean_demand"].fillna(df["minutes_mean_demand"].median())
    df["geo_mean_demand"]     = df["geo_mean_demand"].fillna(df["geo_mean_demand"].median())

    df = df.drop(columns=["geohash", "timestamp"] + cat_cols)

    return df

# %%
train_proc = preprocess(train)
test_proc  = preprocess(test)

# %%
TARGET = "demand"
DROP_COLS = [TARGET]  # add "Index" if it's a column
 
feature_cols = [c for c in train_proc.columns if c not in DROP_COLS and c != "Index"]
 
X = train_proc[feature_cols].values
y = train_proc[TARGET].values
X_test = test_proc[feature_cols].values
 
print(f"\nFeatures used ({len(feature_cols)}): {feature_cols}")

# %%
# Fill any remaining NaNs
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
X       = imputer.fit_transform(X)
X_test  = imputer.transform(X_test)  # transform only, not fit_transform

# %%
N_FOLDS = 5
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
 
# Storage for OOF (out-of-fold) predictions and test predictions
oof_xgb  = np.zeros(len(X))
oof_lgb  = np.zeros(len(X))
oof_cat  = np.zeros(len(X))
oof_rf   = np.zeros(len(X))
oof_et   = np.zeros(len(X))
 
test_xgb = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_cat = np.zeros(len(X_test))
test_rf  = np.zeros(len(X_test))
test_et  = np.zeros(len(X_test))


# %%
def get_xgb():
    return xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=50,
        eval_metric="rmse",
        verbosity=0,
    )

# %%
def get_lgb():
    return lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

# %%
def get_cat(cat_feature_indices=None):
    return CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3,
        random_seed=42,
        eval_metric="RMSE",
        early_stopping_rounds=50,
        verbose=0
    )

# %%
def get_rf():
    return RandomForestRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )


# %%
def get_et():
    return ExtraTreesRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )


# %%
cat_feature_names = ["RoadType_enc", "Weather_enc", "LargeVehicles_enc", "Landmarks_enc"]
cat_feature_indices = [feature_cols.index(c) for c in cat_feature_names if c in feature_cols]
 
print("\n" + "="*50)
print("Training base models with 5-Fold CV")
print("="*50)

# %%
for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
    print(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
 
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
 
    # --- XGBoost ---
    m_xgb = get_xgb()
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx]  = m_xgb.predict(X_val)
    test_xgb         += m_xgb.predict(X_test) / N_FOLDS
    print(f"  XGB  RMSE: {np.sqrt(mean_squared_error(y_val, oof_xgb[val_idx])):.5f}")
 
    # --- LightGBM ---
    m_lgb = get_lgb()
    m_lgb.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(-1)])
    oof_lgb[val_idx]  = m_lgb.predict(X_val)
    test_lgb         += m_lgb.predict(X_test) / N_FOLDS
    print(f"  LGB  RMSE: {np.sqrt(mean_squared_error(y_val, oof_lgb[val_idx])):.5f}")
 
    # --- CatBoost ---
    m_cat = get_cat()
    m_cat.fit(X_tr, y_tr,
              eval_set=(X_val, y_val),
              use_best_model=True)
    oof_cat[val_idx]  = m_cat.predict(X_val)
    test_cat         += m_cat.predict(X_test) / N_FOLDS
    print(f"  CAT  RMSE: {np.sqrt(mean_squared_error(y_val, oof_cat[val_idx])):.5f}")
 
    # --- Random Forest ---
    m_rf = get_rf()
    m_rf.fit(X_tr, y_tr)
    oof_rf[val_idx]   = m_rf.predict(X_val)
    test_rf          += m_rf.predict(X_test) / N_FOLDS
    print(f"  RF   RMSE: {np.sqrt(mean_squared_error(y_val, oof_rf[val_idx])):.5f}")
 
    # --- Extra Trees ---
    m_et = get_et()
    m_et.fit(X_tr, y_tr)
    oof_et[val_idx]   = m_et.predict(X_val)
    test_et          += m_et.predict(X_test) / N_FOLDS
    print(f"  ET   RMSE: {np.sqrt(mean_squared_error(y_val, oof_et[val_idx])):.5f}")
 

# %%
print("\n" + "="*50)
print("Overall OOF RMSE per model")
print("="*50)
models_oof = {
    "XGBoost":      oof_xgb,
    "LightGBM":     oof_lgb,
    "CatBoost":     oof_cat,
    "RandomForest": oof_rf,
    "ExtraTrees":   oof_et,
}
for name, oof in models_oof.items():
    rmse = np.sqrt(mean_squared_error(y, oof))
    mae  = mean_absolute_error(y, oof)
    print(f"  {name:<15} RMSE: {rmse:.5f}  MAE: {mae:.5f}")
 

# %%
print("\n" + "="*50)
print("Stacking with Ridge meta-model")
print("="*50)
 
oof_stack = np.column_stack([oof_xgb, oof_lgb, oof_cat, oof_rf, oof_et])
test_stack = np.column_stack([test_xgb, test_lgb, test_cat, test_rf, test_et])
 
meta = Ridge(alpha=1.0)
meta.fit(oof_stack, y)
 
oof_meta = meta.predict(oof_stack)
test_meta = meta.predict(test_stack)
 
rmse_meta = np.sqrt(mean_squared_error(y, oof_meta))
mae_meta  = mean_absolute_error(y, oof_meta)
print(f"  Stacked RMSE: {rmse_meta:.5f}  MAE: {mae_meta:.5f}")
print(f"  Meta weights: {dict(zip(['XGB','LGB','CAT','RF','ET'], meta.coef_.round(3)))}")

# %%
oof_avg  = (oof_xgb + oof_lgb + oof_cat + oof_rf + oof_et) / 5
test_avg = (test_xgb + test_lgb + test_cat + test_rf + test_et) / 5
rmse_avg = np.sqrt(mean_squared_error(y, oof_avg))
print(f"\n  Simple avg RMSE: {rmse_avg:.5f}")
 
# Pick the better one
if rmse_meta <= rmse_avg:
    final_test_preds = test_meta
    print("  → Using STACKED predictions")
else:
    final_test_preds = test_avg
    print("  → Using SIMPLE AVERAGE predictions")
 
# Clip to valid range (demand is 0-1)
final_test_preds = np.clip(final_test_preds, 0, 1)

# %%
submission = pd.DataFrame({
    "Index":  test["Index"] if "Index" in test.columns else range(len(test)),
    "demand": final_test_preds,
})
submission.to_csv("submission.csv", index=False)
print("\nSubmission saved → submission.csv")
print(submission.head(10))

# %%
import pandas as pd
sub = pd.read_csv("submission.csv")
test = pd.read_csv("test.csv")
print(len(sub), len(test))  # these must be equal

# %%
print(f"Final OOF RMSE: {np.sqrt(mean_squared_error(y, oof_meta)):.5f}")

# %%



