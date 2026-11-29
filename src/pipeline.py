"""End-to-end script version of the capstone workflow (acquire -> clean -> validate -> features -> models -> export).
Run from the repo root:  python src/pipeline.py
Author: Samdarshi Anand | Roll No. 2601060008 | Batch 2026-29
"""
import os, json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

# Works in Google Colab, Jupyter and from the repo root. No external files are read.
BASE = ".." if os.path.basename(os.getcwd()) in ("notebooks", "src") else "."
for d in ["data", "dashboards", "models"]:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)
P = lambda *a: os.path.join(BASE, *a)

def generate_raw(n=3000, seed=42):
    """Stage 1 - Acquisition: build a synthetic retail order export (with injected data-quality issues)."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    cat = rng.choice(["Electronics", "Clothing", "Grocery", "Home", "Sports"], n, p=[.2, .25, .3, .15, .1])
    reg = rng.choice(["North", "South", "East", "West"], n)
    price = np.round(rng.gamma(3, 400, n) + 50, 2)
    qty = rng.integers(1, 8, n)
    disc = rng.choice([0, 5, 10, 15, 20], n)
    festive = pd.Series(dates).dt.month.isin([10, 11, 12]).values
    rev = np.round(price * qty * (1 - disc / 100) * (1 + 0.1 * festive) + rng.normal(0, 50, n), 2)
    df = pd.DataFrame(dict(order_date=dates, category=cat, region=reg, unit_price=price,
                           quantity=qty, discount_pct=disc, revenue=rev))
    df.loc[rng.choice(n, 90, replace=False), "unit_price"] = np.nan   # missing prices
    df.loc[rng.choice(n, 60, replace=False), "region"] = None         # missing regions
    df = pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)  # duplicate rows
    df.loc[rng.choice(len(df), 15, replace=False), "quantity"] = -1   # invalid quantities
    return df

def clean(df):
    """Stage 2 - Cleaning."""
    c = df.drop_duplicates().copy()
    c = c[c.quantity > 0]
    c["region"] = c["region"].fillna("Unknown")
    return c

def validate(c):
    """Stage 3 - Validation: automated checks, returns {check: True/False}."""
    return {
        "no duplicate rows": bool(not c.duplicated().any()),
        "quantity > 0": bool((c.quantity > 0).all()),
        "discount in [0,20]": bool(c.discount_pct.between(0, 20).all()),
        "revenue not null": bool(c.revenue.notna().all()),
        "dates in 2025": bool(c.order_date.dt.year.eq(2025).all()),
    }

def add_features(c):
    """Stage 5 - Feature engineering."""
    c = c.copy()
    c["month"] = c.order_date.dt.month
    c["dow"] = c.order_date.dt.dayofweek
    c["is_festive"] = c.month.isin([10, 11, 12]).astype(int)
    c["gross_value"] = c.unit_price * c.quantity
    return c

if __name__ == "__main__":
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    raw = generate_raw(); raw.to_csv(P("data", "sales_raw.csv"), index=False)
    c = clean(raw); checks = validate(c)
    assert all(checks.values()), checks
    c = add_features(c); c.to_csv(P("data", "sales_ml_ready.csv"), index=False)

    num = ["unit_price", "quantity", "discount_pct", "month", "dow", "is_festive"]; cats = ["category", "region"]
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    Xtr, Xte, ytr, yte = train_test_split(c[num + cats], c["revenue"], test_size=0.2, random_state=42)
    log, fitted = [], {}
    for name, mod in {"Ridge Regression": Ridge(1.0),
                      "Random Forest": RandomForestRegressor(200, random_state=42, n_jobs=-1)}.items():
        pipe = Pipeline([("pre", pre), ("model", mod)]).fit(Xtr, ytr); pred = pipe.predict(Xte)
        log.append({"run": len(log) + 1, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": name,
                    "params": json.dumps(mod.get_params()), "MAE": round(mean_absolute_error(yte, pred), 2),
                    "RMSE": round(float(np.sqrt(mean_squared_error(yte, pred))), 2), "R2": round(r2_score(yte, pred), 4)})
        fitted[name] = pipe
    exp = pd.DataFrame(log); exp.to_csv(P("experiments.csv"), index=False)
    best = exp.sort_values("R2", ascending=False).iloc[0]["model"]
    joblib.dump(fitted[best], P("models", "best_model.joblib"), compress=3)
    print(exp[["model", "MAE", "RMSE", "R2"]].to_string(index=False)); print("Best model:", best)
