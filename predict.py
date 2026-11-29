from pathlib import Path
import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor,Pool
import lightgbm as lgb
import xgboost as xgb

BASE=Path(__file__).resolve().parent

with open(BASE/"metadata.json") as f:
    md=json.load(f)

features: list[str]=md["features"]
cat_features: list[str]=md["cat_features"]
cat_levels: dict[str,list[str]]=md["cat_levels"]
weights: dict[str,float]=md["weights"]
clip_min,clip_max=md["clip"]

test=pd.read_csv(BASE/"test.csv")
pids=test["project_id"]

X=test.drop(columns=["project_id"])[features].copy()

for col in cat_features:
    s=X[col].fillna("__missing__").astype(str)
    s=s.where(s.isin(cat_levels[col]),"__missing__")
    X[col]=pd.Categorical(s,categories=cat_levels[col])

X_str=X.copy()
for col in cat_features:
    X_str[col]=X_str[col].astype(str)

cat_model=CatBoostRegressor()
cat_model.load_model(BASE/"model_cat.cbm")
pred_cat=cat_model.predict(Pool(X_str,cat_features=cat_features))

lgb_model=lgb.Booster(model_file=str(BASE/"model_lgb.txt"))
pred_lgb=np.asarray(lgb_model.predict(X))

xgb_model=xgb.XGBRegressor()
xgb_model.load_model(BASE/"model_xgb.json")
pred_xgb=xgb_model.predict(X)

blended=weights["cat"]*pred_cat+weights["lgb"]*pred_lgb+weights["xgb"]*pred_xgb
hours=np.clip(np.expm1(blended),clip_min,clip_max)

assert len(hours)==len(test)
assert np.isfinite(hours).all()

out=pd.DataFrame({"project_id": pids,"hours_spent": hours})
out.to_csv(BASE/"predictions.csv",index=False)
print(f"wrote {len(out)} predictions")
