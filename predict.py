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

FE_COLS=[
    "n_missing","no_readme",
    "commits_per_active_day","added_per_active_day","added_per_commit",
    "span_per_active","loc_per_dir","readme_per_kloc","tests_per_kloc",
    "asset_per_file","deps_per_file","biggest_commit_share",
]


def ratio(a,b):
    return (a/b).replace([np.inf,-np.inf],np.nan)


def add_features(X):
    """Must mirror the derived-feature block in train.py exactly."""
    X=X.copy()
    X["n_missing"]=X.isna().sum(axis=1)
    X["no_readme"]=(X["readme_word_count"] == 0).astype(int)
    X["commits_per_active_day"]=ratio(X["num_commits"],X["active_commit_days"].clip(lower=1))
    X["added_per_active_day"]=ratio(X["lines_added_total"],X["active_commit_days"].clip(lower=1))
    X["added_per_commit"]=ratio(X["lines_added_total"],X["num_commits"].clip(lower=1))
    X["span_per_active"]=ratio(X["project_span_days"],X["active_commit_days"].clip(lower=1))
    X["loc_per_dir"]=ratio(X["lines_of_code"],X["num_directories"].clip(lower=1))
    X["readme_per_kloc"]=ratio(X["readme_word_count"],(X["lines_of_code"]/1000).clip(lower=1))
    X["tests_per_kloc"]=ratio(X["num_test_files"],(X["lines_of_code"]/1000).clip(lower=1))
    X["asset_per_file"]=ratio(X["asset_size_mb"],X["num_source_files"].clip(lower=1))
    X["deps_per_file"]=ratio(X["num_dependencies"],X["num_source_files"].clip(lower=1))
    X["biggest_commit_share"]=ratio(X["max_lines_in_one_commit"],X["lines_added_total"].clip(lower=1))
    return X


test=pd.read_csv(BASE/"test.csv")
pids=test["project_id"]

#n_missing counts only the raw features,so build from the base columns first
base_features=[c for c in features if c not in FE_COLS]
X=add_features(test[base_features])[features]

#same vocabulary as training: fill,cast to str,remap unseen,then categorical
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

assert len(hours) == len(test)
assert np.isfinite(hours).all()

out=pd.DataFrame({"project_id": pids,"hours_spent": hours})
out.to_csv(BASE/"predictions.csv",index=False)
print(f"wrote {len(out)} predictions")
