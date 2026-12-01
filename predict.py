from pathlib import Path
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor,Pool
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

BASE=Path(__file__).resolve().parent

with open(BASE/"metadata.json") as f:
    md=json.load(f)

features: list[str]=md["features"]
cat_features: list[str]=md["cat_features"]
cat_levels: dict[str,list[str]]=md["cat_levels"]
weights: dict[str,float]=md["weights"]
clip_min,clip_max=md["clip"]
TABDPT_WEIGHT: float=md.get("tabdpt_weight",0.0)
TABDPT_MEMBERS: int=md.get("tabdpt_members",16)
SHIFT:float=-0.1
SCALE:float=0.9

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


def tabdpt_log_predict(test_df):
    """TabDPT is a pretrained tabular foundation model: it does in-context
    inference,so it reads train.csv for its context. No weights are fitted.
    Feature pipeline mirrors the published TabDPT config in tabdpt_meta.json."""
    import torch
    from tabdpt import TabDPTRegressor

    with open(BASE/"tabdpt_meta.json") as f:
        tmeta=json.load(f)
    tcats=list(tmeta["levels"])

    def build(df):
        d=df[tmeta["raw_cols"]].copy()
        d["author_prior_projects"]=d.author_prior_projects.astype(str).map({"0": 0,"1-2": 1,"3-5": 2,"6+": 3})
        d["author_account_age_years"]=d.author_account_age_years.astype(str).map({"<1": 0,"1-2": 1,"3-5": 2,"6+": 3})
        num=[c for c in d.columns if c not in tcats]
        d[num]=d[num].astype(float)
        d[tcats]=d[tcats].fillna("NA").astype(str)

        log=lambda x: np.log1p(x.clip(lower=0))
        days=d.active_commit_days.clip(lower=1)
        d["l_loc"]=log(d.lines_of_code)
        d["l_add"]=log(d.lines_added_total)
        d["l_commits"]=log(d.num_commits)
        d["l_span"]=log(d.project_span_days)
        d["l_days"]=log(d.active_commit_days)
        d["l_assets_mb"]=log(d.asset_size_mb)
        d["l_desc"]=log(d.description_word_count)
        d["loc_per_day"]=d.lines_added_total/days
        d["commits_per_day"]=d.num_commits/days
        d["span_per_day"]=d.active_commit_days/(d.project_span_days+1)
        d["added_per_commit"]=d.lines_added_total/d.num_commits.clip(lower=1)
        d["max_share"]=d.max_lines_in_one_commit/d.lines_added_total.clip(lower=1)
        d["assets"]=d.num_image_files+d.num_audio_files+d.num_3d_model_files+d.num_font_files
        d["readme_density"]=d.readme_word_count/(d.readme_num_headings+1)

        for group,medians in tmeta["group_median"].items():
            for col,med in medians.items():
                d[f"{col}_rel_{group}"]=d[col]-d[group].map(med).fillna(tmeta["global_median"][col])
        return d[tmeta["feat_cols"]]

    def to_matrix(x):
        a=x.copy()
        for c in tcats:
            levels=tmeta["levels"][c]
            a[c]=pd.Categorical(a[c].where(a[c].isin(levels)),categories=levels)
            a[c]=a[c].cat.codes.replace(-1,np.nan)
        a=a.astype(float)
        logs=[c for c in tmeta["log_cols"] if c in a]
        a[logs]=np.log1p(a[logs])
        return a.values

    train=pd.read_csv(BASE/"train.csv")
    y=np.log1p(train["hours_spent"].to_numpy())
    a_train=to_matrix(build(train))
    a_test=to_matrix(build(test_df))

    parts=sorted(glob.glob(str(BASE/"models"/"tabdpt"/"*.part*")))
    weight_path=BASE/"tabdpt.safetensors"
    with open(weight_path,"wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())

    torch.set_num_threads(1 if sys.platform=="darwin" else min(4,os.cpu_count() or 4)) #pyright:ignore
    model=TabDPTRegressor(device="cpu",compile=False,verbose=False,
                            model_weight_path=str(weight_path),missing_indicators=True)
    model.fit(a_train,y)
    return model.predict(a_test,n_ensembles=TABDPT_MEMBERS,seed=0)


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

if TABDPT_WEIGHT>0:
    try:
        pred_tabdpt=tabdpt_log_predict(test)
        blended=(1.0-TABDPT_WEIGHT)*blended+TABDPT_WEIGHT*pred_tabdpt
    except Exception as exc: #keep a working submission if TabDPT is unavailable
        print(f"WARNING: TabDPT failed ({type(exc).__name__}: {exc}); using GBM blend only")
blended+=SHIFT
blended=blended.mean()+SCALE*(blended-blended.mean())
hours=np.clip(np.expm1(blended),clip_min,clip_max)

assert len(hours)==len(test)
assert np.isfinite(hours).all()

out=pd.DataFrame({"project_id": pids,"hours_spent": hours})
out.to_csv(BASE/"predictions.csv",index=False)
print(f"wrote {len(out)} predictions")
