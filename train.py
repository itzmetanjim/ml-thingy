from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostRegressor, Pool, cv
from xgboost  import XGBRegressor
from lightgbm import LGBMRegressor, early_stopping
import math
import json
from sklearn.metrics import mean_squared_error as MSE
seed=42
order_categorical_cols=False
oof=True
final=True
weights={"cat":0.35,"lgb":0.30,"xgb":0.35}
final_iters={"cat":884,"lgb":231,"xgb":233}
params={'iterations': 2000, 'depth': 6, 'learning_rate': 0.03, 'loss_function': 'RMSE','eval_metric': 'RMSE', 'verbose': 100,
        "early_stopping_rounds":50, "l2_leaf_reg": 3, "random_seed": seed
        }
final_params={'iterations': 884, 'depth': 6, 'learning_rate': 0.03, 'loss_function': 'RMSE','eval_metric': 'RMSE', 'verbose': 100,
              "l2_leaf_reg": 3, "random_seed": seed}

def make_lgb(n):
    return LGBMRegressor(n_estimators=n, learning_rate=0.03, num_leaves=31,
                         min_child_samples=20, subsample=0.9, subsample_freq=1,
                         colsample_bytree=0.9, reg_lambda=1.0,
                         random_state=seed, verbose=-1)

def make_xgb(n):
    return XGBRegressor(n_estimators=n, learning_rate=0.03, max_depth=6,
                        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                        tree_method="hist", enable_categorical=True,
                        random_state=seed, verbosity=0)

data_path = Path(__file__).resolve().parent / "train.csv"
df = pd.read_csv(data_path)
#print("python executable:",sys.executable)
#print("df shape:\n",df.shape)
#print("df columns:\n",df.columns)
#print("df describe:\n",df.describe())
X=df.drop(columns=["hours_spent","hours_bucket","log_hours","project_id"])
y=df["hours_spent"]
ylog=np.log1p(y)
strat=df["hours_bucket"]
skf=StratifiedKFold(n_splits=5,random_state=seed,shuffle=True)
print("folds:")
for fold,(trainI,testI) in enumerate(skf.split(X,strat),start=1):
    print(f"    {fold=} {len(trainI)=} {len(testI)=} {y.iloc[testI].mean():.4f}")

cat_cols=X.select_dtypes(include=["object", "category", "str"]).columns.tolist()
cat_idxs=[X.columns.get_loc(column) for column in cat_cols]
# print(f"{cat_cols=}")
oc_cols={"commit_cadence":["__missing__","sporadic","daily","frequent"],
         "author_account_age_years":["__missing__","<1","1-2","3-5","6+"],
         "author_prior_projects":["__missing__","0","1-2","3-5","6+"]}
if order_categorical_cols:
    for i,e in oc_cols.items():
        vals=list(range(len(e)))
        X[i+"_ord"]=X[i].replace(dict(zip(e,vals)))
X[cat_cols]=X[cat_cols].fillna("__missing__").astype(str)
levels={col: sorted(set(X[col])|set(["__missing__"])) for col in cat_cols}
levels.update(oc_cols)
assert float("nan") not in [ i for j in list(levels.values()) for i in j ]
assert np.nan not in [ i for j in list(levels.values()) for i in j ]
assert False not in [ "__missing__" in i for i in list(levels.values()) ]
pool=Pool(X,ylog,cat_features=cat_cols)
# lightgbm/xgboost need the same vocabulary as pandas categoricals
X_cat=X.copy()
for col in cat_cols:
    X_cat[col]=pd.Categorical(X_cat[col],categories=levels[col])
# custom_folds = ((tr, va) for tr, va in skf.split(X, strat))
if oof:
    oof_cat = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    models=[]
    for fold, (trainI,testI) in enumerate(skf.split(X,strat)):
        train_pool=Pool(X.iloc[trainI], ylog[trainI], cat_features=cat_cols)
        test_pool=Pool(X.iloc[testI], ylog[testI], cat_features=cat_cols)
        model=CatBoostRegressor(**params)
        model.fit(train_pool,eval_set=test_pool,use_best_model=True)
        oof_cat[testI]=model.predict(test_pool)
        models.append(model)

        lgb_model=make_lgb(3000)
        lgb_model.fit(X_cat.iloc[trainI], ylog[trainI],
                      eval_X=X_cat.iloc[testI], eval_y=ylog[testI],
                      callbacks=[early_stopping(100, verbose=False)])
        oof_lgb[testI]=np.asarray(lgb_model.predict(X_cat.iloc[testI]))

        xgb_model=make_xgb(3000)
        xgb_model.set_params(early_stopping_rounds=100)
        xgb_model.fit(X_cat.iloc[trainI], ylog[trainI],
                      eval_set=[(X_cat.iloc[testI], ylog[testI])], verbose=False)
        oof_xgb[testI]=xgb_model.predict(X_cat.iloc[testI])
    print(f"oof cat  ={np.sqrt(MSE(ylog,oof_cat)):.6f}")
    print(f"oof lgb  ={np.sqrt(MSE(ylog,oof_lgb)):.6f}")
    print(f"oof xgb  ={np.sqrt(MSE(ylog,oof_xgb)):.6f}")
    oof_blend=weights["cat"]*oof_cat+weights["lgb"]*oof_lgb+weights["xgb"]*oof_xgb
    print(f"oof blend={np.sqrt(MSE(ylog,oof_blend)):.6f}")
    np.savez("oof_preds.npz", cat=oof_cat, lgb=oof_lgb, xgb=oof_xgb)
# cv_res=cv(pool,params,folds=custom_folds,as_pandas=True)
# cv_res.to_csv("temp2.csv")

#time for training it
if final:
    print("fitting model...")
    model=CatBoostRegressor(**final_params)
    model.fit(pool)
    model.save_model("model_cat.cbm")

    lgb_model=make_lgb(final_iters["lgb"])
    lgb_model.fit(X_cat, ylog)
    lgb_model.booster_.save_model("model_lgb.txt")

    xgb_model=make_xgb(final_iters["xgb"])
    xgb_model.fit(X_cat, ylog, verbose=False)
    xgb_model.save_model("model_xgb.json")

    print("saving...")
    with open("metadata.json","w") as f:
        json.dump({"params":final_params,"cat_features":cat_cols,"features":list(X.columns),
                   "cat_levels":levels,"weights":weights,"final_iters":final_iters,
                   "clip":[0.0,140.7],"target_transform":"log1p","seed":seed},f)
    print("done!")
