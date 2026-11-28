from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostRegressor, Pool, cv
import sys
from sklearn.metrics import mean_squared_error as MSE
seed=42
order_categorical_cols=False
params={'iterations': 1000, 'depth': 6, 'learning_rate': 0.04, 'loss_function': 'RMSE','eval_metric': 'RMSE', 'verbose': 100,
        "early_stopping_rounds":50}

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
oc_cols={"commit_cadence":["sporadic","daily","frequent"],
         "author_account_age_years":["<1","1-2","3-5","6+"],
         "author_prior_projects":["0","1-2","3-5","6+"]}
if order_categorical_cols:
    for i,e in oc_cols.items():
        vals=list(range(len(e)))
        X[i+"_ord"]=X[i].map(dict(zip(e,vals)))
X[cat_cols]=X[cat_cols].fillna("__missing__")
pool=Pool(X,ylog,cat_features=cat_cols)
# custom_folds = ((tr, va) for tr, va in skf.split(X, strat))
oof = np.zeros(len(X))
models=[]
for fold, (trainI,testI) in enumerate(skf.split(X,strat)):
    train_pool=Pool(X.iloc[trainI], ylog[trainI], cat_features=cat_cols)
    test_pool=Pool(X.iloc[testI], ylog[testI], cat_features=cat_cols)
    model=CatBoostRegressor(**params)
    model.fit(train_pool,eval_set=test_pool,use_best_model=True)
    oof[testI]=model.predict(test_pool)
    models.append(model)
oof_rmsle=np.sqrt(MSE(ylog,oof))
print(f"{oof_rmsle=}")
np.savetxt("oof_preds.csv", oof, delimiter=",")
# cv_res=cv(pool,params,folds=custom_folds,as_pandas=True)
# cv_res.to_csv("temp2.csv")


