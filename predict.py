import pandas as pd
import numpy as np
from catboost import CatBoostRegressor,Pool
import json
from pathlib import Path
BASE_DIR=Path(__file__).resolve().parent
test=pd.read_csv(BASE_DIR/"test.csv")
pids=test["project_id"]
with open(BASE_DIR/"metadata.json") as f:
    metadata=json.load(f)
X=test.drop(columns=["project_id"]).fillna({a:"__missing__" for a in metadata["cat_features"]})[metadata["features"]]
model= CatBoostRegressor()
model.load_model(BASE_DIR/"model.cbm")
pool=Pool(X,cat_features=metadata["cat_features"])
logged_preds=model.predict(pool)
preds=np.clip(np.expm1(logged_preds),0,140.7)
odf=pd.DataFrame({"project_id":pids,"hours_spent":preds})
assert len(odf)==len(test)
odf.to_csv(BASE_DIR/"predictions.csv", index=False)
#print(preds[:100])
