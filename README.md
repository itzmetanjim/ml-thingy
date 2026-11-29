# ml thingy

uh this is my submission for week one of [haggle](https://haggle.hackclub.com/).

## how it works

- its just a basic catboost models
- `logged_hours` and `hours_bucket` is removed to prevent leakage
- stratified k fold with hours_bucket when oof=True
- an option exists (`order_categorical_cols=False`) to add ranks to the ordered categorical columns into X, but i kept it at false coz it seemed to not improve test rmsle.
- rmse is used as the evaluation metric but its essentially rmsle since i log1p'ed the y values.
- when predicting i expm1 the outputs to reverse log1p

## to run the project

- python 3.13 recommended, may break w/ other python vers coz ml libraries really like to just not work on newer vers
- make a venv using `python3.13 -m venv .venv`, activate it (`source .venv/bin/activate` in linux/macos, idk what in windows look it up) and `pip install -r requirements.txt`
- run `train.py` to train the model and `predict.py` to predict from a test.csv
