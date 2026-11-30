# ml thingy

uh this is my submission for week one of [haggle](https://haggle.hackclub.com/).

**disclosure** some ai was used

## how it works

- its a blend of tuned catboost+lightgbm+xgboost+tabdpt models. gh doesnt allow files >100MB so it splits the tabdpt model.
- i added some derived columns
  - `n_missing, no_readme`: exactly what they sound like
  - `commits_per_active_day`, (lines) `added_per_active_day`, (lines) `added_per_commit`. for all `/.*_per_.*/` features the denominator is clamped at a min of 1.
  - `span_per_active` project span days divided by the active commit days
  - `loc_per_dir` loc is lines of code
  - `(readme|tests)_per_kloc` , kloc is lines of code divided by 1000, but its still clamped at a min of one so 100 lines of code is 1 kloc
  - `(asset|deps)_per_file`
  - `biggest_commit_share` max line commit divided by total lines (clamped at min 1). this is trying to catch those people who have a huge ahh `Uploaded from GitHub.com` commit as their first
- `logged_hours` and `hours_bucket` is removed to prevent leakage
- stratified k fold with hours_bucket when oof=True
- an option exists (`order_categorical_cols=False`) to add ranks to the ordered categorical columns into X, but i kept it at false coz it seemed to not improve test rmsle.
- rmse is used as the evaluation metric but its essentially rmsle since i log1p'ed the y values.
- when predicting i expm1 the outputs to reverse log1p

## to run the project

- python 3.13 recommended, may break w/ other python vers coz ml libraries really like to just not work on newer vers
- make a venv using `python3.13 -m venv .venv`, activate it (`source .venv/bin/activate` in linux/macos, idk what in windows look it up) and `pip install -r requirements.txt`
- run `train.py` to train the model and `predict.py` to predict from a test.csv
