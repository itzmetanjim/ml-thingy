# ml thingy

uh this is my submission for week one of [haggle](https://haggle.hackclub.com/).

how it works

- its just a basic catboost models
- `logged_hours` and `hours_bucket` is removed to prevent leakage
- stratified k fold with hours_bucket when oof=True
- an option exists (`order_categorical_cols=False`) to add ranks to the ordered categorical columns into X, but i kept it at false coz it seemed to not improve test rmsle.
- rmse is used as the evaluation metric but its essentially rmsle since i log1p'ed the y values.
- when predicting i expm1 the outputs to reverse log1p
