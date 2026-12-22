"""Build a grouped holdout and a train-fitted numeric transformer."""
import argparse

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_source import FEATURES, OUT, TABLE, database, read_csv, split_data


def transformer():
    return Pipeline([("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                     ("scale", StandardScaler())])


def prepare(mysql=False):
    if mysql:
        engine = database()
        try:
            frame = pd.read_sql_table(TABLE, engine)
        finally:
            engine.dispose()
    else:
        frame = read_csv()
    x, y, groups, train, test = split_data(frame)
    prep = transformer().fit(x.iloc[train])
    OUT.mkdir(exist_ok=True)
    for name, ix in (("train", train), ("test", test)):
        joblib.dump(prep.transform(x.iloc[ix]), OUT / f"X_{name}.joblib")
        joblib.dump(y.iloc[ix], OUT / f"y_{name}.joblib")
        print(f"{name}: {len(ix)} rows, {groups.iloc[ix].nunique()} distinct IDs")
    joblib.dump(prep, OUT / "model_preprocessor.joblib")
    joblib.dump((x.iloc[train], y.iloc[train], groups.iloc[train]), OUT / "development.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mysql", action="store_true")
    prepare(parser.parse_args().mysql)
