"""Compare estimators using development folds, then evaluate the winner once."""
import argparse

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from Data_PreProcessing import transformer
from data_source import OUT


def compare(include_xgboost=False):
    x, y, groups = joblib.load(OUT / "development.joblib")
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(random_state=42, probability=True),
    }
    if include_xgboost:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(eval_metric="logloss", random_state=42)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(x, y, groups))
    scores = {}
    for name, model in models.items():
        scores[name] = np.mean(cross_val_score(
            make_pipeline(transformer(), model), x, y, cv=folds, scoring="roc_auc", error_score="raise"
        ))
        print(f"{name} | development AUC {scores[name]:.4f}")
    winner = max(scores, key=scores.get)
    model = models[winner].fit(joblib.load(OUT / "X_train.joblib"), y)
    test = joblib.load(OUT / "X_test.joblib")
    labels = joblib.load(OUT / "y_test.joblib")
    print(f"{winner} | holdout AUC {roc_auc_score(labels, model.predict_proba(test)[:, 1]):.4f}")
    print(confusion_matrix(labels, model.predict(test)))
    joblib.dump(model, OUT / "best_model.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xgboost", action="store_true", help="Include the optional xgboost dependency")
    compare(parser.parse_args().xgboost)
