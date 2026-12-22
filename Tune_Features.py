"""Tune the separate logistic regression example within development folds."""
import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from Data_PreProcessing import transformer
from data_source import OUT


def main():
    x, y, groups = joblib.load(OUT / "development.joblib")
    estimator = Pipeline([("prep", transformer()), ("model", LogisticRegression(max_iter=1000, random_state=42))])
    grid = GridSearchCV(estimator, {"model__C": [.01, .1, 1., 10., 100.],
                                    "model__solver": ["liblinear", "lbfgs"]},
                        cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
                        scoring="roc_auc", error_score="raise")
    grid.fit(x, y, groups=groups)
    fit = grid.best_estimator_
    print("Development choice", grid.best_params_, round(grid.best_score_, 4))
    perm = permutation_importance(fit, x, y, scoring="roc_auc", n_repeats=30, random_state=42)
    print("Development permutation importance")
    print(pd.Series(perm.importances_mean, index=x.columns).sort_values(ascending=False))
    model = fit.named_steps["model"]
    test = joblib.load(OUT / "X_test.joblib")
    labels = joblib.load(OUT / "y_test.joblib")
    print(f"Logistic example | holdout AUC {roc_auc_score(labels, model.predict_proba(test)[:, 1]):.4f}")
    joblib.dump(fit, OUT / "logistic_pipeline.joblib")
    joblib.dump(model, OUT / "best_model_tuned.joblib")


if __name__ == "__main__":
    main()
