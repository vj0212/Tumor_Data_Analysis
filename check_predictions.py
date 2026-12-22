"""Verify the freshly built reference run. Use only locally generated artifacts."""
import math

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from data_source import OUT, read_csv, split_data


def main():
    x, y, _, _, test = split_data(read_csv())
    held_out = x.iloc[test]
    actual = y.iloc[test]
    prep = joblib.load(OUT / "model_preprocessor.joblib")
    features = prep.transform(held_out)
    np.testing.assert_allclose(features, joblib.load(OUT / "X_test.joblib"))
    np.testing.assert_array_equal(actual, joblib.load(OUT / "y_test.joblib"))
    winner = joblib.load(OUT / "best_model.joblib")
    auc = roc_auc_score(actual, winner.predict_proba(features)[:, 1])
    matrix = confusion_matrix(actual, winner.predict(features), labels=[0, 1])
    if len(test) != 1002 or matrix[1].tolist() != [182, 100] or not math.isclose(auc, 0.7865, abs_tol=0.00005):
        raise AssertionError("Reconcile the comparison with the reported holdout results")
    pipeline = joblib.load(OUT / "logistic_pipeline.joblib")
    tuned = joblib.load(OUT / "best_model_tuned.joblib")
    np.testing.assert_allclose(pipeline.predict_proba(held_out), tuned.predict_proba(features))
    print(f"Holdout AUC {auc:.4f}. The UI pipeline matches the tuned classifier.")


if __name__ == "__main__":
    main()
