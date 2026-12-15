"""Trains a scikit-learn classifier and reports on it. Run it:  python report.py [rows]

scikit-learn does the training and the predicting. The report is computed by
metrics.py, plain Python loops over the NumPy arrays that scikit-learn hands
back. Times go to stderr, the report to stdout.
"""
import sys
import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import metrics

CLASSES = 4


def main():
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    began = time.perf_counter()
    x, y = make_classification(n_samples=rows, n_features=20, n_informative=8, n_classes=CLASSES, random_state=7)
    half = rows // 2
    model = LogisticRegression(max_iter=200).fit(x[:half], y[:half])
    probabilities = model.predict_proba(x[half:])
    truth = y[half:]
    guess = np.argmax(probabilities, axis=1)
    trained = time.perf_counter()

    table = metrics.confusion(truth, guess, CLASSES)
    confidence = np.max(probabilities, axis=1)
    correct = (guess == truth).astype(np.float64)
    print("rows scored:", len(truth))
    print("confusion:", table.tolist())
    print("accuracy: %.6f" % (np.trace(table) / len(truth)))
    for k in (1, 2, 3):
        print("top-%d accuracy: %.6f" % (k, metrics.top_k_accuracy(probabilities, truth, k)))
    print("calibration error: %.9f" % metrics.calibration_error(confidence, correct, 15))
    print("log loss: %.9f" % metrics.log_loss(probabilities, truth))
    for c in range(CLASSES):
        scores = probabilities[:, c].copy()
        order = np.argsort(-scores, kind="stable")
        relevant = (truth == c).astype(np.int64)
        print("average precision, class %d: %.9f" % (c, metrics.average_precision(order, relevant)))
    done = time.perf_counter()
    print("[stage] scikit-learn: data, training, predicting %.4f" % (trained - began), file=sys.stderr)
    print("[stage] the report: plain Python over the arrays %.4f" % (done - trained), file=sys.stderr)


if __name__ == "__main__":
    main()
