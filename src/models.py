"""The three classifiers used in both experiments, wrapped with the same preprocessing.

Every model is a scikit-learn Pipeline:
    log1p  ->  StandardScaler (fitted on the TRAINING data only)  ->  classifier
log1p is stateless (no statistics are learned from any data), so no target-dataset
information can leak in during the cross-dataset experiment.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

from schema import RANDOM_STATE

MODEL_NAMES = ["RandomForest", "LogisticRegression", "SVM"]
ALIASES = {"rf": "RandomForest", "lr": "LogisticRegression", "svm": "SVM"}

# Largest number of training rows used per model (stratified subsample), for speed and memory.
MAX_TRAIN_ROWS = 300_000
# Rows used when the SVM uses the (much slower) RBF kernel.
SVM_RBF_MAX_TRAIN_ROWS = 20_000


def make_classifier(name, n_jobs=-1, svm_kernel="linear"):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=RANDOM_STATE)
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if name == "SVM":
        if svm_kernel == "linear":
            # Linear SVM: scales to hundreds of thousands of rows, unlike the RBF kernel.
            return LinearSVC(dual=False, max_iter=5000, random_state=RANDOM_STATE)
        return SVC(kernel="rbf", random_state=RANDOM_STATE)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name, n_jobs=-1, svm_kernel="linear"):
    return Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ("scale", StandardScaler()),
            ("clf", make_classifier(name, n_jobs=n_jobs, svm_kernel=svm_kernel)),
        ]
    )


def max_train_rows(name, svm_kernel="linear"):
    if name == "SVM" and svm_kernel != "linear":
        return SVM_RBF_MAX_TRAIN_ROWS
    return MAX_TRAIN_ROWS
