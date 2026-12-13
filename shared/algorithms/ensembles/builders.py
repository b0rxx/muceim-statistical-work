"""Reusable SOLID builders for diverse classification & regression ensembles."""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def build_diverse_base_classifiers(seed: int = 42) -> list[tuple[str, object]]:
    """Build heterogeneous base learners with proper scaling pipelines."""
    return [
        (
            "lr",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        ("dt", DecisionTreeClassifier(max_depth=4, random_state=seed)),
        (
            "knn",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=7)),
                ]
            ),
        ),
        (
            "svm",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            SVC(C=1.5, kernel="rbf", random_state=seed),
                            cv=3,
                            ensemble=False,
                        ),
                    ),
                ]
            ),
        ),
    ]


def build_ensemble_suite(seed: int = 42) -> dict[str, object]:
    """Create comparable base learners plus Voting, Stacking, Bagging, and Boosting models."""
    suite: dict[str, object] = {}
    for name, est in build_diverse_base_classifiers(seed):
        suite[name.upper()] = est

    suite["Hard Voting"] = VotingClassifier(
        estimators=build_diverse_base_classifiers(seed),
        voting="hard",
    )
    suite["Soft Voting"] = VotingClassifier(
        estimators=build_diverse_base_classifiers(seed),
        voting="soft",
    )
    suite["Weighted Soft Voting"] = VotingClassifier(
        estimators=build_diverse_base_classifiers(seed),
        voting="soft",
        weights=[1, 1, 2, 3],
    )
    suite["Stacking (LR meta)"] = StackingClassifier(
        estimators=build_diverse_base_classifiers(seed),
        final_estimator=LogisticRegression(max_iter=1000, random_state=seed),
        cv=5,
        n_jobs=1,
    )
    suite["Bagging (RF)"] = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=seed,
        n_jobs=1,
    )
    suite["Boosting (GBDT)"] = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.08,
        max_depth=3,
        random_state=seed,
    )
    return suite
