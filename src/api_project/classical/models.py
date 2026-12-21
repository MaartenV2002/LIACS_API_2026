
from scipy.stats import loguniform, randint

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


def get_models():
    return {
        "svm": {
            "model": make_pipeline(
                StandardScaler(),
                SVC(
                    kernel="rbf",
                    probability=True,
                    random_state=42,
                ),
            ),
            "params": {
                "svc__C": loguniform(0.01, 1000),
                "svc__gamma": loguniform(0.0001, 1),
            },
        },

        "random_forest": {
            "model": RandomForestClassifier(
                random_state=42,
            ),
            "params": {
                "n_estimators": randint(100, 1001),
                "max_depth": [None, 10, 20, 30, 40],
                "min_samples_split": randint(2, 11),
                "min_samples_leaf": randint(1, 6),
                "max_features": ["sqrt", "log2"],
            },
        },

        "logistic_regression": {
            "model": make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=5000,
                    random_state=42,
                ),
            ),
            "params": {
                "logisticregression__C": loguniform(0.001, 100),
            },
        },
        "knn": {
            "model": make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(),
            ),
            "params": {
                "kneighborsclassifier__n_neighbors": randint(1, 31),
                "kneighborsclassifier__weights": ["uniform", "distance"],
                "kneighborsclassifier__p": [1, 2],
            },
        },

        "extra_trees": {
            "model": ExtraTreesClassifier(
                random_state=42,
            ),
            "params": {
                "n_estimators": randint(100, 601),
                "max_depth": [None, 10, 20, 30, 40],
                "min_samples_split": randint(2, 11),
                "min_samples_leaf": randint(1, 6),
                "max_features": ["sqrt", "log2"],
            },
        },
    }
