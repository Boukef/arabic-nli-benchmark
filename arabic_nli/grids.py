# ------------------------------------------------------------------------------
# 4. HYPERPARAMETER GRIDS
# ------------------------------------------------------------------------------
from typing import Any, Dict, List

PARAM_GRIDS: Dict[str, List[Dict[str, Any]]] = {
    "RandomForestClassifier": [{
        "n_estimators": [100, 200],
        "max_depth": [None, 20, 40],
        "min_samples_split": [2, 5],
        "class_weight": ["balanced"],
    }],
    "ExtraTreesClassifier": [{
        "n_estimators": [100, 200],
        "max_depth": [None, 20, 40],
        "min_samples_split": [2, 5],
        "class_weight": ["balanced"],
    }],
    "DecisionTreeClassifier": [{
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 10, 30],
        "min_samples_split": [2, 5],
        "class_weight": ["balanced"],
    }],
    "ExtraTreeClassifier": [{
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 10, 30],
        "class_weight": ["balanced"],
    }],
    "GradientBoostingClassifier": [{
        "n_estimators": [100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    }],
    "HistGradientBoostingClassifier": [{
        "max_iter": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [None, 10],
    }],
    "AdaBoostClassifier": [{
        "n_estimators": [50, 100],
        "learning_rate": [0.5, 1.0],
    }],
    "BaggingClassifier": [{
        "n_estimators": [20, 50],
        "max_samples": [0.75, 1.0],
    }],
    "LogisticRegression": [{
        "C": [0.1, 1.0, 10.0],
        "solver": ["lbfgs"],
        "max_iter": [1000],
        "class_weight": ["balanced"],
    }],
    "SGDClassifier": [{
        "loss": ["hinge", "log_loss", "modified_huber"],
        "penalty": ["l2", "elasticnet"],
        "alpha": [1e-4, 1e-3, 1e-2],
        "max_iter": [500],
        "class_weight": ["balanced"],
    }],
    "Perceptron": [{
        "penalty": [None, "l2", "l1"],
        "alpha": [1e-4, 1e-3],
        "max_iter": [500],
        "class_weight": ["balanced"],
    }],
    "PassiveAggressiveClassifier": [{
        "C": [0.01, 0.1, 1.0],
        "max_iter": [500],
        "class_weight": ["balanced"],
    }],
    "RidgeClassifier": [{
        "alpha": [0.1, 1.0, 10.0, 100.0],
        "class_weight": ["balanced"],
    }],
    "RidgeClassifierCV": [{
        "alphas": [(0.1, 1.0, 10.0)],
        "class_weight": ["balanced"],
    }],
    "SVC": [{
        "C": [0.1, 1.0, 10.0],
        "kernel": ["linear", "rbf"],
        "gamma": ["scale"],
        "class_weight": ["balanced"],
    }],
    "LinearSVC": [{
        "C": [0.01, 0.1, 1.0, 10.0],
        "max_iter": [3000],
        "class_weight": ["balanced"],
    }],
    "NuSVC": [{
        "nu": [0.1, 0.3, 0.5],
        "kernel": ["rbf", "linear"],
        "class_weight": ["balanced"],
    }],
    "KNeighborsClassifier": [{
        "n_neighbors": [3, 5, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "cosine"],
    }],
    "NearestCentroid": [{
        "metric": ["euclidean", "cosine"],
        "shrink_threshold": [None, 0.1, 0.5],
    }],
    "GaussianNB": [{
        "var_smoothing": [1e-11, 1e-9, 1e-7],
    }],
    "BernoulliNB": [{
        "alpha": [0.1, 0.5, 1.0],
        "binarize": [0.0, 0.5],
    }],
    "MultinomialNB": [{
        "alpha": [0.1, 0.5, 1.0, 2.0],
    }],
    "ComplementNB": [{
        "alpha": [0.1, 0.5, 1.0],
        "norm": [False, True],
    }],
    "MLPClassifier": [{
        "hidden_layer_sizes": [(128,), (256,), (128, 64)],
        "activation": ["relu", "tanh"],
        "alpha": [1e-4, 1e-3],
        "max_iter": [300],
    }],
    "LinearDiscriminantAnalysis": [
        {"solver": ["svd"]},
        {"solver": ["lsqr"], "shrinkage": [None, "auto"]},
    ],
    "QuadraticDiscriminantAnalysis": [{
        "reg_param": [0.0, 0.1, 0.5],
    }],
    "LabelPropagation": [{
        "kernel": ["knn"],
        "n_neighbors": [5, 7],
        "max_iter": [500],
    }],
    "LabelSpreading": [{
        "kernel": ["knn"],
        "alpha": [0.2, 0.5],
        "n_neighbors": [5, 7],
        "max_iter": [50],
    }],
}
