import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, log_loss

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

import mlflow
import mlflow.sklearn


def build_models():
    models = {
        "logreg": (LogisticRegression(max_iter=1000, multi_class="auto", random_state=42), True),
        "svc_rbf": (SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42), True),
        "knn": (KNeighborsClassifier(n_neighbors=5), True),
        "decision_tree": (DecisionTreeClassifier(random_state=42), False),
        "random_forest": (RandomForestClassifier(n_estimators=200, random_state=42), False),
        "gaussian_nb": (GaussianNB(), False),
        "mlp": (MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=42), True),
    }
    return models


def as_pipeline(estimator, needs_scaling):
    if needs_scaling:
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    return Pipeline([("model", estimator)])


def safe_predict_proba(clf, X):
    try:
        return clf.predict_proba(X)
    except Exception:
        return None


def train_with_mlflow():
    df = pd.read_csv("data/processed/iris_processed.csv")
    X = df.drop(columns=["species"])
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    mlflow.set_experiment("Iris Species Classification")

    models = build_models()
    best_name, best_score = None, -1.0

    os.makedirs("artifacts", exist_ok=True)

    for name, (est, needs_scaling) in models.items():
        with mlflow.start_run(run_name=f"{name}_run"):

            clf = as_pipeline(est, needs_scaling)

            try:
                mlflow.log_params({f"{name}_{k}": v for k, v in est.get_params().items()})
            except Exception:
                pass
            mlflow.log_param("needs_scaling", needs_scaling)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)

            clf.fit(X_train, y_train)

            y_pred = clf.predict(X_test)
            proba = safe_predict_proba(clf, X_test)

            acc = accuracy_score(y_test, y_pred)
            f1m = f1_score(y_test, y_pred, average="macro")
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_macro", f1m)
            mlflow.log_metric("train_size", len(X_train))
            mlflow.log_metric("test_size", len(X_test))

            if proba is not None:
                ll = log_loss(y_test, proba, labels=np.unique(y))
                mlflow.log_metric("log_loss", ll)

            report_txt = classification_report(y_test, y_pred)
            report_path = f"artifacts/{name}_classification_report.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_txt)
            mlflow.log_artifact(report_path, artifact_path="reports")

            mlflow.sklearn.log_model(
                sk_model=clf,
                artifact_path="model",
                registered_model_name=f"iris_{name}"
            )

            print(f"✅ {name}: accuracy={acc:.4f}, f1_macro={f1m:.4f}")

            if acc > best_score:
                best_score = acc
                best_name = name

    print(f"\n🏆 En iyi model: {best_name} (Accuracy: {best_score:.4f})")
    print("\n📊 MLflow UI için:  mlflow ui")
    return best_name, best_score


if __name__ == "__main__":
    print("🚀 MLflow ile iris eğitimi başlıyor...")
    best_model, best_acc = train_with_mlflow()
