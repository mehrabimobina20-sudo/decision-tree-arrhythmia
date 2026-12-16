"""Train and evaluate the Decision Tree model from the bundled Excel dataset."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).parent
df = pd.read_excel(ROOT / "data" / "arrhythmia_dataset.xlsx")
target = "arrhythmia"
features = [c for c in df.columns if c not in ["patient_id", target]]
X = df[features].apply(pd.to_numeric, errors="coerce")
y = df[target].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
search = GridSearchCV(
    DecisionTreeClassifier(random_state=42, class_weight="balanced"),
    {"max_depth":[3,4,5,6,8,None], "min_samples_leaf":[5,10,20,30], "criterion":["gini","entropy"]},
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring="f1", n_jobs=-1
)
search.fit(X_train, y_train)
model = search.best_estimator_
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred, zero_division=0)),
    "recall": float(recall_score(y_test, pred, zero_division=0)),
    "f1": float(f1_score(y_test, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, prob)),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "best_params": search.best_params_,
    "rows": int(len(df)), "positive_count": int(y.sum()), "negative_count": int((y == 0).sum())
}
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model":model, "features":features, "medians":X.median().to_dict()}, ROOT / "models" / "decision_tree.joblib")
(ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(metrics, ensure_ascii=False, indent=2))
