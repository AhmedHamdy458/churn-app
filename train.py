"""EDA + comparison of all models + tuning + saving the best one.  Run: python train.py"""
import os, json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, VotingClassifier, StackingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import *
from sklearn.inspection import permutation_importance
from utils import clean

os.makedirs("outputs/eda", exist_ok=True)
df = clean(pd.read_csv("data/churn.csv"))
y = (df.pop("Churn") == "Yes").astype(int)
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in df.columns if c not in num]

# ---------- EDA ----------
def save(name):
    plt.tight_layout(); plt.savefig(f"outputs/eda/{name}.png", dpi=110); plt.close()
full = df.assign(Churn=y)
sns.countplot(x=y); plt.title("Churn distribution"); save("01_target")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip(ax, num): sns.histplot(full, x=c, hue="Churn", ax=a, element="step")
save("02_numeric")
fig, ax = plt.subplots(4, 4, figsize=(20, 16))
for a, c in zip(ax.flat, cat):
    full.groupby(c)["Churn"].mean().plot.barh(ax=a, title=f"Churn rate by {c}"); a.set_ylabel("")
save("03_categorical")
sns.heatmap(full[num + ["Churn"]].corr(), annot=True, cmap="coolwarm"); save("04_correlation")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip(ax, num): sns.boxplot(full, x="Churn", y=c, ax=a)
save("05_boxplots")

# ---------- Models ----------
Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
prep = ColumnTransformer([("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
pipe = lambda m: Pipeline([("prep", prep), ("model", m)])
lr = LogisticRegression(max_iter=3000)
rf = RandomForestClassifier(300, min_samples_leaf=5, random_state=42)
gb = GradientBoostingClassifier(random_state=42)
models = {
 "Logistic Regression": lr, "Logistic (balanced)": LogisticRegression(max_iter=3000, class_weight="balanced"),
 "Ridge": RidgeClassifier(), "SGD": SGDClassifier(loss="log_loss", random_state=42),
 "KNN": KNeighborsClassifier(35), "Gaussian NB": GaussianNB(), "Bernoulli NB": BernoulliNB(),
 "LDA": LinearDiscriminantAnalysis(), "QDA": QuadraticDiscriminantAnalysis(reg_param=0.1),
 "SVM (RBF)": SVC(), "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
 "Random Forest": rf, "Extra Trees": ExtraTreesClassifier(300, min_samples_leaf=5, random_state=42),
 "Bagging": BaggingClassifier(n_estimators=100, max_samples=0.5, random_state=42),
 "AdaBoost": AdaBoostClassifier(random_state=42), "Gradient Boosting": gb,
 "Hist Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.03, random_state=42),
 "Neural Net (MLP)": MLPClassifier((32,), alpha=1.0, max_iter=1000, random_state=42),
 "Voting": VotingClassifier([("lr", lr), ("rf", rf), ("gb", gb)], voting="soft"),
 "Stacking": StackingClassifier([("lr", lr), ("rf", rf), ("gb", gb)], final_estimator=LogisticRegression()),
}
for module, cls, kw in [("xgboost", "XGBClassifier", dict(n_estimators=300, learning_rate=0.02, max_depth=3)),
                        ("lightgbm", "LGBMClassifier", dict(n_estimators=300, learning_rate=0.01, num_leaves=15, verbose=-1)),
                        ("catboost", "CatBoostClassifier", dict(iterations=400, learning_rate=0.02, depth=4, verbose=0))]:
    try: models[cls.replace("Classifier", "")] = getattr(__import__(module), cls)(**kw)
    except Exception as e: print(f"skip {module}: {e}")

cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []; cache = "outputs/cv_cache.csv"
if os.path.exists(cache): rows = pd.read_csv(cache).to_dict("records")
done = {r["model"] for r in rows}
for name, m in models.items():
    if name in done: continue
    s = cross_validate(pipe(m), Xtr, ytr, cv=cv, n_jobs=-1, scoring=["roc_auc", "accuracy", "f1", "precision", "recall"])
    rows.append({"model": name, **{k[5:]: v.mean() for k, v in s.items() if k.startswith("test_")}})
    print(rows[-1]["model"], round(rows[-1]["roc_auc"], 4), flush=True)
    pd.DataFrame(rows).to_csv(cache, index=False)
res = pd.DataFrame(rows)

# ---------- Tuning ----------
grids = {
 "Logistic Regression": {"model__C": np.logspace(-2, 2, 20)},
 "Gradient Boosting": {"model__n_estimators": [50,100,200], "model__learning_rate": [0.02,0.05,0.1], "model__max_depth": [2,3]},
 "Random Forest": {"model__min_samples_leaf": [3,5,10,20], "model__max_features": ["sqrt",0.3,0.5]},
}
estimators = {n: pipe(m) for n, m in models.items()}
for n, g in grids.items():
    search = RandomizedSearchCV(pipe(models[n]), g, n_iter=4, n_jobs=-1, scoring="roc_auc", cv=cv, random_state=42).fit(Xtr, ytr)
    tn = n + " (tuned)"; estimators[tn] = search.best_estimator_
    s = cross_validate(estimators[tn], Xtr, ytr, cv=cv, n_jobs=-1, scoring=["roc_auc","accuracy","f1","precision","recall"])
    res.loc[len(res)] = {"model": tn, **{k[5:]: v.mean() for k, v in s.items() if k.startswith("test_")}}
res = res.sort_values("roc_auc", ascending=False).reset_index(drop=True)
res.to_csv("outputs/model_comparison.csv", index=False)

# ---------- Best model (chosen by CV only; test set used once) ----------
best_name = res.model[0]; best = estimators[best_name]
method = "predict_proba" if hasattr(best, "predict_proba") else "decision_function"
if method != "predict_proba":
    from sklearn.calibration import CalibratedClassifierCV
    best = CalibratedClassifierCV(best, cv=5)
oof = cross_val_predict(best, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
ths = np.arange(0.15, 0.70, 0.01)
th = float(ths[np.argmax([f1_score(ytr, oof >= t) for t in ths])])
best.fit(Xtr, ytr)
p = best.predict_proba(Xte)[:, 1]; pred = p >= th
metrics = {"model": best_name, "threshold": th, "roc_auc": roc_auc_score(yte, p), "accuracy": accuracy_score(yte, pred),
           "precision": precision_score(yte, pred), "recall": recall_score(yte, pred), "f1": f1_score(yte, pred)}
json.dump(metrics, open("outputs/metrics.json", "w"), indent=2)
ConfusionMatrixDisplay.from_predictions(yte, pred); save("06_confusion_matrix")
RocCurveDisplay.from_predictions(yte, p); save("07_roc_curve")
imp = permutation_importance(best, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=42)
pd.Series(imp.importances_mean, index=Xte.columns).sort_values().plot.barh(figsize=(8, 7), title="Feature importance"); save("08_importance")
joblib.dump({"model": best, "threshold": th, "columns": list(df.columns)}, "outputs/best_model.joblib")
print(res.round(4).to_string()); print(metrics)
