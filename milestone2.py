import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

data = pd.read_csv("train.csv")
print(data.shape)
print(data.isnull().sum().sum())
print(data.duplicated().sum())
print(data["price_range"].value_counts())

x = data.drop("price_range", axis=1)
y = data["price_range"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "LDA": LinearDiscriminantAnalysis(),
    "MLP": MLPClassifier(max_iter=1000, random_state=42),
}

rows = []
for name in models:
    model = models[name]
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    acc = accuracy_score(y_test, pred)
    pre = precision_score(y_test, pred, average="macro")
    rec = recall_score(y_test, pred, average="macro")
    f1 = f1_score(y_test, pred, average="macro")
    rows.append([name, acc, pre, rec, f1])

before = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
print(before.sort_values("Accuracy", ascending=False))


grids = {
    "Logistic Regression": {"C": [1, 10, 100, 1000, 10000]},
    "SVM": {"C": [1, 10, 100], "kernel": ["linear", "rbf"]},
    "KNN": {"n_neighbors": [3, 5, 7, 11]},
    "Decision Tree": {"max_depth": [3, 5, 10, None]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [None, 10]},
    "Gradient Boosting": {"n_estimators": [100, 200], "max_depth": [2, 3]},
    "AdaBoost": {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0]},
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
    "LDA": {"solver": ["lsqr"], "shrinkage": [None, "auto"]},
    "MLP": {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [0.01, 0.1]},
}

rows = []
best = {}
for name in grids:
    print("tuning", name)
    gs = GridSearchCV(models[name], grids[name], cv=5, scoring="accuracy", n_jobs=-1)
    gs.fit(x_train, y_train)
    pred = gs.predict(x_test)
    acc = accuracy_score(y_test, pred)
    pre = precision_score(y_test, pred, average="macro")
    rec = recall_score(y_test, pred, average="macro")
    f1 = f1_score(y_test, pred, average="macro")
    rows.append([name, acc, pre, rec, f1])
    best[name] = gs

after = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
after = after.sort_values("Accuracy", ascending=False)
print(after)

res = after.merge(before, on="Model", suffixes=("_after", "_before"))
res = res.set_index("Model") * 100
res = res.round(2)
res.to_csv("milestone3_results.csv")
print("saved milestone3_results.csv")

# the best model is chosen by cross-validation score (training data only)
cv_scores = {n: best[n].best_score_ for n in best}
print("\nCross-validation scores:")
for n, s in sorted(cv_scores.items(), key=lambda kv: kv[1], reverse=True):
    print(f"  {n}: {s:.4f}")

best_name = max(cv_scores, key=cv_scores.get)
print("\nBest model (by CV):", best_name)
print(best[best_name].best_params_)

# the test set is only used for the final evaluation
y_pred = best[best_name].predict(x_test)
print(classification_report(y_test, y_pred))

plt.figure()
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion matrix - " + best_name)
plt.show()

plot = after.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"])
plt.figure(figsize=(14, 6))
sns.barplot(x="Model", y="value", hue="variable", data=plot)
plt.xticks(rotation=40)
plt.title("Models after tuning")
plt.tight_layout()
plt.show()
