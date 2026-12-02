import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/raw/koi.csv", comment="#")
labelled = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
y = (labelled["koi_disposition"] == "CONFIRMED").astype(int)

# Measurements only. The false-positive flags already decide the label.
features = [
    "koi_period", "koi_duration", "koi_depth", "koi_prad",
    "koi_teq", "koi_insol", "koi_model_snr", "koi_impact",
    "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag",
]
names = {
    "koi_period": "orbital period",
    "koi_duration": "transit duration",
    "koi_depth": "dip depth",
    "koi_prad": "planet radius",
    "koi_teq": "equilibrium temperature",
    "koi_insol": "insolation",
    "koi_model_snr": "signal to noise",
    "koi_impact": "impact parameter",
    "koi_steff": "star temperature",
    "koi_slogg": "star surface gravity",
    "koi_srad": "star radius",
    "koi_kepmag": "star brightness",
}

X_train, X_test, y_train, y_test = train_test_split(
    labelled[features], y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train {len(X_train):,}   Test {len(X_test):,}")
print(f"Confirmed planets are {y.mean():.0%} of the labelled rows.")

def report(name, pred):
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    print(f"\n{name}")
    print(f"  right on {(tn + tp) / len(y_test):.0%} of test rows")
    print(f"  caught {tp} of {tp + fn} planets, missed {fn}")
    print(f"  called {fp} false positives a planet")

report("Always say false positive", [0] * len(y_test))

logistic = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
])
logistic.fit(X_train, y_train)
report("Logistic regression", logistic.predict(X_test))

forest = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=42
    )),
])
forest.fit(X_train, y_train)
report("Random forest", forest.predict(X_test))

used = pd.Series(
    forest.named_steps["model"].feature_importances_, index=features
).sort_values(ascending=False)
print("\nWhat the forest used most:")
for col, share in used.head(5).items():
    print(f"  {names[col]:28} {share:.0%}")