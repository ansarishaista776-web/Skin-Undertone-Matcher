import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from modules.undertone_prediction import make_features

data = pd.read_csv("dataset/skin_samples.csv")
X = make_features(data)

for target in ["depth", "undertone"]:
    print(f"\n===== {target.upper()} =====")
    encoder = LabelEncoder()  # text labels -> numbers
    y = encoder.fit_transform(data[target])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, random_state=42),
    }

    scores = {}
    for name, model in models.items():
        # Choose using training data only; test data stays unseen
        scores[name] = cross_val_score(model, X_train, y_train, cv=5).mean()
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predicted, average="macro")
        print(f"{name:14} CV={scores[name]:.3f} "
              f"Accuracy={accuracy_score(y_test, predicted):.3f} "
              f"Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}")

    best = max(scores, key=scores.get)
    print("Best model:", best)
    matrix = confusion_matrix(y_test, models[best].predict(X_test))
    print(pd.DataFrame(matrix, index=encoder.classes_, columns=encoder.classes_))

    joblib.dump({"model": models[best], "classes": encoder.classes_},
                f"models/{target}_model.pkl")

print("\nModels saved in the models folder.")