
import logging
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from src.preprocess import load_and_preprocess

logging.basicConfig(level=logging.INFO)

def train_models(data_path):
    X_train, X_test, y_train, y_test = load_and_preprocess(data_path)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "DecisionTree": DecisionTreeClassifier(),
        "MLP": MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500)
    }

    best_model = None
    best_score = 0
    best_name = ""

    for name, model in models.items():
        logging.info(f"Training {name}")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        score = f1_score(y_test, preds)

        logging.info(f"{name} F1 Score: {score:.4f}")

        if score > best_score:
            best_score = score
            best_model = model
            best_name = name

    joblib.dump(best_model, "models/churn_model.pkl")
    logging.info(f"Best model saved: {best_name}")
