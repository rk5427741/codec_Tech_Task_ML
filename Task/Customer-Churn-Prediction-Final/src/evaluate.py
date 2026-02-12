
import joblib
from sklearn.metrics import classification_report, confusion_matrix
from src.preprocess import load_and_preprocess

def evaluate(data_path):
    _, X_test, _, y_test = load_and_preprocess(data_path, save_objects=False)

    model = joblib.load("models/churn_model.pkl")
    preds = model.predict(X_test)

    print(classification_report(y_test, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
