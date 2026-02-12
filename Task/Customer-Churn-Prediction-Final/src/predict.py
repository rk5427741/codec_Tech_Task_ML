
import joblib
import pandas as pd

def predict(input_df):
    model = joblib.load("models/churn_model.pkl")
    preds = model.predict(input_df)
    probs = model.predict_proba(input_df)[:,1]
    return preds, probs
