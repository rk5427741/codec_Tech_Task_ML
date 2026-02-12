
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

def load_and_preprocess(path, save_objects=True):
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])
    df.fillna(df.median(numeric_only=True), inplace=True)

    X = df.drop("Churn", axis=1)
    y = df["Churn"].map({"No":0,"Yes":1})

    cat_cols = X.select_dtypes(include="object").columns
    num_cols = X.select_dtypes(exclude="object").columns

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat = encoder.fit_transform(X[cat_cols])
    X_cat = pd.DataFrame(X_cat, columns=encoder.get_feature_names_out(cat_cols))

    scaler = StandardScaler()
    X_num = pd.DataFrame(scaler.fit_transform(X[num_cols]), columns=num_cols)

    X_processed = pd.concat([X_num, X_cat], axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )

    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)


    import os

    os.makedirs("models", exist_ok=True)

    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoder, "models/encoder.pkl")
    joblib.dump(X_processed.columns.tolist(), "models/features.pkl")


    return X_train_res, X_test, y_train_res, y_test
