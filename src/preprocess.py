import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_and_preprocess(data_path):
    df = pd.read_csv(data_path)

    X = df.drop("CarbonEmission", axis=1)
    y = df["CarbonEmission"]

    categorical_features = X.select_dtypes(include=["object"]).columns
    numerical_features = X.select_dtypes(include=["int64", "float64"]).columns

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                max_categories=10,       # 🔹 IMPORTANT
                sparse_output=False      # 🔹 IMPORTANT (sklearn >=1.2)
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )

    return X, y, preprocessor
