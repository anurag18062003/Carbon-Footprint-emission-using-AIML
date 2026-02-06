import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from preprocess import load_and_preprocess

DATA_PATH = "../data/carbon_emission.csv"
MODEL_PATH = "../model/carbon_model.pkl"

X, y, preprocessor = load_and_preprocess(DATA_PATH)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=80,
    max_depth=15,
    min_samples_split=10,
    random_state=42,
    n_jobs=1
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

print("Training started... please wait.")
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

joblib.dump(pipeline, MODEL_PATH)
print("Model saved at:", MODEL_PATH)
