import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/uber_data.csv")

print("Initial Missing Values:\n", df.isnull().sum())


drop_cols = ["trip_id", "driver_id", "customer_id"]
df = df.drop(columns=drop_cols, errors="ignore")

df_standard = df.copy()

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(exclude=np.number).columns

num_imputer = SimpleImputer(strategy="mean")
df_standard[num_cols] = num_imputer.fit_transform(df_standard[num_cols])

cat_imputer = SimpleImputer(strategy="most_frequent")
df_standard[cat_cols] = cat_imputer.fit_transform(df_standard[cat_cols])


for col in ["pickup_lat", "pickup_lon", "drop_lat", "drop_lon"]:
    if col in df.columns:
        centroid = df[col].mean()
        df[col] = df[col].fillna(centroid)


df_encoded = df.copy()
label_encoders = {}

for col in df_encoded.columns:
    if df_encoded[col].dtype == "object":
        le = LabelEncoder()
        df_encoded[col] = df_encoded[col].astype(str)
        df_encoded[col] = le.fit_transform(df_encoded[col])
        label_encoders[col] = le



def get_models(is_classification):
    if is_classification:
        return {
            "Logistic": LogisticRegression(max_iter=200),
            "DecisionTree": DecisionTreeClassifier(),
            "RandomForest": RandomForestClassifier(),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(),
            "NaiveBayes": GaussianNB()
        }
    else:
        return {
            "Linear": LinearRegression(),
            "DecisionTree": DecisionTreeRegressor(),
            "RandomForest": RandomForestRegressor(),
            "KNN": KNeighborsRegressor(),
            "SVR": SVR(),
            "GradientBoost": GradientBoostingRegressor()
        }



df_imputed = df_encoded.copy()

for col in df_encoded.columns:

    if df_encoded[col].isnull().sum() == 0:
        continue

    print(f"\n🔍 Imputing column: {col}")

    temp_df = df_encoded.copy()

    known = temp_df[temp_df[col].notnull()]
    missing = temp_df[temp_df[col].isnull()]

    if len(missing) == 0 or len(known) < 10:
        print("⚠️ Not enough data → fallback used")
        df_imputed[col] = df_imputed[col].fillna(df_imputed[col].mean())
        continue

    X_train = known.drop(columns=[col])
    y_train = known[col]

    X_pred = missing.drop(columns=[col])

    # Fill NaNs safely
    X_train = X_train.fillna(X_train.mean())
    X_pred = X_pred.fillna(X_train.mean())

    is_classification = len(np.unique(y_train)) < 10

    models = get_models(is_classification)

    best_model = None
    best_score = float("inf") if not is_classification else 0

    for name, model in models.items():
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )

            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)

            if is_classification:
                score = accuracy_score(y_val, preds)
                if score > best_score:
                    best_score = score
                    best_model = model
            else:
                score = mean_squared_error(y_val, preds)
                if score < best_score:
                    best_score = score
                    best_model = model

            print(f"{name} Score: {score}")

        except Exception as e:
            print(f"{name} failed due to {e}")

    # 🚨 CRITICAL FIX
    if best_model is None:
        print("⚠️ All models failed → fallback used")
        if is_classification:
            df_imputed[col] = df_imputed[col].fillna(df_imputed[col].mode()[0])
        else:
            df_imputed[col] = df_imputed[col].fillna(df_imputed[col].mean())
        continue

    print(f"✅ Best model for {col}: {type(best_model).__name__}")

    predicted_values = best_model.predict(X_pred)

    if not is_classification:
        min_val, max_val = y_train.min(), y_train.max()
        predicted_values = np.clip(predicted_values, min_val, max_val)

    df_imputed.loc[df_imputed[col].isnull(), col] = predicted_values



for col, le in label_encoders.items():
    df_imputed[col] = le.inverse_transform(df_imputed[col].astype(int))


if "actual_time" in df_imputed.columns and "predicted_time" in df_imputed.columns:
    df_imputed["delay"] = df_imputed["actual_time"] - df_imputed["predicted_time"]

if "traffic_rate" in df_imputed.columns:
    df_imputed["traffic_rate"] = df_imputed["traffic_rate"].clip(0, 100)

if "driver_rating" in df_imputed.columns:
    df_imputed["driver_rating"] = df_imputed["driver_rating"].clip(1, 5)



print("\n Comparing Standard vs ML Imputation")

for col in num_cols:
    if col in df_imputed.columns:
        try:
            std_error = mean_squared_error(df_standard[col], df_imputed[col])
            print(f"{col}: Standard vs ML MSE = {std_error}")
        except:
            print(f"{col}: comparison skipped")



df_imputed.to_csv("data/final_imputed_data.csv", index=False)

print("\n Advanced Imputation Completed Successfully!")