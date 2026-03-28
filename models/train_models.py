import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

df = pd.read_csv("data/featured_data.csv")

# Encode target
le = LabelEncoder()
df["delay_reason"] = le.fit_transform(df["delay_reason"])

X = df.drop(columns=["delay_reason"])
y = df["delay_reason"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

models = {
    "Logistic": LogisticRegression(),
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier(),
    "GradientBoost": GradientBoostingClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "NaiveBayes": GaussianNB(),
    "XGBoost": XGBClassifier()
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"{name}: {acc}")

print("\n🚀 MODEL TRAINING STARTED\n")

print("📊 Dataset Shape:", df.shape)

print("\n🔍 Target Distribution:")
print(df["delay_reason"].value_counts())

best_model = max(results, key=results.get)


print("Best Model:", best_model)

print("\n📈 MODEL PERFORMANCE:")
for k, v in results.items():
    print(f"{k}: {v}")
print(classification_report(y_test, preds))
print("\n🏆 BEST MODEL:", best_model)