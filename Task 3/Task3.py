# Task 3: Forest Cover Type Classification (Beginner Version)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load Dataset
df = pd.read_csv(r"c:\Users\dell\OneDrive\Desktop\Machine learning track\Task 3\covtype.csv")

print("Dataset Shape:", df.shape)

# ✅ Step 2: Use a smaller sample for faster training
df_sample = df.sample(50000, random_state=42)   # only 50k rows instead of 581k

X = df_sample.drop("Cover_Type", axis=1)
y = df_sample["Cover_Type"] - 1   # Shift labels from 1–7 to 0–6 (for XGBoost)

# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =============================
# RANDOM FOREST CLASSIFIER
# =============================
print("\nTraining Random Forest...")
rf_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)  # fewer trees
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, rf_pred))
print("\nClassification Report (Random Forest):\n", classification_report(y_test, rf_pred))

# Confusion Matrix - Random Forest
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, rf_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.show()


# =============================
# XGBOOST CLASSIFIER (Bonus, Light Version)
# =============================
from xgboost import XGBClassifier

print("\nTraining XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=50,       # fewer trees
    learning_rate=0.1,
    max_depth=6,           # shallower trees
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    tree_method="hist"     # faster training
)
xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

print("\nXGBoost Accuracy:", accuracy_score(y_test, xgb_pred))
print("\nClassification Report (XGBoost):\n", classification_report(y_test, xgb_pred))

# Confusion Matrix - XGBoost
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, xgb_pred), annot=True, fmt="d", cmap="Greens")
plt.title("Confusion Matrix - XGBoost")
plt.show()
