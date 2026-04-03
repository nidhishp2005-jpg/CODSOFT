import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
# --- FIXED IMPORTS ---
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# --- STEP 1: LOAD & CLEAN ---
print("1. Loading data...")
df = pd.read_csv('Churn_Modelling.csv')
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

# --- STEP 2: ENCODING ---
print("2. Encoding categories...")
df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})
df = pd.get_dummies(df, columns=['Geography'], drop_first=True)

# --- STEP 3: SPLITTING ---
X = df.drop('Exited', axis=1)
y = df['Exited']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- STEP 4: SCALING ---
cols_to_scale = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
scaler = StandardScaler()
X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

# --- STEP 5: TRAINING ---
print("5. Training AI Model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- STEP 6: ACCURACY & FACTORS ---
predictions = model.predict(X_test)
print("\n" + "="*30)
print(f"FINAL ACCURACY: {accuracy_score(y_test, predictions) * 100:.2f}%")
print("="*30)

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n--- TOP REASONS FOR CHURN ---")
print(importances.head(5))

# --- STEP 7: VISUALIZING THE RESULTS (The Fix) ---
print("\nGenerating Confusion Matrix chart...")
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted (0=Stay, 1=Left)')
plt.ylabel('Actual (0=Stay, 1=Left)')
plt.title('Churn Prediction Confusion Matrix')
# This will save the image to your folder and try to pop it up
plt.savefig('churn_results.png') 
print("Chart saved as 'churn_results.png' in your folder.")
plt.show()