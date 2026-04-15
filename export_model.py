import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

print("Loading dataset...")
df = pd.read_csv("healthcare_dataset.csv")

# Preprocessing: Remove duplicates
df.drop_duplicates(inplace=True)

# Preprocessing: Remove outliers in Billing Amount (based on notebook logic)
Q1 = df['Billing Amount'].quantile(0.25)
Q3 = df['Billing Amount'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
df = df[(df['Billing Amount'] >= lower) & (df['Billing Amount'] <= upper)]

# Features selection
# In the notebook, they dropped Name, Doctor, Hospital, and Date columns.
features = ['Age', 'Gender', 'Blood Type', 'Medical Condition', 'Admission Type', 'Medication']
target = 'Test Results'

X = df[features]
y = df[target]

# Encoding categorical variables
encoders = {}
for col in ['Gender', 'Blood Type', 'Medical Condition', 'Admission Type', 'Medication']:
    le = LabelEncoder()
    X.loc[:, col] = le.fit_transform(X[col])
    encoders[col] = le

# Encoding Target
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

# Split and Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Bagging Classifier model...")
model = BaggingClassifier(
    estimator=DecisionTreeClassifier(max_depth=10),
    n_estimators=50,
    random_state=45
)
model.fit(X_train, y_train)

# Save the model and encoders
print("Saving model and encoders...")
with open("healthcare_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("encoders.pkl", "wb") as f:
    pickle.dump({"features": encoders, "target": target_encoder}, f)

print("Done! healthcare_model.pkl and encoders.pkl have been created.")
