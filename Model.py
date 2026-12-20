from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report

File_path='/content/drive/MyDrive/iris_raw_3000.csv'

df=pd.read_csv(File_path,sep=',')
print(df.head())

numeric_specs = {
    "sepal_width": (0.0, 10.0, "mean"),
    "Sepal Length (cm)": (0.0, 12.0, "median"),
    "PetalLength": (0.0, 10.0, "median"),
    "petal width cm": (0.1, 3.0, "median"),
}

for col, (low, high, stat) in numeric_specs.items():
    s = (
        df[col]
        .astype(str)
        .str.strip()
        .str.replace("cm", "", case=False, regex=False)
        .str.strip()
        .str.replace(",", ".", regex=False)
    )
    num = pd.to_numeric(s, errors="coerce")
    valid = (num > low) & (num <= high)
    fill_val = num[valid].mean() if stat == "mean" else num[valid].median()
    df[col] = num.where(valid).fillna(fill_val)

species_clean = (
    df["Species"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace("iris-", "", regex=False)
    .str.replace("iris ", "", regex=False)
    .str.replace("-", "", regex=False)
    .str.strip()
)

species_map = {
    "setosa": "setosa",
    "setos": "setosa",
    "setosas": "setosa",
    "versicolor": "versicolor",
    "versicolour": "versicolor",
    "versicolr": "versicolor",
    "virginica": "virginica",
    "virginic": "virginica",
    "virginicas": "virginica",
}

df["Species"] = species_clean.replace(species_map)

X=df.drop(columns=["Species"])
y=df["Species"]

X_train,X_val,y_train,y_val= train_test_split(X,y,test_size=0.2,random_state=42)

import sys

# Purge sklearn modules from the sys.modules cache to force a completely clean re-import
to_remove = [name for name in sys.modules if name.startswith('sklearn')]
for name in to_remove:
    del sys.modules[name]

# Perform a completely fresh import
from sklearn.linear_model import LogisticRegression

# Properly instantiate and train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Generate predictions on the validation set
predictions = model.predict(X_val)

# Print metrics
print("Accuracy:", accuracy_score(y_val, predictions))
print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))
print("\nClassification Report:")
print(classification_report(y_val, predictions))
