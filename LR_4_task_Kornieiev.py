import pandas as pd
import numpy as np
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.model_selection import train_test_split
from IPython.display import Image
import os


training = pd.read_csv("titanic-train.csv")

print("INFO DATASET:")
print(training.info())

print("\nFIRST ROWS:")
print(training.head())

print("\nMISSING VALUES:")
print(training.isnull().sum())

# Gender → 0/1
training["Gender"] = training["Gender"].apply(lambda x: 0 if x == "male" else 1)

# Age fill
mean_age = training["Age"].mean()
training["Age"].fillna(mean_age, inplace=True)

print("\nMean Age used:", mean_age)

columns = ["Fare", "Pclass", "Gender", "Age", "SibSp"]

X = training[columns].values
y = training["Survived"].values

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=0
)

# decision tree
clf = DecisionTreeClassifier(criterion="entropy", max_depth=3)
clf.fit(X_train, y_train)

# evaluation
print("\nTRAIN SCORE:", clf.score(X_train, y_train))
print("TEST SCORE:", clf.score(X_test, y_test))


dot_file = "titanic.dot"

export_graphviz(
    clf,
    out_file=dot_file,
    feature_names=columns,
    class_names=["Died", "Survived"],
    filled=True,
    rounded=True
)

os.system(f"dot -Tpng {dot_file} -o titanic.png")

print("\nTree saved as titanic.png")

# показ дерева (Jupyter)
Image("titanic.png")

testing = pd.read_csv("titanic-test.csv")

print("\nTEST INFO:")
print(testing.info())

# preprocessing
testing["Gender"] = testing["Gender"].apply(lambda x: 0 if x == "male" else 1)
testing["Age"].fillna(testing["Age"].mean(), inplace=True)

X_input = testing[columns].values

predictions = clf.predict(X_input)

target_labels = pd.DataFrame({
    "Est_Survival": predictions,
    "Name": testing["Name"]
})

print("\nPREDICTIONS:")
print(target_labels.head())


all_data = pd.read_csv(
    "titanic_all.csv",
    usecols=["Survived", "Pclass", "Gender", "Age", "SibSp", "Fare", "Name"]
)

all_data["Gender"] = all_data["Gender"].apply(lambda x: 0 if x == "male" else 1)
all_data["Age"].fillna(all_data["Age"].mean(), inplace=True)

X_all = all_data[columns].values
y_all = all_data["Survived"].values

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.4, random_state=0
)

clf2 = DecisionTreeClassifier(criterion="entropy", max_depth=3)
clf2.fit(X_train, y_train)

print("\nFINAL TRAIN SCORE:", clf2.score(X_train, y_train))
print("FINAL TEST SCORE:", clf2.score(X_test, y_test))

testing_results = pd.merge(
    target_labels,
    all_data[["Name", "Survived"]],
    on="Name"
)

acc = np.sum(
    testing_results["Est_Survival"] == testing_results["Survived"]
) / len(testing_results)

print("\nACCURACY ON TEST DATA:", acc)
