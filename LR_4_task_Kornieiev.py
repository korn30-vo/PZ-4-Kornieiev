import pandas as pd
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.model_selection import train_test_split
import os

training = pd.read_csv("titanic-train.csv")

print(training.info())
print(training.head())

training["Gender"] = training["Gender"].apply(lambda x: 0 if x == "male" else 1)

training["Age"] = training["Age"].fillna(training["Age"].mean())

columns = ["Fare", "Pclass", "Gender", "Age", "SibSp"]

X = training[columns].values
y = training["Survived"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=0
)

clf = DecisionTreeClassifier(criterion="entropy", max_depth=3)
clf.fit(X_train, y_train)

print("Train score:", clf.score(X_train, y_train))
print("Test score:", clf.score(X_test, y_test))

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

print("Готово: дерево створено (titanic.png)")
