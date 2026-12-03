from sklearn.datasets import make_multilabel_classification
from sklearn.ensemble import RandomForestClassifier

X, y = make_multilabel_classification(n_samples=100, n_labels=3, n_classes=4, n_features=5, random_state=42)

rf = RandomForestClassifier(n_estimators=5, random_state=0)
rf.fit(X, y)

print("classes_:", rf.classes_)
print("Type:", type(rf.classes_))
print("First element:", rf.classes_[0])
print("First element type:", type(rf.classes_[0]))
print("First element as list:", list(rf.classes_[0]))
