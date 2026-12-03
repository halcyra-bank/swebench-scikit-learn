from sklearn.datasets import make_multilabel_classification
from sklearn.ensemble import RandomForestClassifier

class RFWithDecisionFunction(RandomForestClassifier):
    def decision_function(self, X):
        probs = self.predict_proba(X)
        msg = "This helper should only be used on multioutput-multiclass tasks"
        assert isinstance(probs, list), msg
        probs = [p[:, -1] if p.shape[1] == 2 else p for p in probs]
        return probs

X, y = make_multilabel_classification(n_samples=100, n_labels=3, n_classes=4, n_features=5, random_state=42)
y[:, 0] += y[:, 1]

est = RFWithDecisionFunction(n_estimators=5, random_state=0)
est.fit(X, y)

print("classes_:", est.classes_)
print("classes_[0]:", est.classes_[0])
print("classes_[1]:", est.classes_[1])
print("classes_[2]:", est.classes_[2])
print("classes_[3]:", est.classes_[3])
