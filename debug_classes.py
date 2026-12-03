from sklearn.datasets import make_multilabel_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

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
print("Type:", type(est.classes_))
print("Length:", len(est.classes_))
print("First element:", est.classes_[0])
print("First element type:", type(est.classes_[0]))

# Test predict_proba
probs = est.predict_proba(X[:5])
print("\npredict_proba output:")
print("Type:", type(probs))
print("Is list:", isinstance(probs, list))
print("Length:", len(probs))
print("First element shape:", probs[0].shape)
