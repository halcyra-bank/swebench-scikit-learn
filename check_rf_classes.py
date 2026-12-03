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

print("Has classes_:", hasattr(est, 'classes_'))
print("Has estimators_:", hasattr(est, 'estimators_'))
if hasattr(est, 'estimators_'):
    print("Number of estimators:", len(est.estimators_))
    print("First estimator has classes_:", hasattr(est.estimators_[0], 'classes_'))
if hasattr(est, 'classes_'):
    print("classes_:", est.classes_)
    print("classes_ type:", type(est.classes_))
    print("classes_ length:", len(est.classes_))
    print("classes_[0]:", est.classes_[0])
    print("classes_[0] type:", type(est.classes_[0]))
