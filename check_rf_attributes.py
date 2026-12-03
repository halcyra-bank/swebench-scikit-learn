from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_multilabel_classification

X, y = make_multilabel_classification(n_samples=100, n_labels=3, n_classes=4, n_features=5, random_state=42)

class RFWithDecisionFunction(RandomForestClassifier):
    def decision_function(self, X):
        probs = self.predict_proba(X)
        msg = "This helper should only be used on multioutput-multiclass tasks"
        assert isinstance(probs, list), msg
        probs = [p[:, -1] if p.shape[1] == 2 else p for p in probs]
        return probs

rf = RFWithDecisionFunction(n_estimators=5, random_state=0)
rf.fit(X, y)

print("Has classes_:", hasattr(rf, 'classes_'))
print("Has estimators_:", hasattr(rf, 'estimators_'))
if hasattr(rf, 'classes_'):
    print("classes_:", rf.classes_)
    print("classes_ shape:", rf.classes_.shape)
