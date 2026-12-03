from sklearn.datasets import make_multilabel_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
import warnings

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

print("Has estimators_:", hasattr(est, 'estimators_'))
if hasattr(est, 'estimators_'):
    print("Number of estimators:", len(est.estimators_))
    print("First estimator has classes_:", hasattr(est.estimators_[0], 'classes_'))
    if hasattr(est.estimators_[0], 'classes_'):
        print("First estimator classes_:", est.estimators_[0].classes_)

print("\nTesting with method='predict_proba':")
try:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pred = cross_val_predict(est, X, y, method='predict_proba', cv=2)
    print("Success!")
    print("Type:", type(pred))
    if isinstance(pred, list):
        print("Length:", len(pred))
        if len(pred) > 0:
            print("First element shape:", pred[0].shape)
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
