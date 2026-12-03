from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_predict
from sklearn.svm import SVC

print("Test 1: MultiOutputClassifier with predict_proba")
X, Y = make_multilabel_classification()
mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
pred_proba = cross_val_predict(mo_lda, X, Y, cv=5, method='predict_proba')
print(f"  Success! Type: {type(pred_proba)}, Length: {len(pred_proba) if isinstance(pred_proba, list) else 'N/A'}")
print(f"  First element shape: {pred_proba[0].shape if isinstance(pred_proba, list) and len(pred_proba) > 0 else 'N/A'}")

print("\nTest 2: MultiOutputClassifier with predict")
pred = cross_val_predict(mo_lda, X, Y, cv=5, method='predict')
print(f"  Success! Type: {type(pred)}, Shape: {pred.shape if hasattr(pred, 'shape') else 'N/A'}")

print("\nTest 3: Regular classifier (not multi-output)")
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
svc = SVC(probability=True)
pred_proba = cross_val_predict(svc, X, y, cv=5, method='predict_proba')
print(f"  Success! Type: {type(pred_proba)}, Shape: {pred_proba.shape if hasattr(pred_proba, 'shape') else 'N/A'}")

print("\nAll tests passed!")
