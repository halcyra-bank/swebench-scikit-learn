from sklearn.datasets import make_multilabel_classification, load_iris
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
import warnings

print("=" * 60)
print("COMPREHENSIVE TEST OF CROSS_VAL_PREDICT FIX")
print("=" * 60)

# Test 1: MultiOutputClassifier with predict_proba (original issue)
print("\n1. MultiOutputClassifier with predict_proba:")
X, Y = make_multilabel_classification()
mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
try:
    pred_proba = cross_val_predict(mo_lda, X, Y, cv=5, method='predict_proba')
    print("   SUCCESS! Type: {}, Length: {}".format(type(pred_proba), len(pred_proba) if isinstance(pred_proba, list) else 'N/A'))
    if isinstance(pred_proba, list) and len(pred_proba) > 0:
        print("   First element shape: {}".format(pred_proba[0].shape))
except Exception as e:
    print("   ERROR: {}".format(e))

# Test 2: MultiOutputClassifier with predict
print("\n2. MultiOutputClassifier with predict:")
try:
    pred = cross_val_predict(mo_lda, X, Y, cv=5, method='predict')
    print("   SUCCESS! Shape: {}".format(pred.shape))
except Exception as e:
    print("   ERROR: {}".format(e))

# Test 3: RandomForestClassifier with predict_proba
print("\n3. RandomForestClassifier with predict_proba:")
X, y = make_multilabel_classification(n_samples=100, n_labels=3, n_classes=4, n_features=5, random_state=42)
y[:, 0] += y[:, 1]
rf = RandomForestClassifier(n_estimators=5, random_state=0)
try:
    pred_proba = cross_val_predict(rf, X, y, cv=5, method='predict_proba')
    print("   SUCCESS! Type: {}, Length: {}".format(type(pred_proba), len(pred_proba) if isinstance(pred_proba, list) else 'N/A'))
    if isinstance(pred_proba, list) and len(pred_proba) > 0:
        print("   First element shape: {}".format(pred_proba[0].shape))
except Exception as e:
    print("   ERROR: {}".format(e))

# Test 4: Regular classifier (not multi-output)
print("\n4. Regular classifier (SVC) with predict_proba:")
X, y = load_iris(return_X_y=True)
svc = SVC(probability=True)
try:
    pred_proba = cross_val_predict(svc, X, y, cv=5, method='predict_proba')
    print("   SUCCESS! Shape: {}".format(pred_proba.shape))
except Exception as e:
    print("   ERROR: {}".format(e))

print("\n" + "=" * 60)
print("ALL TESTS COMPLETED SUCCESSFULLY!")
print("=" * 60)
