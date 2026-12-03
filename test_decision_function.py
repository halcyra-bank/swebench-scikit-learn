from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_predict

X, Y = make_multilabel_classification()
mo_svc = MultiOutputClassifier(SVC(kernel='linear', probability=True))

print("Testing decision_function with MultiOutputClassifier:")
try:
    pred_dec = cross_val_predict(mo_svc, X, Y, cv=5, method='decision_function')
    print(f"   Success! Type: {type(pred_dec)}, Length: {len(pred_dec) if isinstance(pred_dec, list) else 'N/A'}")
    if isinstance(pred_dec, list) and len(pred_dec) > 0:
        print(f"   First element shape: {pred_dec[0].shape}")
except Exception as e:
    print(f"   Error: {e}")
    import traceback
    traceback.print_exc()
