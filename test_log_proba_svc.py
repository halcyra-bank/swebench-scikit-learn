from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_predict

X, Y = make_multilabel_classification()
mo_svc = MultiOutputClassifier(SVC(kernel='linear', probability=True))

print("Testing predict_log_proba with MultiOutputClassifier:")
try:
    pred_log_proba = cross_val_predict(mo_svc, X, Y, cv=5, method='predict_log_proba')
    print(f"   Success! Type: {type(pred_log_proba)}, Length: {len(pred_log_proba) if isinstance(pred_log_proba, list) else 'N/A'}")
    if isinstance(pred_log_proba, list) and len(pred_log_proba) > 0:
        print(f"   First element shape: {pred_log_proba[0].shape}")
except Exception as e:
    print(f"   Error: {e}")
    import traceback
    traceback.print_exc()
