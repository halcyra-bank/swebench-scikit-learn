from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_predict

X, Y = make_multilabel_classification()
mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())

print("Testing all methods with MultiOutputClassifier:")
print("\n1. predict:")
try:
    pred = cross_val_predict(mo_lda, X, Y, cv=5, method='predict')
    print(f"   Success! Shape: {pred.shape}")
except Exception as e:
    print(f"   Error: {e}")

print("\n2. predict_proba:")
try:
    pred_proba = cross_val_predict(mo_lda, X, Y, cv=5, method='predict_proba')
    print(f"   Success! Type: {type(pred_proba)}, Length: {len(pred_proba) if isinstance(pred_proba, list) else 'N/A'}")
    if isinstance(pred_proba, list) and len(pred_proba) > 0:
        print(f"   First element shape: {pred_proba[0].shape}")
except Exception as e:
    print(f"   Error: {e}")

print("\n3. decision_function:")
try:
    pred_dec = cross_val_predict(mo_lda, X, Y, cv=5, method='decision_function')
    print(f"   Success! Type: {type(pred_dec)}, Length: {len(pred_dec) if isinstance(pred_dec, list) else 'N/A'}")
    if isinstance(pred_dec, list) and len(pred_dec) > 0:
        print(f"   First element shape: {pred_dec[0].shape}")
except Exception as e:
    print(f"   Error: {e}")

print("\nAll method tests completed!")
