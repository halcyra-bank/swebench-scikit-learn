import sys
import traceback
from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_predict

X, Y = make_multilabel_classification()

mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
print("Testing cross_val_predict with method='predict_proba'...")
try:
    pred_proba = cross_val_predict(mo_lda, X, Y, cv=5, method='predict_proba')
    print("Success!")
    print("Type:", type(pred_proba))
    if hasattr(pred_proba, 'shape'):
        print("Shape:", pred_proba.shape)
    elif isinstance(pred_proba, list):
        print("Is list with length:", len(pred_proba))
        if len(pred_proba) > 0:
            print("First element type:", type(pred_proba[0]))
            if hasattr(pred_proba[0], 'shape'):
                print("First element shape:", pred_proba[0].shape)
except Exception as e:
    print(f"Error: {e}")
    print("\nFull traceback:")
    traceback.print_exc()
    sys.exit(1)
