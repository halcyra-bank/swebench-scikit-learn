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
    print("Success! Shape:", pred_proba.shape if hasattr(pred_proba, 'shape') else type(pred_proba))
except Exception as e:
    print(f"Error: {e}")
    traceback.print_exc()
