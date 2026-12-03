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
    print("Success! Type:", type(pred_proba))
    if isinstance(pred_proba, list):
        print("Length:", len(pred_proba))
        print("Shape of first:", pred_proba[0].shape)
except Exception as e:
    print(f"Error: {e}")
    traceback.print_exc()
