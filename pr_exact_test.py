# Exact code from the PR description
from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_predict

X, Y = make_multilabel_classification()

mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
pred = cross_val_predict(mo_lda, X, Y, cv=5) # Works fine
print("predict: SUCCESS! Shape:", pred.shape)

pred_proba =  cross_val_predict(mo_lda, X, Y, cv=5, method='predict_proba') # Should work now
print("predict_proba: SUCCESS! Type:", type(pred_proba), "Length:", len(pred_proba) if isinstance(pred_proba, list) else 'N/A')
if isinstance(pred_proba, list) and len(pred_proba) > 0:
    print("  First element shape:", pred_proba[0].shape)

print("\nThe issue described in the PR has been FIXED!")
