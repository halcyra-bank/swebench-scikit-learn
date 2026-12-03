from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X, Y = make_multilabel_classification()

mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
mo_lda.fit(X, Y)

# Test predict_proba on the full dataset
predictions = mo_lda.predict_proba(X)
print("Type of predictions:", type(predictions))
print("Is list:", isinstance(predictions, list))
if isinstance(predictions, list):
    print("Number of outputs:", len(predictions))
    print("Shape of first output:", predictions[0].shape)
    print("Shape of second output:", predictions[1].shape)
