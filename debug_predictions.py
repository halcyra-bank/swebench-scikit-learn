from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X, Y = make_multilabel_classification()

mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
mo_lda.fit(X, Y)

# Test predict_proba
predictions = mo_lda.predict_proba(X[:5])
print("Type of predictions:", type(predictions))
print("Is list:", isinstance(predictions, list))
print("Length:", len(predictions))
print("Type of first element:", type(predictions[0]))
print("Shape of first element:", predictions[0].shape)
