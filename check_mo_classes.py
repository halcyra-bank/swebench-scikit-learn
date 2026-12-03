from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X, y = make_multilabel_classification()

mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
mo_lda.fit(X, y)

print("Has classes_:", hasattr(mo_lda, 'classes_'))
print("Has estimators_:", hasattr(mo_lda, 'estimators_'))
if hasattr(mo_lda, 'estimators_'):
    print("Number of estimators:", len(mo_lda.estimators_))
    print("First estimator has classes_:", hasattr(mo_lda.estimators_[0], 'classes_'))
    if hasattr(mo_lda.estimators_[0], 'classes_'):
        print("First estimator classes_:", mo_lda.estimators_[0].classes_)
