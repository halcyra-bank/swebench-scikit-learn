# Let's first understand the structure better by checking what attributes MultiOutputClassifier has
from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X, Y = make_multilabel_classification()

mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
mo_lda.fit(X, Y)

print("Has classes_ attribute:", hasattr(mo_lda, 'classes_'))
print("Has estimators_ attribute:", hasattr(mo_lda, 'estimators_'))
print("Number of estimators:", len(mo_lda.estimators_) if hasattr(mo_lda, 'estimators_') else 0)
if hasattr(mo_lda, 'estimators_'):
    for i, est in enumerate(mo_lda.estimators_):
        print(f"Estimator {i} has classes_:", hasattr(est, 'classes_'))
        if hasattr(est, 'classes_'):
            print(f"  classes: {est.classes_}")
