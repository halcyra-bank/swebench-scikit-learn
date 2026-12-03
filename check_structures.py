from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X, y = make_multilabel_classification(n_samples=100, n_labels=3, n_classes=4, n_features=5, random_state=42)

# MultiOutputClassifier
mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
mo_lda.fit(X, y)
print("MultiOutputClassifier:")
print("  Has classes_:", hasattr(mo_lda, 'classes_'))
print("  Has estimators_:", hasattr(mo_lda, 'estimators_'))
if hasattr(mo_lda, 'estimators_'):
    print("  Number of estimators:", len(mo_lda.estimators_))
    print("  First estimator has classes_:", hasattr(mo_lda.estimators_[0], 'classes_'))
    if hasattr(mo_lda.estimators_[0], 'classes_'):
        print("    classes_:", mo_lda.estimators_[0].classes_)

# RandomForestClassifier
rf = RandomForestClassifier(n_estimators=5, random_state=0)
rf.fit(X, y)
print("\nRandomForestClassifier:")
print("  Has classes_:", hasattr(rf, 'classes_'))
print("  Has estimators_:", hasattr(rf, 'estimators_'))
if hasattr(rf, 'classes_'):
    print("  classes_:", rf.classes_)
    print("  classes_ type:", type(rf.classes_))
    if isinstance(rf.classes_, list):
        print("  classes_ is a list with length:", len(rf.classes_))
        print("  First element:", rf.classes_[0])
