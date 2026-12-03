import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import HuberRegressor

# Random data
X, y, coef = make_regression(n_samples=200, n_features=2, noise=4.0, coef=True, random_state=0)
X_bool = X > 0
X_bool_as_float = np.asarray(X_bool, dtype=float)

# Works
huber = HuberRegressor().fit(X, y)
print("Fitting with original X: Success")

# Should fail
try:
    huber = HuberRegressor().fit(X_bool, y)
    print("Fitting with X_bool: Success (Unexpected)")
except TypeError as e:
    print(f"Fitting with X_bool: Failed with TypeError: {str(e)}")

# Should work
huber = HuberRegressor().fit(X_bool_as_float, y)
print("Fitting with X_bool_as_float: Success")

print("Script completed successfully.")
