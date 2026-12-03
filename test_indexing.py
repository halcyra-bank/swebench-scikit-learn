import numpy as np

# Test if numpy array can be used as index
arr = np.array([0, 1, 2])
data = np.zeros((5, 3))
print("Using numpy array as index:")
try:
    data[:, arr] = 1
    print("Success!")
    print(data)
except Exception as e:
    print(f"Error: {e}")

print("\nUsing list as index:")
try:
    data[:, [0, 1, 2]] = 1
    print("Success!")
    print(data)
except Exception as e:
    print(f"Error: {e}")
