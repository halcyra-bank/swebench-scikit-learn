import sys

# Read the file
with open('sklearn/model_selection/_validation.py', 'r') as f:
    lines = f.readlines()

# Find and replace the problematic section
new_lines = []
i = 0
while i < len(lines):
    if i == 857 and 'if isinstance(predictions, list):' in lines[i]:
        # Add the corrected section
        new_lines.append(lines[i])  # if isinstance(predictions, list):
        new_lines.append('            predictions = [_enforce_prediction_order(\n')
        new_lines.append('                (estimator.estimators_[i_label].classes_ if hasattr(estimator, "estimators_") and hasattr(estimator.estimators_[i_label], "classes_") else estimator.classes_[i_label]), predictions[i_label],\n')
        new_lines.append('                n_classes=len(set(y[:, i_label])), method=method)\n')
        new_lines.append('                for i_label in range(len(predictions))]\n')
        # Skip the old lines until we find the else
        i += 1
        while i < len(lines) and 'else:' not in lines[i]:
            i += 1
    else:
        new_lines.append(lines[i])
        i += 1

# Write back
with open('sklearn/model_selection/_validation.py', 'w') as f:
    f.writelines(new_lines)

print("Fixed!")
