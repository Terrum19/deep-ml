import numpy as np
from typing import Tuple

def find_best_split(X: np.ndarray, y: np.ndarray) -> Tuple[int, float]:
    """Return the (feature_index, threshold) that minimises weighted Gini impurity."""
    # for i in range(len(X)):
    #     X[i] = X[i]
    
    def safe_get(arr, idx, default=None):
        try:
            return arr[idx]
        except IndexError:
            return default
    
    index = -1
    lowest_gini = float('inf')
    div_res = -1
    for i in range(len(X)):
        for division_value in X[i]:
            y_c = y.copy()
            X_c = X.copy()

            if len(X[0]) != 1:
                for j in range(1, len(X)*2+1, 2):
                    y_c = np.insert(y_c, j, y_c[j-1])

            X_c = X_c.flatten()

            sorted_idx = np.argsort(X_c[:])[::-1]

            X_c = X_c[sorted_idx]
            y_c = y_c[sorted_idx]
            
            left_indecies = np.flatnonzero(X_c <= division_value)
            right_indecies = np.flatnonzero(X_c > division_value)
            values_left, counts_left = np.unique(y_c[left_indecies], return_counts=True)
            values_right, counts_right = np.unique(y_c[right_indecies], return_counts=True)

            amount_zero_left = safe_get(counts_left[np.where(values_left == 0)], 0, 0)
            amount_one_left = safe_get(counts_left[np.where(values_left == 1)], 0, 0)

            amount_zero_right = safe_get(counts_right[np.where(values_right == 0)], 0, 0)
            amount_one_right = safe_get(counts_right[np.where(values_right == 1)], 0, 0)

            # print(amount_zero_left + amount_one_left)
            # print(amount_zero_right + amount_one_right)

            # print(amount_one_right, amount_zero_right, len(right_indecies))
            if amount_zero_left == 0 and amount_one_left == 0:
                impurity_left = 1
            else:
                impurity_left = 1 - (amount_one_left / (amount_one_left + amount_zero_left))**2 
                - (amount_zero_left / (amount_one_left + amount_zero_left))**2
            left_impurity_weight = len(left_indecies) / (len(left_indecies) + len(right_indecies))

            if amount_zero_right == 0 and amount_one_right == 0:
                    impurity_right = 1
            else:
                impurity_right = 1 - (amount_one_right / (amount_one_right + amount_zero_right))**2 
                - (amount_zero_right / (amount_one_right + amount_zero_right))**2
            right_impurity_weight = len(right_indecies) / (len(left_indecies) + len(right_indecies))

            gini = right_impurity_weight * impurity_right + left_impurity_weight * impurity_left

            # print(f'Div: {X[i]}, Ind: {left_indecies}, ProbLeft: {impurity_left, left_impurity_weight}')
            # print(f'Div: {X[i]}, Ind: {right_indecies}, ProbRght: {impurity_right, right_impurity_weight}')
            # print(f'Gini Impurity: {gini}')

            if gini < lowest_gini:
                index = i
                lowest_gini = gini
                div_res = division_value

    return (index, div_res)
    
