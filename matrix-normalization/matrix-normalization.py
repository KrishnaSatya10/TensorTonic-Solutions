import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    matrix = np.asarray(matrix, dtype = np.float32)
    # Write code here
    if norm_type == "l2":
        den = np.sqrt(np.sum(matrix * matrix, axis = axis, keepdims=True))
    elif norm_type == "l1":
        den = np.sum(np.abs(matrix), axis = axis, keepdims = True)
    elif norm_type == "max":
        den = np.max(matrix, axis = axis, keepdims = True)
    safe_den = np.where(den ==0, 1.0, den)
    
    return matrix/safe_den
   