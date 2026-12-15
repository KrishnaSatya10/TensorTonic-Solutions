import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    data = np.asarray(data, dtype = np.float64)
    
    o1 = np.where(data > threshold, 1.0, 0.0)
    row_mask_any = np.any(data>threshold, axis = 1, keepdims = True)
    o2 = np.where(row_mask_any,data,0.0)
    row_mask_all = np.all(data>threshold, axis = 1, keepdims = True)
    o3 = np.where(row_mask_all, data, 0.0)
    
    return [o1, o2, o3]