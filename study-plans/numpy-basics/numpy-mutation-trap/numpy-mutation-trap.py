import numpy as np

def original_and_clipped(data: list, row_idx: int, lo: float, hi: float) -> np.ndarray:
    """
    Returns a (2, n) float64 array: original row, then clipped row.
    """
    data = np.asarray(data, dtype=np.float64)
    changed_val = np.where(data[row_idx]<lo, lo,(np.where(data[row_idx]>hi,hi,data[row_idx])))
    
    return (data[row_idx], changed_val)