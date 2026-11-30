import numpy as np

def log_loss(y_true: list, y_pred: list) -> float:
    """
    Returns the mean binary log loss.
    """

    #This solution calls for using np.clip to handle y_preds which take 0 value - the clipping pushes it to non-zero minute values. 
    y_true = np.asarray(y_true, dtype = np.float64)
    y_pred = np.asarray(y_pred, dtype = np.float64)
    probs = np.clip(y_pred, 1e-15, 1.0 - 1e-15 )

    log_loss = - np.mean((y_true * np.log(probs)) + ((1-y_true) * np.log(1-probs)))
    return log_loss