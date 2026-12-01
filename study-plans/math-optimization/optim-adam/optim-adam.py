import numpy as np

def adam(X: list, y: list, lr: float, beta1: float, beta2: float, n_epochs: int) -> dict:
    """
    Returns pre-update MSE losses and final weights in a dictionary.
    """
    X = np.asarray(X, dtype = np.float64) #(n, d) transpose has (d,n) as shape
    y = np.asarray(y, dtype = np.float64) #(n,1)
    d = X.shape[1]
    weights = np.zeros(d, dtype = np.float64) #(d,)
    curr_m = np.zeros(d, dtype = np.float64)
    curr_v = np.zeros(d, dtype = np.float64)
    losses = []
    
    epsilon = 1e-8

    for t in range(1, n_epochs+1):
        y_pred = X @ weights 
        losses.append(np.mean((y-y_pred)**2)) #Compute RMSE loss and add it to the list. 
        grad = 2.0 * (X.T) @ (y_pred - y )/ d #This should have same dim as weights #(d,)
        
        
        curr_m = beta1*curr_m + (1-beta1) * grad
        curr_v = beta2*curr_v + (1-beta2) * (grad**2)

        bias_corr_m = curr_m/ (1-beta1**t)
        bias_corr_v = curr_v/ (1-beta2**t)

        weights -= lr * bias_corr_m / (np.sqrt(bias_corr_v) + epsilon)

    return {"losses": losses, "final_weights": weights.tolist()}
        
    

    