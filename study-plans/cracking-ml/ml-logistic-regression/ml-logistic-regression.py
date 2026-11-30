import numpy as np

def logistic_regression(X: list, y: list, lr: float, n_iters: int) -> tuple:
    """
    Returns the fitted weight list and bias.
    """
        
    X = np.asarray(X, dtype=np.float64) #(n,d)
    y = np.asarray(y, dtype=np.float64) #(n,)
    weights = np.zeros(X.shape[1], dtype = np.float64) #(d, )
    bias = 0.0

    for _ in range(n_iters):
        z = np.clip(X @ weights + bias, -500.0, 500.0)
        prob = (1.0/ (1.0 + np.exp(-z)))

        loss_grad_w = -1.0 * (X.T @ (y-prob))/ len(y) #The loss grad wrt weights should have same dimension as weights. 
        loss_grad_b = -1.0 * np.mean(y-prob) #The loss grad wrt bias should be a scalar
        
        weights -= lr * loss_grad_w
        bias -= lr * loss_grad_b 

    return (weights, bias)
    
