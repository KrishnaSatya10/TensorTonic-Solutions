import numpy as np

def perceptron(X: list, y: list, lr: float = 0.1, epochs: int = 100) -> tuple:
    """
    Returns the trained weight list and bias.
    """
    X = np.asarray(X, dtype = np.float64)
    y = np.asarray(y, dtype = np.int64) #(n,)
    weights = np.zeros(X.shape[1], dtype = np.float64) #(d,)
    bias = 0.0

    for _ in range(epochs):
        for point, target in zip(X,y): #To do SGD:
            z = point @ weights + bias #(1,d) @ (d,)
            #Get prob from logits --- This is typically replaced by a proper activation_func()
            probs = np.where(z>=0, 1.0, 0.0)
    
            #Gradient of loss wrt W and B 
            #--- #This is typically replaced by compute_loss and then we do loss_backward which takes gradients of loss and finally does update_weights. 
            #--- We need to use caching or implement object oriented programming to maintain good quality code. 
            weights += lr * point.T * (target - probs)
            bias += lr * (target -probs)

    return (weights, bias)
