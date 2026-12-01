import numpy as np

def loss_functions(y_true: list, y_pred: list, loss_type: str) -> float:
    """
    Returns the selected mean loss.
    """
    y_pred = np.asarray(y_pred, dtype = np.float64)
    y_true = np.asarray(y_true, dtype = np.float64)

    if loss_type == "mse":
        return np.mean((y_true - y_pred)**2)
        
    elif loss_type ==  "bce":
        clipped_probs = np.clip(y_pred, 1e-15,1.0-1e-15)
        return - 1* np.mean((y_true * np.log(clipped_probs)) + (1-y_true) * np.log(1-clipped_probs))
        
    elif loss_type == "cce":
        #This gives the logit. We need to get the probability of this logit
        probs = np.exp(y_pred)/ np.sum(np.exp(y_pred), axis = 1, keepdims = True)
        #Fetch the prob associated with true class of every sample, this prob ideally should be 1, and any deviation indicates an error made by the model. 
        y_prob_relevant = [samp[int(ind)] for samp, ind in zip(probs, y_true)]
        
        return -1* np.mean(np.log(y_prob_relevant))
        
    elif loss_type == "hinge":
        #Net positive: mag positive high (diff<0, no error), mag_positive_low (diff>0, net error)
        #Net negative: mag negative high (diff>0, high error), mag_positive_low (diff>0, low error)
        return np.mean(np.maximum(0, (1- y_true * y_pred)))
        



    
