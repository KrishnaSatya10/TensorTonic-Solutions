import numpy as np
import math

def scaled_dot_product_attention(Q: list, K: list, V: list, mask: list | None = None, mode: str = 'forward', d_output: list | None = None) -> dict:
    """
    Returns forward results and optional backward gradients as a dictionary of lists.
    """
    Q = np.asarray(Q, dtype = np.float64) #(m, d) (3,2)
    K = np.asarray(K, dtype = np.float64) #(n, d) (5,2)
    V = np.asarray(V, dtype = np.float64) #(n, ) (5,)

        
    scale = math.sqrt(Q.shape[1]) 
    S = Q @ K.T/scale #m, n output (3,5)

    if mask:
        mask = np.asarray(mask)
        S = np.where(mask, S, -np.inf)
    A = np.exp(S)/ np.sum(np.exp(S), axis = 1,keepdims=True) #(3,5) / (3,1) --> (3,5)

    output = A @ V #(3, 2) where A = (3,5) and V = (5,2)

    res =   {
    "output": output,
    "attention_weights": A
    }

    if mode == "backward":
        
        d_output = np.array(d_output, dtype=np.float64)
        grad_L_V = A.T @ d_output  #grad_L_O (3,2) A (3,5) and we need (5,2) as ooutput
        grad_L_A = d_output @ V.T #grad_L_O (3,2) V (5,2) and we need (3,5) as ooutput
        
        grad_L_S = A *  (grad_L_A - np.sum(grad_L_A * A, axis = -1, keepdims = True)) #Sim dim as A, (3,5)
        #The tougest part to compute gradient on. 

        if mask is not None: 
            mask = np.asarray(mask)
            grad_L_S =  np.where(mask,grad_L_S,0.0)
            
        
        grad_L_Q = grad_L_S @ K / scale #Should have same dim as Q (3,2), and K (5,2)
        grad_L_K = grad_L_S.T @ Q / scale #Should have same dim as K (5,2) and Q is (3,2)

        res["dQ"]=grad_L_Q
        res["dK"]=grad_L_K
        res["dV"]=grad_L_V

    return res
