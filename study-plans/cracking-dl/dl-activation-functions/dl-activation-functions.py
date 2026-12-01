import numpy as np
import math

def activation_functions(x: float, activation: str) -> list:
    """
    Returns the activation value and analytical derivative.
    """
    def sigmoid(x):
        output = 1 / (1 + np.exp(-x))
        return output
        
    def tanh(x):
        num = np.exp(x) - np.exp(-x)
        den = np.exp(x) + np.exp(-x)
        return num/den
        
    if activation == "relu":
        act = x if x > 0 else 0
        slope = 1 if x> 0 else 0
        
    elif activation == "sigmoid":
        act = sigmoid(x)
        slope = sigmoid(x) * (1-sigmoid(x))

    elif activation == "gelu":
        tanh_ip = (x + 0.044715*(x**3))*math.sqrt(2.0/math.pi)
        term_A = (1 + tanh(tanh_ip))
        act =  term_A * x / 2.0
        part_1_der = (term_A) / 2.0
        part_2_der = x * (1 - (tanh(tanh_ip))**2) * math.sqrt(2.0/math.pi) * (1 + (3 * 0.044715 * (x**2))) / 2.0
        slope = part_1_der + part_2_der

    elif activation == "tanh":
        act = tanh(x)
        slope = 1- (tanh(x))**2

    elif activation == "leaky_relu":
        if x > 0: 
            act = x
            slope = 1
        elif x == 0:
            act = 0
            slope = 0.01
        else:
            act = 0.01 * x
            slope = 0.01

    elif activation == "swish":
        act = x * sigmoid(x) 
        slope = sigmoid(x) * ( 1 + x * (1-sigmoid(x)))


    return [act, slope]
        
