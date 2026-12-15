import numpy as np

def forward_pass(x: list, weights: list, biases: list) -> dict:
    """
    Returns all activations and pre-activations.
    """
    x = np.asarray(x, dtype = np.float64) #(1xn)

    pre_act = []
    act = []
    for w, b in zip(weights,biases):
        act.append(x)
        b = np.asarray(b, dtype = np.float64) #(cxn)
        w = np.asarray(w, dtype = np.float64) #(c x hxn)
        
        z = x@w.T + b
        pre_act.append(z)
        
        relu_op = np.where(z > 0, z, 0.0)
        # if output['activations'] is None:
        #     output['activations
        # output['activations'] = output['activations'].append(relu_op)
        x = relu_op #The next layer

    act.append(z)

    return {"activations": act, "pre_activations": pre_act}