import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    n_arr = np.asarray(x,dtype=np.float64)
    # Write code here
    return (1/(1+np.exp(-n_arr)))