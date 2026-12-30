import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    #bg comment: both are identical funstions if n=-1000 it goes in the 1st if it will explode and cause the memory problem so we use the identical math functions that takes -1000 as -1000
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    N, D = X.shape
    w = np.zeros(D)
    b = float(0)
    for i in range(steps):
        z = np.matmul(X,np.transpose(w))+b
        p = _sigmoid(z)
        dz = loss_fn(p,y,N)[1]
        dw = (np.matmul(X.T,dz))/N
        db = float((np.sum(dz))/N)
        w -= (lr*dw)
        b -= (lr*db)
    return (w,b)

def loss_fn(p,y,N):
    eps = 1e-15
    p_safe = np.clip(p, eps, 1 - eps)
    total_loss = 0
    for i in range(N):
        total_loss += y[i]*np.log(p_safe[i]) + (1-y[i])*np.log(1-p_safe[i])
    return [total_loss/(-N), loss_grad(p,y)]

def loss_grad(p,y):
    # after derivation dL/dz is p - y
    return p-y