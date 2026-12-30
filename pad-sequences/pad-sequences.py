import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = 0 for an empty batch. Otherwise use max_len or, if omitted, the longest sequence length.
    """
    # Your code here
    if max_len == None:
        max_len = 0
        for i in seqs:
            max_len = max(max_len,len(i))
    N = len(seqs)
    mat = np.full((N,max_len),pad_value, dtype=int)
    for i in range(N):
        length = min(len(seqs[i]), max_len)
        mat[i, :length] = seqs[i][:length]

    return mat
        
    # pass