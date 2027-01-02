import torch
import math

def getTheta(pos: int, i: int, d_model: int) -> float:
    """
    Computes pos * 10000^(-2i / d_model) in log-space to avoid overflow.
    """
    # pos / 10000^(2*i / d_model) == pos * exp(-(2*i / d_model) * log(10000))
    inv_freq = math.exp(-(2 * i / d_model) * math.log(10000.0))
    return pos * inv_freq

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    embed = torch.zeros(seq_length, d_model, dtype=torch.float32)
    for pos in range(seq_length):
        for j in range(d_model):
            pair_idx = j // 2
            angle = getTheta(pos, pair_idx, d_model)
            if j % 2 == 0:
                embed[pos][j] = math.sin(angle)
            else:
                embed[pos][j] = math.cos(angle)
    return embed
