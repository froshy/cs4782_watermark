import math

import torch


def detector(input_tok_ids, out_tok_ids, gamma, vocab_size):
    """
    return z statistic to determine if sequence of texts was generated using watermark
    """
    input_len = len(input_tok_ids)
    out_len = len(out_tok_ids)
    green_size = int(vocab_size * gamma)

    T = out_len - input_len
    g = torch.Generator(device="cpu")
    s_g = 0
    for t in range(input_len, out_len):
        prev_tok = out_tok_ids[t - 1]
        curr_tok = out_tok_ids[t]
        g.manual_seed(prev_tok.item())
        perm = torch.randperm(vocab_size, generator=g)
        green_ids = perm[:green_size]
        green_ids = green_ids.to(curr_tok.device)
        if (green_ids == curr_tok).any():
            s_g += 1

    return (s_g - gamma * T) / math.sqrt(torch.scalar_tensor(T * gamma * (1 - gamma)))
