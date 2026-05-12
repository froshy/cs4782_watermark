import math
import torch


def detector(input_tok_ids, out_tok_ids, gamma, vocab_size):
    """
    Detector that returns z-statistic to determine if sequence of texts
    was generated using watermark. Counts how many times the output tokens are
    in the green list and compares it to the expected number of green tokens.
    """
    if hasattr(input_tok_ids, "input_ids"):
        input_tok_ids = input_tok_ids.input_ids
    elif isinstance(input_tok_ids, dict):
        input_tok_ids = input_tok_ids["input_ids"]

    if input_tok_ids.dim() == 2:
        input_tok_ids = input_tok_ids[0]
    if out_tok_ids.dim() == 2:
        out_tok_ids = out_tok_ids[0]

    input_len = input_tok_ids.shape[0]
    out_len = out_tok_ids.shape[0]
    green_size = int(vocab_size * gamma)

    T = out_len - input_len
    g = torch.Generator(device="cpu")
    s_g = 0
    for t in range(input_len, out_len):
        prev_tok = out_tok_ids[t - 1].item()
        curr_tok = out_tok_ids[t].item()
        g.manual_seed(prev_tok)
        perm = torch.randperm(vocab_size, generator=g)
        green_ids = perm[:green_size]
        # green_ids = green_ids.to(curr_tok.device)
        if (green_ids == curr_tok).any():
            s_g += 1

    return (s_g - gamma * T) / math.sqrt(torch.scalar_tensor(T * gamma * (1 - gamma)))
