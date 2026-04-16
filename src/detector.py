import torch


def detector(input_tok_ids, out_tok_ids, gamma, vocab_size):
    """
    return z statistic to determine if sequence of texts was generated using watermark
    """
    input_len = len(input_tok_ids)
    out_len = len(out_tok_ids)
    green_size = int(vocab_size * gamma)

    T = out_len - input_len
    g = torch.Generator()
    s_g = 0
    for t in range(input_len, out_len):
        hash_tok = out_len[t - 1]
        g.manual_seed(hash_tok)
        perm = torch.randperm(vocab_size, generator=g)
        green_ids = perm[:green_size]
        if out_len[t] in green_ids:
            s_g += 1

    return (s_g - gamma * T) / torch.sqrt(torch.scalar_tensor(T * gamma * (1 - gamma)))
