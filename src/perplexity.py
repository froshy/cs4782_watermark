import torch


def calculate_perplexity(oracle, input, model_output, device):
    """
    Calculates the perplexity of the model output when compared to the oracle.

    oracle: model acting as the oracle
    input: sequence of prompt token ids
    model_output: entire sequence of token ids (prompt + generated)
    device: torch device


    return ppl: the perplexity of the output according to the oracle
    """
    model_output = model_output.detach().cpu()
    input = input.detach().cpu()

    prompt_len = input.shape[0]

    input_ids = model_output.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_ids)

    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    with torch.no_grad():
        outputs = oracle(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        )
        loss = outputs.loss

    ppl = torch.exp(loss)
    return ppl.item()
