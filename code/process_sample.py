import torch


def iter_processed_prompts(
    ds,
    tokenizer,
    model,
    logits_processor,
    device,
    text_col="text",
    completion_length=200,
    max_new_tokens=205,
    do_sample=False,
    num_beams=4,
):
    """
    Generator function to lazily process prompts, cuts off completion_length from
    the text as human completion baseline. The prefix is the prompt and gives outputs
    from .generate() method.

    Yields:
        Dictionary - {
            "outputs": (output from .generate() method)
            "prefix_ids": (tensor of prefix ids)
        }
    """

    for ex in ds:
        text = ex[text_col]
        inputs = tokenizer(text, return_tensors="pt")

        max_total_len = model.config.max_position_embeddings
        max_prompt_len = max_total_len - max_new_tokens

        if inputs["input_ids"].shape[1] <= completion_length:
            continue
        prefix_ids = inputs["input_ids"][:, :-completion_length]
        if prefix_ids.shape[1] > max_prompt_len:
            prefix_ids = prefix_ids[:, -max_prompt_len:]
        prefix_ids = prefix_ids.to(device)
        attn_mask = torch.ones_like(prefix_ids).to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=prefix_ids,
                attention_mask=attn_mask,
                do_sample=do_sample,
                num_beams=num_beams,
                logits_processor=[logits_processor],
                max_new_tokens=max_new_tokens,
            )

        generated_len = outputs.shape[1] - prefix_ids.shape[1]

        if not (195 <= generated_len <= max_new_tokens):
            print("rejected generation")
            continue

        yield {
            "outputs": outputs.detach().cpu(),
            "prefix_ids": prefix_ids.detach().cpu(),
        }
