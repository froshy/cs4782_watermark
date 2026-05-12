import torch
from transformers import LogitsProcessor


class SoftWatermarkLogitsProcessor(LogitsProcessor):
    """
    LogitsProcessor that adds a delta to the green list tokens at each step.
    """

    def __init__(self, vocab_size, gamma, delta):
        """
        vocab_size: model.config.vocab_size
        gamma (float): fraction of vocab for green list (0..1)
        delta (float): logit bias added to green tokens, >0
        """

        self.vocab_size = vocab_size
        self.gamma = gamma
        self.delta = delta
        self.green_size = int(vocab_size * gamma)

    def _get_green_list_ids(self, prev_token_id):
        """
        Define the green list using torch's generator.

        prev_token_id: the token id of the last token

        Return green_ids, red_ids
        """
        g = torch.Generator(device="cpu")
        g.manual_seed(int(prev_token_id))

        perm = torch.randperm(self.vocab_size, generator=g)
        green_ids = perm[: self.green_size]
        red_ids = perm[self.green_size :]

        return green_ids, red_ids

    def __call__(self, input_ids, scores):
        """
        input_ids: torch.LongTensor, contains the ids of the prompt + generated tokens
            shape: [batch_size, seq_len]
        scores: torch.FloatTensor, the pre-normalized scores across the vocab
            shape: [batch_size, vocab_size]
        """
        batch_size = input_ids.shape[0]

        for b in range(batch_size):
            prev_token_id = input_ids[b, -1].item()
            green_ids, _ = self._get_green_list_ids(prev_token_id)
            green_ids = green_ids.to(scores.device)
            scores[b, green_ids] += self.delta

        return scores
