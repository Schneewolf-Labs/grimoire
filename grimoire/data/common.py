import torch
from torch.utils.data import Sampler

PROMPT_TRUNCATION_MODES = ("keep_end", "keep_start")


def truncate_prompt_ids(prompt_ids, max_prompt_length, mode="keep_end", bos_token_id=None):
    """Cut a tokenized prompt down to ``max_prompt_length`` tokens.

    ``mode="keep_end"`` (the default everywhere in grimoire) drops tokens from
    the *start* of the prompt and keeps its end. The end of a chat-formatted
    prompt is the part the response is conditioned on — the latest user turn,
    the tool results, and the assistant generation header that the response
    must follow. Cutting from the right instead (``"keep_start"``) keeps the
    system prompt but throws all of that away, so the model is trained to
    answer a conversation it never saw, starting mid-template. A leading BOS
    token is preserved in ``keep_end`` mode so the sequence still starts the
    way the model expects.

    ``"keep_start"`` is the previous behavior, kept for callers that need it.
    """
    if mode not in PROMPT_TRUNCATION_MODES:
        raise ValueError(
            f"prompt_truncation must be one of {PROMPT_TRUNCATION_MODES}, got {mode!r}"
        )
    if not max_prompt_length or len(prompt_ids) <= max_prompt_length:
        return prompt_ids
    if mode == "keep_start":
        return prompt_ids[:max_prompt_length]

    head = []
    if (
        bos_token_id is not None
        and max_prompt_length > 1
        and prompt_ids
        and prompt_ids[0] == bos_token_id
    ):
        head = prompt_ids[:1]
    keep = max_prompt_length - len(head)
    return head + prompt_ids[len(prompt_ids) - keep:]


def encode_prompt_ids(tokenizer, prompt, max_prompt_length=None, prompt_truncation="keep_end"):
    """Tokenize a prompt (with special tokens) and truncate it.

    Strips a trailing EOS some tokenizers append to standalone text (the
    response continues the sequence), then applies
    :func:`truncate_prompt_ids`. Returns a list of token IDs.
    """
    prompt_ids = list(tokenizer(prompt)["input_ids"])
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and prompt_ids and prompt_ids[-1] == eos_id:
        prompt_ids = prompt_ids[:-1]
    return truncate_prompt_ids(
        prompt_ids,
        max_prompt_length,
        mode=prompt_truncation,
        bos_token_id=getattr(tokenizer, "bos_token_id", None),
    )


def encode_prompt_response(
    tokenizer,
    prompt,
    response,
    max_length=None,
    max_prompt_length=None,
    label_pad_token_id=-100,
    prompt_truncation="keep_end",
    prompt_ids=None,
):
    """Tokenize a prompt + response pair with an exact prompt/response boundary.

    The prompt is tokenized with special tokens (BOS etc.) and the response
    without, so the label mask covers exactly the prompt tokens. Tokenizing
    ``prompt + response`` as a single string and measuring the prompt
    separately is off by one whenever the tokenizer prepends BOS, and can
    misalign when the tokenizer merges tokens across the boundary.

    Args:
        max_length: Maximum total sequence length (prompt + response). When
            the pair is longer, the end of the response is cut.
        max_prompt_length: Maximum prompt length in tokens. Longer prompts
            are truncated so more of the response is preserved for training.
        label_pad_token_id: Label value for masked (prompt) positions.
        prompt_truncation: Which part of an over-long prompt survives:
            ``"keep_end"`` (default) keeps the final tokens — the latest turns
            and the generation header the response follows — plus a leading
            BOS; ``"keep_start"`` keeps the first tokens. See
            :func:`truncate_prompt_ids`.
        prompt_ids: Already-encoded prompt from :func:`encode_prompt_ids`.
            When given, ``prompt``/``max_prompt_length``/``prompt_truncation``
            are not re-applied — lets callers pairing one prompt with several
            responses (preference data) tokenize it once.
    """
    if prompt_ids is None:
        prompt_ids = encode_prompt_ids(
            tokenizer, prompt,
            max_prompt_length=max_prompt_length, prompt_truncation=prompt_truncation,
        )
    prompt_ids = list(prompt_ids)

    response_ids = list(tokenizer(response, add_special_tokens=False)["input_ids"])

    input_ids = prompt_ids + response_ids
    if max_length:
        input_ids = input_ids[:max_length]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [label_pad_token_id] * prompt_len + input_ids[prompt_len:]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def extract_sequence_lengths(dataset):
    """Per-example token lengths of a tokenized dataset.

    ``input_ids`` datasets (SFT/KTO/GRPO) report ``len(input_ids)``;
    preference datasets report ``max(len(chosen), len(rejected))``. HF
    ``datasets.Dataset`` columns are read directly (no per-row decoding).
    """
    if len(dataset) == 0:
        return []
    columns = getattr(dataset, "column_names", None)
    if columns is None:
        columns = list(dataset[0].keys())

    def _column(name):
        if getattr(dataset, "column_names", None) is not None:
            return dataset[name]
        return [ex[name] for ex in dataset]

    if "chosen_input_ids" in columns and "rejected_input_ids" in columns:
        return [
            max(len(c), len(r))
            for c, r in zip(_column("chosen_input_ids"), _column("rejected_input_ids"))
        ]
    if "input_ids" in columns:
        return [len(x) for x in _column("input_ids")]
    raise ValueError(
        "Cannot infer sequence lengths: dataset needs 'input_ids' or "
        f"'chosen_input_ids'/'rejected_input_ids' columns, got {sorted(columns)}"
    )


class LengthGroupedSampler(Sampler[int]):
    """Random sampler that batches examples of similar length together.

    Shuffles indices, splits them into megabatches of
    ``batch_size * mega_batch_mult``, sorts each megabatch by length
    (descending) and cuts it into batches — so each batch pads to a similar
    length while batch order stays random. The batch holding the longest
    sequence is yielded first so out-of-memory errors surface on step 1.
    Every index appears exactly once per epoch; only the single trailing
    partial batch (if any) is placed last, so ``drop_last=True`` drops at
    most that one.
    """

    def __init__(self, dataset, batch_size, lengths=None, mega_batch_mult=50, generator=None):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self.lengths = list(lengths) if lengths is not None else extract_sequence_lengths(dataset)
        self.mega_batch_size = max(batch_size * mega_batch_mult, batch_size)
        self.generator = generator

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        n = len(self.lengths)
        if n == 0:
            return
        lengths = self.lengths
        perm = torch.randperm(n, generator=self.generator).tolist()
        bs = self.batch_size

        full, partial = [], []
        for start in range(0, n, self.mega_batch_size):
            mega = sorted(perm[start:start + self.mega_batch_size], key=lengths.__getitem__, reverse=True)
            for b in range(0, len(mega), bs):
                chunk = mega[b:b + bs]
                (full if len(chunk) == bs else partial).append(chunk)

        if full:
            # Longest batch first, the rest shuffled.
            longest = max(range(len(full)), key=lambda i: lengths[full[i][0]])
            first = full.pop(longest)
            order = torch.randperm(len(full), generator=self.generator).tolist()
            full = [first] + [full[i] for i in order]
        # Megabatches are multiples of bs except the last, so at most one
        # partial chunk exists.
        for batch in full + partial:
            yield from batch
