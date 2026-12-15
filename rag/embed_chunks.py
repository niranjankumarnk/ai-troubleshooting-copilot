import os
import time

import numpy as np
import openai
from dotenv import load_dotenv

load_dotenv()

# The embeddings endpoint caps a single request at 300k tokens and 2048 inputs.
# Sending every chunk in one call (the previous behaviour) fails on any
# reasonably sized manual, so batch by token budget as well as by count.
MAX_TOKENS_PER_REQUEST = 250_000
MAX_INPUTS_PER_REQUEST = 512
MAX_TOKENS_PER_INPUT = 8_000  # model limit is 8192


def _token_counter():
    """Return a token-counting function, falling back to a char heuristic."""
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(encoding.encode(text))
    except Exception:  # noqa: BLE001 - tiktoken is optional
        return lambda text: max(1, len(text) // 4)


def _truncate(text, count_tokens):
    """Keep a single input under the per-input token limit."""
    if count_tokens(text) <= MAX_TOKENS_PER_INPUT:
        return text
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return encoding.decode(encoding.encode(text)[:MAX_TOKENS_PER_INPUT])
    except Exception:  # noqa: BLE001
        return text[: MAX_TOKENS_PER_INPUT * 4]


def _batches(texts, count_tokens):
    """Group texts into requests that respect both token and count limits."""
    batch, batch_tokens = [], 0
    for text in texts:
        tokens = count_tokens(text)
        too_many = len(batch) >= MAX_INPUTS_PER_REQUEST
        too_big = batch_tokens + tokens > MAX_TOKENS_PER_REQUEST
        if batch and (too_many or too_big):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(text)
        batch_tokens += tokens
    if batch:
        yield batch


def embed_texts(texts, model_name="text-embedding-3-small", progress=False):
    """Embed a list of strings, batching and retrying as needed."""
    if not texts:
        return np.array([])

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    count_tokens = _token_counter()
    texts = [_truncate(t, count_tokens) for t in texts]

    embeddings = []
    for batch_number, batch in enumerate(_batches(texts, count_tokens), start=1):
        for attempt in range(5):
            try:
                response = client.embeddings.create(model=model_name, input=batch)
                embeddings.extend(item.embedding for item in response.data)
                break
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        if progress:
            print(f"  embedded batch {batch_number} ({len(embeddings)}/{len(texts)})")

    return np.asarray(embeddings, dtype="float32")


def embed_chunks(chunks, model_name="text-embedding-3-small", progress=False):
    """Embed chunk dicts. Returns (embeddings, texts) with rows aligned to texts."""
    texts = [chunk["text"] for chunk in chunks if chunk.get("text")]
    if not texts:
        return np.array([]), []
    return embed_texts(texts, model_name=model_name, progress=progress), texts
