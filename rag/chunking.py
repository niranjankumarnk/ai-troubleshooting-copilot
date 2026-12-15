"""Token-aware chunking for manual pages.

Replaces the previous one-chunk-per-page approach. Two things matter here:

1. Chunks are sized in *tokens* (using the same encoding as the embedding
   model), not pages, so each vector represents a single coherent passage.
2. Image references are kept in metadata rather than concatenated into the text.
   The old pipeline appended "[Image: output/images\\page_1_img_0.png]" to the
   text that gets embedded, which injected filesystem paths into the vector.
"""

import re

import tiktoken

# text-embedding-3-small uses cl100k_base
_ENCODING = tiktoken.get_encoding("cl100k_base")

# Tried in order: split on the strongest boundary that yields small enough parts.
_SEPARATORS = ["\n\n", "\n", ". ", " "]

_IMAGE_REF = re.compile(r"\\?n?\[Image:[^\]]*\]")


def count_tokens(text):
    return len(_ENCODING.encode(text))


def strip_image_refs(text):
    """Remove '[Image: ...]' markers left by the ingest pipeline."""
    return _IMAGE_REF.sub(" ", text)


def normalize(text):
    """Clean text before embedding: drop image refs and collapse whitespace."""
    text = strip_image_refs(text)
    text = text.replace("\\n", "\n")  # legacy chunks contain literal backslash-n
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_on(text, separator):
    if separator == "":
        return list(text)
    parts = text.split(separator)
    return [p + separator for p in parts[:-1]] + parts[-1:]


def _greedy_merge(pieces, target_tokens):
    """Merge adjacent pieces into groups that stay under target_tokens."""
    groups, current, current_tokens = [], [], 0
    for piece in pieces:
        piece_tokens = count_tokens(piece)
        if current and current_tokens + piece_tokens > target_tokens:
            groups.append("".join(current))
            current, current_tokens = [], 0
        current.append(piece)
        current_tokens += piece_tokens
    if current:
        groups.append("".join(current))
    return groups


def _recursive_split(text, target_tokens, depth=0):
    """Split text into pieces of at most target_tokens, preferring strong boundaries."""
    if count_tokens(text) <= target_tokens:
        return [text]
    if depth >= len(_SEPARATORS):
        # Hard fallback: cut on token boundaries.
        tokens = _ENCODING.encode(text)
        return [
            _ENCODING.decode(tokens[i : i + target_tokens])
            for i in range(0, len(tokens), target_tokens)
        ]

    pieces = _split_on(text, _SEPARATORS[depth])
    out = []
    for piece in pieces:
        if count_tokens(piece) > target_tokens:
            out.extend(_recursive_split(piece, target_tokens, depth + 1))
        else:
            out.append(piece)
    return _greedy_merge(out, target_tokens)


def split_text(text, target_tokens=250, overlap_tokens=50):
    """Split text into overlapping chunks of roughly target_tokens each."""
    text = text.strip()
    if not text:
        return []

    pieces = _recursive_split(text, target_tokens)
    if overlap_tokens <= 0 or len(pieces) < 2:
        return [p.strip() for p in pieces if p.strip()]

    # Prepend the tail of the previous piece to each chunk so procedures that
    # straddle a boundary stay intact.
    chunks = [pieces[0]]
    for previous, piece in zip(pieces, pieces[1:]):
        tail_tokens = _ENCODING.encode(previous)[-overlap_tokens:]
        chunks.append(_ENCODING.decode(tail_tokens) + " " + piece)
    return [c.strip() for c in chunks if c.strip()]


def figure_chunks(figures_by_page, manual, add_context=True):
    """One retrievable chunk per captioned figure.

    A caption is what makes a diagram findable. Without this, an image is only
    reachable if the text sharing its page happens to match the query; with it,
    "Figure 4-7 Power Supply Assembly" is retrievable by name, and asking about
    the power supply surfaces the diagram itself.

    Figures with no caption get no chunk -- there would be nothing to embed --
    but they still ride along in the page chunks' metadata.
    """
    chunks = []
    for page in sorted(figures_by_page):
        for record in figures_by_page[page]:
            caption = " ".join(
                part for part in (record.get("label", ""), record.get("caption", "")) if part
            ).strip()
            if not caption:
                continue

            text = caption
            if add_context:
                text = f"[{manual.replace('_', ' ')} | page {page} | figure]\n{caption}"

            chunks.append(
                {
                    "text": text,
                    "metadata": {
                        "page": page,
                        "manual": manual,
                        "images": [record["file"]],
                        "is_figure": True,
                        "caption": caption,
                        "bbox": record.get("bbox"),
                    },
                }
            )
    return chunks


def chunk_pages(pages, manual, target_tokens=250, overlap_tokens=50, add_context=True):
    """Turn {page_number: {"text", "images"}} into a flat list of chunk dicts.

    add_context prepends a short provenance line to the embedded text. Retrieval
    for technical manuals benefits from the passage knowing which manual and page
    it came from.
    """
    chunks = []
    for page in sorted(pages):
        page_data = pages[page]
        text = normalize(page_data.get("text", ""))
        if not text:
            continue

        images = page_data.get("images", [])
        for position, piece in enumerate(split_text(text, target_tokens, overlap_tokens)):
            embed_text = piece
            if add_context:
                embed_text = f"[{manual.replace('_', ' ')} | page {page}]\n{piece}"

            chunks.append(
                {
                    "text": embed_text,
                    "metadata": {
                        "page": page,
                        "chunk_index": position,
                        "manual": manual,
                        # Filenames only -- resolved against the manual's images/
                        # directory at display time. Keeps base64 out of the index.
                        "images": images,
                    },
                }
            )
    return chunks
