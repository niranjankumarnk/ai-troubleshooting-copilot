"""Add figure detection and captions to an already-indexed manual.

Extracts figure regions from the source PDF (recovering vector diagrams that
`get_images()` never saw), writes the crops into the manual's images/ directory,
and appends one chunk per captioned figure to the existing index.

Only the new figure chunks are embedded; the existing text vectors are reused,
so this is cheap to run over a corpus.

    python RAG_PDF/backfill_figures.py                       # every manual with a source PDF
    python RAG_PDF/backfill_figures.py --manuals GE_Lociq_400_Service_Manual
"""

import argparse
import json
import os
import sys

import faiss
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chunking import figure_chunks  # noqa: E402
from embed_chunks import embed_chunks  # noqa: E402
from figures import extract_figures  # noqa: E402

OUTPUT_ROOT = "output"
MANUALS_ROOT = "manuals"


def find_source_pdf(manual):
    """Locate the PDF a manual folder was built from."""
    direct = os.path.join(MANUALS_ROOT, f"{manual}.pdf")
    if os.path.isfile(direct):
        return direct
    for name in os.listdir(MANUALS_ROOT):
        if not name.lower().endswith(".pdf"):
            continue
        if os.path.splitext(name)[0].replace(" ", "_") == manual.replace(" ", "_"):
            return os.path.join(MANUALS_ROOT, name)
    return None


MAX_IMAGES_PER_CHUNK = 6


def attach_to_pages(chunks, figures_by_page):
    """Reference each page's rendered figures from that page's text chunks.

    Only captioned figures become their own chunks. Without this, every
    uncaptioned figure -- the large majority -- would sit on disk unreferenced
    and could never be displayed, because nothing pointed at it. Rendered crops
    are listed first: they are the actual figure region, whereas the raw
    extracted rasters are often logos or slice fragments.
    """
    attached = 0
    for chunk in chunks:
        metadata = chunk.setdefault("metadata", {})
        if metadata.get("is_figure"):
            continue
        records = figures_by_page.get(metadata.get("page"))
        if not records:
            continue

        existing = list(metadata.get("images", []))
        rendered = [r["file"] for r in records]
        merged, seen = [], set()
        for name in rendered + existing:
            if name not in seen:
                seen.add(name)
                merged.append(name)

        if merged[:MAX_IMAGES_PER_CHUNK] != existing[:MAX_IMAGES_PER_CHUNK]:
            attached += 1
        metadata["images"] = merged[:MAX_IMAGES_PER_CHUNK]
    return attached


def backfill(manual, dpi=150, verbose=True, replace=False):
    folder = os.path.join(OUTPUT_ROOT, manual)
    chunks_path = os.path.join(folder, "chunks.json")
    index_path = os.path.join(folder, "faiss_index.index")
    if not (os.path.isfile(chunks_path) and os.path.isfile(index_path)):
        return None

    pdf_path = find_source_pdf(manual)
    if not pdf_path:
        if verbose:
            print(f"{manual[:44]:46} no source PDF, skipped")
        return None

    with open(chunks_path) as fh:
        chunks = json.load(fh)

    existing = [i for i, c in enumerate(chunks) if c.get("metadata", {}).get("is_figure")]
    if existing and not replace:
        if verbose:
            print(f"{manual[:44]:46} already has figure chunks, skipped")
        return None

    if existing:
        # Drop the old figure chunks but keep the text vectors: reading them back
        # out of the index avoids paying to re-embed text that hasn't changed.
        index = faiss.read_index(index_path)
        keep = [i for i in range(len(chunks)) if i not in set(existing)]
        kept_vectors = np.vstack([index.reconstruct(i) for i in keep]) if keep else None
        chunks = [chunks[i] for i in keep]

        rebuilt = faiss.IndexFlatL2(index.d)
        if kept_vectors is not None:
            rebuilt.add(kept_vectors)
        faiss.write_index(rebuilt, index_path)

    figures = extract_figures(pdf_path, os.path.join(folder, "images"), dpi=dpi)
    total = sum(len(v) for v in figures.values())
    new_chunks = figure_chunks(figures, manual)
    attached = attach_to_pages(chunks, figures)

    if not new_chunks:
        # If old figure chunks were pruned above, the index was already rewritten
        # without them -- chunks.json must be written too or the two fall out of
        # sync and every lookup is silently off by the removed rows.
        if existing or attached:
            with open(chunks_path, "w") as fh:
                json.dump(chunks, fh, indent=2)
        if verbose:
            print(f"{manual[:44]:46} {total:5d} figures, 0 captioned, "
                  f"{attached:4d} page-chunks linked")
        return {"manual": manual, "figures": total, "chunks": 0, "attached": attached}

    embeddings, _ = embed_chunks(new_chunks)
    if embeddings.ndim != 2 or len(embeddings) != len(new_chunks):
        raise ValueError(f"{manual}: embedding count mismatch")

    index = faiss.read_index(index_path)
    if index.d != embeddings.shape[1]:
        raise ValueError(f"{manual}: index dim {index.d} != {embeddings.shape[1]}")

    # Appending keeps position i aligned with chunks[i].
    index.add(embeddings)
    faiss.write_index(index, index_path)

    chunks.extend(new_chunks)
    with open(chunks_path, "w") as fh:
        json.dump(chunks, fh, indent=2)

    if verbose:
        print(f"{manual[:44]:46} {total:5d} figures, {len(new_chunks):4d} captioned, "
              f"{attached:4d} page-chunks linked")
    return {"manual": manual, "figures": total, "chunks": len(new_chunks), "attached": attached}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuals", nargs="*", default=None)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--replace", action="store_true", help="rebuild existing figure chunks")
    args = parser.parse_args()

    manuals = args.manuals or sorted(
        m for m in os.listdir(OUTPUT_ROOT)
        if os.path.isfile(os.path.join(OUTPUT_ROOT, m, "chunks.json"))
    )

    results = [backfill(m, dpi=args.dpi, replace=args.replace) for m in manuals]
    done = [r for r in results if r]
    print(
        f"\n{sum(r['figures'] for r in done)} figures found, "
        f"{sum(r['chunks'] for r in done)} captioned figures indexed "
        f"across {len(done)} manuals"
    )


if __name__ == "__main__":
    main()
