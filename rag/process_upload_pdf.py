"""Ingest a PDF into a queryable manual: extract -> chunk -> embed -> index.

Produces the same on-disk layout that RAG_PDF/reindex.py writes, so a freshly
downloaded manual is chunked exactly like the rebuilt ones:

    output/<manual>/chunks.json          text + metadata (no image payloads)
    output/<manual>/faiss_index.index    vectors, one per chunk
    output/<manual>/images/              extracted figures, per manual
"""

import json
import os
import re
import shutil
import tempfile

from chunking import chunk_pages
from embed_chunks import embed_chunks
from extract_pdf_content import extract_pdf_content
from store_faiss import store_faiss_index

OUTPUT_ROOT = "output"

# Reserved because the app scans output/ for manuals; a manual named "images"
# would collide with the old shared image directory.
_RESERVED_NAMES = {"images"}


def safe_manual_name(filename):
    """Turn a PDF filename into a filesystem-safe manual folder name."""
    base = os.path.splitext(os.path.basename(filename))[0]
    base = re.sub(r"[^\w\-. ]+", "_", base).strip(" ._") or "manual"
    if base.lower() in _RESERVED_NAMES:
        base = f"{base}_manual"
    return base


def create_output_folder(filename):
    name = safe_manual_name(filename)
    folder = os.path.join(OUTPUT_ROOT, name)
    os.makedirs(folder, exist_ok=True)
    return folder, name


def is_already_processed(filename):
    """True if this PDF has already been ingested."""
    folder = os.path.join(OUTPUT_ROOT, safe_manual_name(filename))
    return os.path.isfile(os.path.join(folder, "chunks.json")) and os.path.isfile(
        os.path.join(folder, "faiss_index.index")
    )


def process_uploaded_pdf(_uploaded_file, filename, target_tokens=150, overlap_tokens=40,
                         progress=None):
    """Extract, chunk, embed and index a PDF. Returns the manual name."""
    folder_path, base_name = create_output_folder(filename)
    image_dir = os.path.join(folder_path, "images")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            data = _uploaded_file.read()
            if not data:
                raise ValueError("The uploaded file is empty.")
            tmp_file.write(data)
            tmp_path = tmp_file.name

        if progress:
            progress("Extracting text and figures...")

        # Images go to this manual's own directory. They previously all landed in
        # a shared output/images/, so page_1_img_0.png from one manual silently
        # overwrote another's.
        blocks = extract_pdf_content(tmp_path, output_image_dir=image_dir)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    pages = {
        block["page"]: {
            "text": block.get("text", ""),
            # Store filenames only; bytes stay on disk.
            "images": [os.path.basename(p) for p in block.get("images", [])],
        }
        for block in blocks
    }

    if progress:
        progress("Chunking...")
    chunks = chunk_pages(
        pages, base_name, target_tokens=target_tokens, overlap_tokens=overlap_tokens
    )
    if not chunks:
        shutil.rmtree(folder_path, ignore_errors=True)
        raise ValueError(
            "No readable text found in this PDF. It may be a scan without an OCR "
            "text layer."
        )

    if progress:
        progress(f"Embedding {len(chunks)} chunks...")
    embeddings, _ = embed_chunks(chunks)
    if embeddings.ndim != 2 or len(embeddings) != len(chunks):
        raise ValueError(f"Got {len(embeddings)} embeddings for {len(chunks)} chunks.")

    with open(os.path.join(folder_path, "chunks.json"), "w") as fh:
        json.dump(chunks, fh, indent=2)
    store_faiss_index(
        embeddings, dim=embeddings.shape[1],
        path=os.path.join(folder_path, "faiss_index.index"),
    )

    return base_name
