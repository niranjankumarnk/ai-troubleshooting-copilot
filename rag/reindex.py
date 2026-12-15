"""Rebuild a manual's chunks and FAISS index from already-extracted page text.

The legacy chunks.json holds one entry per page, with base64 image data inline
(which is why those files run to 40MB). This rebuilds them with token-aware
chunking and image data moved out to the manual's images/ directory, without
re-parsing the source PDF -- so no poppler/tesseract needed.

    python RAG_PDF/reindex.py                      # rebuild all manuals in place
    python RAG_PDF/reindex.py --tag v2 --dry-run   # write alongside, don't touch originals
"""

import argparse
import base64
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chunking import chunk_pages, normalize  # noqa: E402
from embed_chunks import embed_chunks  # noqa: E402
from store_faiss import store_faiss_index  # noqa: E402

OUTPUT_ROOT = "output"


def basename(path):
    """Legacy refs may use Windows separators; take the filename only."""
    return os.path.basename(path.replace("\\", "/"))


def recover_pages(manual, legacy_chunks):
    """Collect page text and image filenames, restoring any missing image files."""
    folder = os.path.join(OUTPUT_ROOT, manual)
    image_dir = os.path.join(folder, "images")
    on_disk = set(os.listdir(image_dir)) if os.path.isdir(image_dir) else set()

    pages, restored = {}, 0
    for chunk in legacy_chunks:
        meta = chunk.get("metadata", {})
        page = meta.get("page")
        if page is None:
            continue

        names = [basename(p) for p in meta.get("images", [])]

        # Some manuals lost their image files but still carry base64 in the
        # index. Write those back out so the new index can reference them.
        payloads = meta.get("images_base64", [])
        for name, payload in zip(names, payloads):
            if name in on_disk:
                continue
            os.makedirs(image_dir, exist_ok=True)
            try:
                with open(os.path.join(image_dir, name), "wb") as fh:
                    fh.write(base64.b64decode(payload))
                on_disk.add(name)
                restored += 1
            except Exception:  # noqa: BLE001 - a corrupt payload shouldn't stop the rebuild
                pass

        entry = pages.setdefault(page, {"text": [], "images": []})
        entry["text"].append(chunk.get("text", ""))
        entry["images"].extend(n for n in names if n in on_disk)

    for entry in pages.values():
        entry["text"] = normalize("\n".join(entry["text"]))
        entry["images"] = sorted(set(entry["images"]))

    return pages, restored


def rebuild(manual, target_tokens, overlap_tokens, add_context, tag, dry_run):
    folder = os.path.join(OUTPUT_ROOT, manual)
    legacy_path = os.path.join(folder, "chunks.json")
    if not os.path.isfile(legacy_path):
        print(f"{manual}: no chunks.json, skipping")
        return None

    with open(legacy_path) as fh:
        legacy = json.load(fh)

    pages, restored = recover_pages(manual, legacy)
    chunks = chunk_pages(
        pages, manual,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        add_context=add_context,
    )
    if not chunks:
        print(f"{manual}: produced no chunks, skipping")
        return None

    embeddings, _ = embed_chunks(chunks)
    if embeddings.ndim != 2 or len(embeddings) != len(chunks):
        raise ValueError(f"{manual}: got {len(embeddings)} embeddings for {len(chunks)} chunks")

    suffix = f"_{tag}" if tag else ""
    chunks_path = os.path.join(folder, f"chunks{suffix}.json")
    index_path = os.path.join(folder, f"faiss_index{suffix}.index")

    if not dry_run and not tag:
        # Preserve the original index the first time we overwrite it.
        backup = os.path.join(folder, "chunks.legacy.json")
        if not os.path.exists(backup):
            os.rename(legacy_path, backup)
            legacy_index = os.path.join(folder, "faiss_index.index")
            if os.path.exists(legacy_index):
                os.rename(legacy_index, os.path.join(folder, "faiss_index.legacy.index"))

    with open(chunks_path, "w") as fh:
        json.dump(chunks, fh, indent=2)
    store_faiss_index(embeddings, dim=embeddings.shape[1], path=index_path)

    size_mb = os.path.getsize(chunks_path) / 1e6
    note = f", restored {restored} images" if restored else ""
    print(
        f"{manual}: {len(legacy)} page-chunks -> {len(chunks)} chunks, "
        f"{size_mb:.2f}MB{note}"
    )
    return {"manual": manual, "chunks": len(chunks), "mb": size_mb}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuals", nargs="*", default=None)
    parser.add_argument("--target-tokens", type=int, default=250)
    parser.add_argument("--overlap-tokens", type=int, default=50)
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--tag", default="", help="write to chunks_<tag>.json instead of in place")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manuals = args.manuals or [
        m for m in sorted(os.listdir(OUTPUT_ROOT))
        if os.path.isfile(os.path.join(OUTPUT_ROOT, m, "chunks.json"))
    ]

    for manual in manuals:
        rebuild(
            manual,
            target_tokens=args.target_tokens,
            overlap_tokens=args.overlap_tokens,
            add_context=not args.no_context,
            tag=args.tag,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
