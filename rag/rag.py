import base64
import json
import os
from io import BytesIO

from PIL import Image

from embed_chunks import embed_texts
from llm_response import generate_answer_from_context
from retrieval import HybridRetriever
from store_faiss import load_faiss_index

# Words where the user is explicitly asking to see something.
IMAGE_CUES = ("image", "diagram", "drawing", "picture", "figure", "photo",
              "schematic", "illustration", "show me", "what does it look like")

# Questions about carrying out or locating physical work. A technician asking
# how to install a probe wants the drawing whether or not they thought to say
# "diagram", so figures on the retrieved pages are shown for these too.
PROCEDURAL_CUES = (
    "install", "installation", "replace", "remove", "removal", "attach", "detach",
    "connect", "disconnect", "assemble", "disassemble", "mount", "dismount",
    "insert", "fit", "wiring", "connector", "where is", "where are", "locate",
    "location", "position", "route", "align", "calibrat", "adjust", "clean",
    "test point", "layout", "pinout", "terminal",
)

# A disassembly procedure routinely spans four or five pages, each with its own
# drawing, so this has to be generous enough to cover a whole procedure.
MAX_IMAGES = 8
# Anything smaller than this is an icon, a logo or a slice fragment, not a
# diagram. Stretching one to page width produced a blurred smear.
MIN_FIGURE_PX = 200


def is_full_page(width, height):
    """True if an image looks like a whole scanned page rather than a figure.

    In a scanned manual every page is one photograph, so `get_images()` hands
    back the entire page. Those are worth showing -- for a scan they are the only
    picture of the diagrams -- but they must be labelled as pages, not presented
    as though a figure had been isolated.
    """
    if width < 700 or height < 900:
        return False
    ratio = height / width
    return 1.15 <= ratio <= 1.55  # portrait page proportions (A4 1.41, Letter 1.29)


class RAG:
    """Retrieval-augmented answering over one processed manual.

    Retrieval is hybrid (dense + BM25 fused by reciprocal rank), which measured
    materially better than dense alone on paraphrased questions -- see
    eval/measure_hybrid.py.
    """

    def __init__(self, manual_name, root="output"):
        self.manual_name = manual_name
        self.folder = os.path.join(root, manual_name)

        with open(os.path.join(self.folder, "chunks.json")) as fh:
            self.chunks = json.load(fh)

        self.faiss_index = load_faiss_index(os.path.join(self.folder, "faiss_index.index"))
        if self.faiss_index.ntotal != len(self.chunks):
            raise ValueError(
                f"{manual_name}: index has {self.faiss_index.ntotal} vectors but "
                f"{len(self.chunks)} chunks. Rebuild with RAG_PDF/reindex.py."
            )

        self.retriever = HybridRetriever(self.chunks, self.faiss_index)

        # Position lookup so a retrieved chunk can pull in its neighbours.
        self._by_position = {}
        for index, chunk in enumerate(self.chunks):
            metadata = chunk.get("metadata", {})
            if metadata.get("is_figure"):
                continue
            key = (metadata.get("page"), metadata.get("chunk_index"))
            if key[0] is not None and key[1] is not None:
                self._by_position[key] = index

    def retrieve_context(self, query, top_k=5, expand=1):
        """Retrieve chunks, then widen each hit to its neighbours on the page.

        Chunks are ~150 tokens, which is right for matching but often too small
        to hold a whole procedure: a query could land on the one line that says
        "Include the power cord in the protective earth resistance test" while
        the steps around it stayed out of context. Pulling in the adjacent chunks
        restores the continuity without coarsening the index.
        """
        query_vector = embed_texts([query])[0]
        hit_ids = self.retriever.search_ids(query, query_vector, top_k=top_k)

        selected = []
        seen = set()
        for hit in hit_ids:
            metadata = self.chunks[hit].get("metadata", {})
            page, position = metadata.get("page"), metadata.get("chunk_index")

            neighbours = [hit]
            if expand and page is not None and position is not None:
                for offset in range(-expand, expand + 1):
                    if offset == 0:
                        continue
                    neighbour = self._by_position.get((page, position + offset))
                    if neighbour is not None:
                        neighbours.append(neighbour)

            # Keep page order within a hit so the text reads continuously.
            for index in sorted(neighbours, key=lambda i: (
                self.chunks[i].get("metadata", {}).get("page") or 0,
                self.chunks[i].get("metadata", {}).get("chunk_index") or 0,
            )):
                if index not in seen:
                    seen.add(index)
                    selected.append(self.chunks[index])

        return selected

    def build_context(self, retrieved_chunks):
        parts = []
        for chunk in retrieved_chunks:
            page = chunk.get("metadata", {}).get("page")
            header = f"[page {page}]" if page else ""
            parts.append(f"{header}\n{chunk['text']}".strip())
        return "\n\n---\n\n".join(parts)

    def collect_figures(self, retrieved_chunks, limit=MAX_IMAGES):
        """Figures for the retrieved chunks, as citable [FIGURE n] references.

        Returns [{ref, data, caption, page}] ordered so captioned figures come
        first -- a figure we can name is more useful to the model than an
        anonymous crop. Images too small to be a real diagram are dropped; they
        are almost always logos or icons, and blowing one up to page width just
        produced a blurred smear.
        """
        image_dir = os.path.join(self.folder, "images")
        candidates, seen = [], set()

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})
            caption = metadata.get("caption", "")
            page = metadata.get("page")
            for name in metadata.get("images", []):
                name = os.path.basename(str(name).replace("\\", "/"))
                if name in seen:
                    continue
                seen.add(name)
                candidates.append((name, caption, page, bool(metadata.get("is_figure"))))

        # Order matters when a procedure spans several pages. Taking candidates
        # in raw order fills every slot with the first page's images and leaves
        # later steps undrawn, so give each page one diagram before any page
        # gets a second.
        def rank(item):
            name, caption, page, is_figure_chunk = item
            per_page = page_seen.setdefault(page, 0)
            page_seen[page] = per_page + 1
            rendered = "_fig_" in name  # a detected region, not a raw raster
            return (not is_figure_chunk, not caption, per_page, not rendered)

        page_seen = {}
        candidates = [(item, rank(item)) for item in candidates]
        candidates.sort(key=lambda pair: pair[1])
        candidates = [item for item, _ in candidates]

        figures = []
        for name, caption, page, _ in candidates:
            if len(figures) >= limit:
                break
            path = os.path.join(image_dir, name)
            if not os.path.isfile(path):
                continue
            try:
                with Image.open(path) as img:
                    if img.width < MIN_FIGURE_PX or img.height < MIN_FIGURE_PX:
                        continue
                    if img.mode not in ("RGB", "L"):
                        img = img.convert("RGB")
                    buffer = BytesIO()
                    img.save(buffer, format="JPEG", quality=85)
                    width, height = img.size
            except Exception:  # noqa: BLE001 - a bad file shouldn't break the answer
                continue

            figures.append({
                "ref": len(figures) + 1,
                "data": base64.b64encode(buffer.getvalue()).decode("utf-8"),
                "caption": caption,
                "page": page,
                "width": width,
                "height": height,
                "full_page": is_full_page(width, height),
            })
        return figures

    def describe_figures(self, figures):
        """The figure list handed to the model so it can cite them."""
        if not figures:
            return ""
        lines = ["Figures available:"]
        for figure in figures:
            if figure.get("full_page"):
                # Be explicit: this is a scan of the entire page, not an isolated
                # diagram, so the model shouldn't cite it as a per-step drawing.
                lines.append(
                    f"[FIGURE {figure['ref']}] scan of the whole of page "
                    f"{figure['page']} — cite only if the reader should look at "
                    f"that page as a whole"
                )
            elif figure["caption"]:
                lines.append(f"[FIGURE {figure['ref']}] {figure['caption']} (page {figure['page']})")
            else:
                # Most figures in these manuals carry no caption, so the model
                # cannot know what they show. Page provenance is the one honest
                # signal it can act on: a figure on the page a step came from is
                # very likely the illustration for that step.
                lines.append(
                    f"[FIGURE {figure['ref']}] unlabelled diagram from page "
                    f"{figure['page']} — cite it on steps drawn from page {figure['page']}"
                )
        return "\n".join(lines)

    def extract_images(self, retrieved_chunks, limit=MAX_IMAGES):
        """Return base64 JPEGs for the retrieved chunks' figures.

        Image bytes live on disk under the manual's images/ directory and are
        loaded only when actually needed, rather than being carried inside
        chunks.json as they were previously.
        """
        image_dir = os.path.join(self.folder, "images")
        encoded, seen = [], set()

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})

            # Legacy indexes stored base64 inline; still honour it if present.
            for payload in metadata.get("images_base64", []):
                if len(encoded) >= limit:
                    return encoded
                encoded.append(payload)

            for name in metadata.get("images", []):
                if len(encoded) >= limit:
                    return encoded
                name = os.path.basename(str(name).replace("\\", "/"))
                if name in seen:
                    continue
                seen.add(name)

                path = os.path.join(image_dir, name)
                if not os.path.isfile(path):
                    continue
                try:
                    with Image.open(path) as img:
                        if img.mode not in ("RGB", "L"):
                            img = img.convert("RGB")
                        buffer = BytesIO()
                        img.save(buffer, format="JPEG", quality=85)
                    encoded.append(base64.b64encode(buffer.getvalue()).decode("utf-8"))
                except Exception:  # noqa: BLE001 - a bad file shouldn't break the answer
                    continue

        return encoded

    def wants_images(self, query):
        lowered = query.lower()
        return any(cue in lowered for cue in IMAGE_CUES)

    def is_procedural(self, query):
        lowered = query.lower()
        return any(cue in lowered for cue in PROCEDURAL_CUES)

    def generate_response(self, user_query, model_name="deepseek-chat", top_k=5):
        """Full pipeline: retrieve -> build context -> answer, with figures.

        Returns (answer, figures). The answer may contain [FIGURE n] markers that
        correspond to figures[n-1], so the caller can place each image next to
        the step that cites it.
        """
        retrieved_chunks = self.retrieve_context(user_query, top_k=top_k)
        if not retrieved_chunks:
            return "I couldn't find anything relevant in this manual.", []

        # Always offer the retrieved pages' figures to the model and let it cite
        # the ones that belong to a step. Deciding up front from keywords in the
        # question ("install", "replace", ...) kept failing: "separate the front
        # and back of the monitor" matched no cue, so every figure on the right
        # pages was discarded before the model ever saw it. The model has the
        # actual text and can judge relevance; a keyword list cannot.
        figures = self.collect_figures(retrieved_chunks)

        context = self.build_context(retrieved_chunks)
        if figures:
            context = f"{context}\n\n---\n\n{self.describe_figures(figures)}"

        answer = generate_answer_from_context(
            context=context,
            user_query=user_query,
            model_name=model_name,
            procedural=self.is_procedural(user_query),
            has_figures=bool(figures),
        )
        return answer, figures
