"""Bridge to the manual-retrieval stack in rag/.

The rag/ modules use flat sibling imports, so we put rag/ on sys.path and point
RAG at the processed manuals (MANUAL_INDEX_DIR, default <repo>/output).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = APP_DIR.parent
RAG_PDF = REPO_ROOT / "rag"

if str(RAG_PDF) not in sys.path:
    sys.path.insert(0, str(RAG_PDF))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

OUTPUT = Path(os.environ.get("MANUAL_INDEX_DIR", REPO_ROOT / "output"))

from rag import RAG  # noqa: E402  (capstone module)
from embed_chunks import embed_texts  # noqa: E402

COPILOT_MODEL = os.environ.get("COPILOT_MODEL", "deepseek-chat")


class ResilientRAG(RAG):
    """RAG with graceful degradation: if the embedding API is unavailable,
    retrieval falls back to BM25-only (HybridRetriever skips dense when the
    query vector is None)."""

    def retrieve_context(self, query, top_k=5, expand=1):
        try:
            query_vector = embed_texts([query])[0]
        except Exception:
            query_vector = None  # sparse-only retrieval still works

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
            for index in sorted(
                neighbours,
                key=lambda i: (
                    self.chunks[i].get("metadata", {}).get("page") or 0,
                    self.chunks[i].get("metadata", {}).get("chunk_index") or 0,
                ),
            ):
                if index not in seen:
                    seen.add(index)
                    selected.append(self.chunks[index])
        return selected

# manual family -> manual index folder in Capstone/output/ (v2 fleet)
MANUAL_FOR_FAMILY = {
    "IntelliVue": "Philips_IntelliVue_MP5_Patient_Monitor_-_Service_manual",
    "Dash": "GE_Dash_3000-4000-5000_Service_Manual",
    "MAC1200": "GE_MAC_1200_Service_Manual",
    "Logiq": "GE_Lociq_400_Service_Manual",
    "Bear1000": "Bear_1000_Ventilator_Service_Manual",
    "Ohmeda": "Ohmeda_7000_Service_Manual",
}

# device_type (v1 simulator) -> manual index folder in Capstone/output/
MANUAL_FOR_DEVICE = {
    "Philips IntelliVue MP5": "Philips_IntelliVue_MP5_Patient_Monitor_-_Service_manual",
    "Philips IntelliVue MP2": "Philips_IntelliVue_MP2_Patient_Monitor_-_Service_manual",
    "GE Dash 4000": "GE_Dash_3000-4000-5000_Service_Manual",
    "GE MAC 1200": "GE_MAC_1200_Service_Manual",
    "GE Logiq 400": "GE_Lociq_400_Service_Manual",
    "Bear 1000 Ventilator": "Bear_1000_Ventilator_Service_Manual",
    "Ohmeda 7000 Anesthesia": "Ohmeda_7000_Service_Manual",
}

_cache: dict[str, RAG] = {}


def get_rag_for_manual(manual: str) -> RAG:
    if manual not in _cache:
        _cache[manual] = ResilientRAG(manual, root=str(OUTPUT))
    return _cache[manual]


def get_rag(device_type: str) -> RAG:
    return get_rag_for_manual(MANUAL_FOR_DEVICE[device_type])


def ask_family(family: str, question: str, top_k: int = 8):
    """v2 entry point: ask by manual family (fleet v2 carries manual_family)."""
    return _ask(get_rag_for_manual(MANUAL_FOR_FAMILY[family]), question, top_k)


REFUSAL_MARKERS = (
    "do not contain",
    "does not contain",
    "no information",
    "not answer this question",
    "couldn't find anything relevant",
)

# Technician-grade answer format: the capstone's PROCEDURE_PROMPT plus a
# required-tools-and-parts section, applied by default (a biomed tech at the
# device almost always wants an actionable procedure, not prose).
TECH_PROMPT = """You are helping a hospital biomedical technician work on
equipment, using only the service-manual extracts below.

Structure your answer exactly like this:

1. One line stating what the procedure or check achieves.
2. If the extracts contain any warning, caution or safety note relevant to this
   work, put it directly after that line, prefixed with **WARNING:** or
   **CAUTION:**. Never bury a safety notice below the steps.
3. A **Tools & parts** section: bullet-list every tool, part, part number,
   consumable or test equipment the extracts mention for this work. Quote part
   numbers exactly. If the extracts name none, omit this section entirely.
4. **Steps**: a numbered list in the order they must be performed. One physical
   action per step, short and imperative ("Unplug the sensor connector at the
   rear of the assembly"). Include torque values, settings and sizes when the
   extracts state them.
5. Finish with any verification or test step the extracts describe.

{figure_instruction}

Rules:
- Use ONLY the extracts. Never invent a step, a value or a part number.
- If the extracts only cover part of the procedure, give what is there and then
  say plainly which part is missing.
- If the question is informational (an error code's meaning, a specification),
  answer it directly and concisely instead of forcing the step format.
- Do not pad the answer with unrelated background from the extracts.

Manual extracts:
{context}

Technician's question: {user_query}
"""


def ask(device_type: str, question: str, top_k: int = 8):
    """v1 entry point: ask by device type."""
    return _ask(get_rag(device_type), question, top_k)


def _ask(rag: RAG, question: str, top_k: int = 8):
    """Return (answer_text, figures). Answer contains [FIGURE n] markers.

    Custom answer chain over the capstone RAG plumbing: deeper retrieval
    (the capstone's own eval shows recall climbing with k), the technician
    answer format above, and closest-section pointers instead of dead ends.
    """
    from llm_response import FIGURE_INSTRUCTION, generate_llm_response

    chunks = rag.retrieve_context(question, top_k=top_k)
    if not chunks:
        return "I couldn't find anything relevant in this manual.", []

    figures = rag.collect_figures(chunks)
    context = rag.build_context(chunks)
    if figures:
        context = f"{context}\n\n---\n\n{rag.describe_figures(figures)}"

    prompt = TECH_PROMPT.format(
        context=context,
        user_query=question,
        figure_instruction=FIGURE_INSTRUCTION if figures else "",
    )
    answer = generate_llm_response(prompt, model_name=COPILOT_MODEL)

    lowered = answer.lower()
    if any(m in lowered for m in REFUSAL_MARKERS):
        pages = sorted(
            {
                c.get("metadata", {}).get("page")
                for c in chunks
                if c.get("metadata", {}).get("page") is not None
            }
        )
        if pages:
            page_list = ", ".join(str(p) for p in pages[:8])
            answer += (
                f"\n\n**Closest sections found:** pages {page_list} of the service "
                f"manual. These are the nearest matches to your question — try "
                f"rephrasing with terms from the manual (e.g. a specific error "
                f"code, part, or procedure name) for a more direct answer."
            )
    return answer, figures


def figure_path(fig: dict) -> Path | None:
    """Resolve a figure record to an image path on disk, if present."""
    for key in ("path", "image_path", "file", "filename"):
        val = fig.get(key) if isinstance(fig, dict) else None
        if val:
            p = Path(val)
            if not p.is_absolute():
                p = OUTPUT / p
            if p.exists():
                return p
    return None


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "Philips IntelliVue MP5"
    q = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "The monitor is not producing audible alarms. What should I check?"
    )
    answer, figures = ask(device, q)
    print("ANSWER:\n", answer[:1500])
    print(f"\n{len(figures)} figures returned")
    for f in figures[:3]:
        print("  fig:", str(f)[:200])
