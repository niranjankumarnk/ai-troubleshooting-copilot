"""LangGraph workflow: alarm data -> analysis tools -> manual-grounded answer.

    load_data -> detect_anomalies_node --+
              -> forecast_node ----------+-> rag_query_node -> END

The two analysis nodes run in the same step. Every node returns only the state
keys it changed, so the parallel branches never write to the same key.
"""

from __future__ import annotations

import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from langgraph.graph import END, StateGraph

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = REPO_ROOT / "agent"
RAG_DIR = REPO_ROOT / "rag"

# tool_box.py and the rag/ modules use flat sibling imports.
for _path in (AGENT_DIR, RAG_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


@dataclass
class MaintenanceState:
    # Inputs
    data_path: str = ""            # alarm log: a .csv, or a .zip containing one
    manual_name: str = ""          # folder name of a processed manual
    manual_index_dir: str = ""     # directory holding the processed manuals
    rag_query: str = ""            # the technician's question
    # Filled in by the nodes
    df: Any = None
    forecast: Any = None
    anomalies: Any = None
    rag_response: str | None = None
    figures: Any = None


def load_data(state: MaintenanceState) -> dict:
    """Read the alarm log into a DataFrame."""
    path = state.data_path
    try:
        if path.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                csv_names = [n for n in archive.namelist() if n.endswith(".csv")]
                if not csv_names:
                    raise FileNotFoundError("No CSV file found in the ZIP.")
                with archive.open(csv_names[0]) as handle:
                    df = pd.read_csv(handle)
        else:
            df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - report and let later nodes skip
        print(f"[load_data] Failed to load {path!r}: {exc}")
        return {"df": None}

    print(f"[load_data] Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return {"df": df}


def forecast(state: MaintenanceState) -> dict:
    """Fit SARIMAX on daily alarm counts (see tool_box.run_forecasting)."""
    if state.df is None:
        print("[forecast_node] Skipped: no data.")
        return {"forecast": None}
    from tool_box import run_forecasting

    # Each branch gets its own copy: run_forecasting re-indexes the frame in
    # place, and the anomaly branch is reading it at the same time.
    return {"forecast": run_forecasting(state.df.copy())}


def detect_anomalies(state: MaintenanceState) -> dict:
    """Train an autoencoder on alarm sequences and flag the outliers."""
    if state.df is None:
        print("[detect_anomalies_node] Skipped: no data.")
        return {"anomalies": pd.DataFrame()}
    from tool_box import run_anomaly_detection

    result = run_anomaly_detection(state.df.copy()) or {}
    return {"anomalies": pd.DataFrame(result.get("anomalies", []))}


def summarize_analysis(state: MaintenanceState) -> str:
    """Short plain-text summary of both analysis results for the answer step."""
    lines = []
    if state.forecast is not None:
        try:
            predicted = state.forecast.get_forecast(steps=30).predicted_mean
            lines.append(
                f"Forecast daily alarm count, next 30 days: mean {predicted.mean():.0f}, "
                f"peak {predicted.max():.0f}."
            )
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Forecast available but could not be summarised ({exc}).")
    if state.anomalies is not None and len(state.anomalies):
        lines.append(f"Anomaly detection flagged {len(state.anomalies)} unusual alarm sequences.")
    elif state.anomalies is not None:
        lines.append("Anomaly detection flagged no unusual alarm sequences.")
    return "\n".join(lines)


def rag_query(state: MaintenanceState) -> dict:
    """Answer the question from the service manual, with page and figure citations.

    Retrieval uses the technician's question alone. The analysis summary is added
    to the context afterwards, so it informs the answer without steering which
    manual pages are retrieved.
    """
    index_dir = state.manual_index_dir or os.getenv("MANUAL_INDEX_DIR", str(REPO_ROOT / "output"))
    if not os.path.isdir(os.path.join(index_dir, state.manual_name)):
        return {"rag_response": f"Processed manual not found: {state.manual_name!r} in {index_dir}",
                "figures": []}

    from llm_response import generate_answer_from_context
    from rag import RAG

    rag = RAG(state.manual_name, root=index_dir)
    chunks = rag.retrieve_context(state.rag_query)
    if not chunks:
        return {"rag_response": "I couldn't find anything relevant in this manual.", "figures": []}

    figures = rag.collect_figures(chunks)
    context = rag.build_context(chunks)
    if figures:
        context = f"{context}\n\n---\n\n{rag.describe_figures(figures)}"
    analysis = summarize_analysis(state)
    if analysis:
        context = (f"{context}\n\n---\n\nBackground from this machine's alarm data "
                   f"(not from the manual):\n{analysis}")

    answer = generate_answer_from_context(
        context=context,
        user_query=state.rag_query,
        model_name=os.getenv("COPILOT_MODEL", "deepseek-chat"),
        procedural=rag.is_procedural(state.rag_query),
        has_figures=bool(figures),
    )
    return {"rag_response": answer, "figures": figures}


def build_graph():
    builder = StateGraph(MaintenanceState)
    builder.add_node("load_data", load_data)
    builder.add_node("forecast_node", forecast)
    builder.add_node("detect_anomalies_node", detect_anomalies)
    builder.add_node("rag_query_node", rag_query)

    builder.set_entry_point("load_data")
    builder.add_edge("load_data", "forecast_node")
    builder.add_edge("load_data", "detect_anomalies_node")
    # A list of sources makes rag_query_node wait for both branches.
    builder.add_edge(["forecast_node", "detect_anomalies_node"], "rag_query_node")
    builder.add_edge("rag_query_node", END)
    return builder.compile()


if __name__ == "__main__":
    import argparse

    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="alarm log (.csv or .zip)")
    parser.add_argument("--manual", required=True, help="processed manual folder name")
    parser.add_argument("--index-dir", default="", help="directory of processed manuals")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()

    result = build_graph().invoke(MaintenanceState(
        data_path=args.data, manual_name=args.manual,
        manual_index_dir=args.index_dir, rag_query=args.question))
    print("\n" + (result["rag_response"] or "No response generated."))
