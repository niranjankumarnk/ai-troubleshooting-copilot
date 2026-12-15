# AI Troubleshooting Copilot for Equipment Maintenance

An agent workflow that reads machine alarm data, runs analysis tools, and answers
repair questions from the equipment's service manual, citing the pages and
diagrams it used.

![Agent workflow](docs/workflow_diagram.png)

## What it does

1. **Reads maintenance data.** `load_data` loads an alarm log (timestamp, machine,
   alarm code) into a shared state object.
2. **Runs two analysis tools in the same step.** `detect_anomalies_node` trains an
   autoencoder on alarm sequences and flags the unusual ones. `forecast_node` fits
   a SARIMAX model and forecasts daily alarm volume for the next 30 days.
3. **Answers from the manual.** `rag_query_node` retrieves the relevant manual
   pages for the technician's question, adds a short summary of both analysis
   results, and writes a step-by-step answer. Every extract carries its page
   number, and figures are cited inline as `[FIGURE n]` so they can be shown next
   to the step they illustrate.

The workflow is a LangGraph `StateGraph`, defined in [`agent/graph.py`](agent/graph.py).

## Repository layout

| Folder | Contents |
|---|---|
| `agent/` | The LangGraph workflow (`graph.py`), the analysis tools (`tool_box.py`) and a notebook that draws and runs the graph. |
| `rag/` | Manual processing and retrieval: PDF extraction, chunking, figure detection, hybrid search (FAISS embeddings + BM25), answer prompts, and a Streamlit app for uploading and querying manuals. |
| `sentinel/` | MedTech Sentinel, a dashboard for hospital equipment built around the copilot: failure-risk model, drafted work orders with technician approval, audit log. See [`sentinel/README.md`](sentinel/README.md). |

## How the copilot answers

- **Hybrid search.** Embedding and keyword results are merged by reciprocal rank,
  so a reworded question still finds the right page.
- **Safety first.** Warnings and cautions come before the steps, followed by
  tools, part numbers and settings exactly as the manual states them.
- **No guessing.** If the manual does not cover the question, the answer says so.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then add your API keys
```

You need an OpenAI key for embeddings, and either a DeepSeek key or an OpenAI
chat model (`COPILOT_MODEL=gpt-4.1-mini`) for answers.

**Data is not included.** Bring your own:

- **Alarm log:** the public [ALPI dataset](https://ieee-dataport.org/open-access/alarm-logs-packaging-industry-alpi)
  (alarm logs of industrial packaging machines).
- **Service manual:** any equipment manual as a PDF. Manuals are copyrighted by
  their manufacturers, so none are stored in this repository.

## Run

Process a manual (this creates `output/<manual name>/`):

```bash
streamlit run rag/app.py
```

Run the agent workflow:

```bash
python agent/graph.py \
  --data path/to/alarms_log_data.zip \
  --manual "<manual name>" \
  --question "How do I replace the battery?"
```

Run the dashboard: see [`sentinel/README.md`](sentinel/README.md).

## Results so far

| | |
|---|---|
| Failure prediction | AUC 0.995 and PR-AUC 0.852 for "fails within 48 hours", tested on devices and dates held out from training. |
| Early warning | 11 of 11 failures in the held-out slice were flagged beforehand, at about 1.4 alerts per day across 30 devices. |

These numbers come from **simulated** device telemetry (100 devices, 120 days),
not from a hospital. Failure categories are taken from the public FDA MAUDE
database. No patient or hospital records are used. How each variable was
produced is listed in [`sentinel/data/PROVENANCE.md`](sentinel/data/PROVENANCE.md).

## Status and limits

- The graph has been run end to end with real data loading and real manual
  retrieval and answering. In that run the two analysis tools were replaced by
  stand-ins; the full autoencoder and SARIMAX tools were last run from the
  original notebook and have not been re-run inside this version of the graph.
- Work orders are drafted by the risk model and rules in the dashboard. They are
  not yet a step in the agent graph.
- Alerts are risk flags in the dashboard. Nothing is sent by email or SMS.
- Dependencies in `requirements.txt` are not pinned.

## Acknowledgements

The alarm-analysis tools and the first version of the manual chatbot come from a
team capstone project at Binghamton University
([Nurath/Capstone](https://github.com/Nurath/Capstone)).
