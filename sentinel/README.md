# MedTech Sentinel

Predictive maintenance dashboard for hospital biomedical equipment, with the
troubleshooting copilot in a side panel.

## What it shows

- **Fleet view.** Devices ranked by the probability of failure within 48 hours,
  with location, utilisation and maintenance history.
- **Work orders.** For a device at risk, the system drafts a work order with a
  suspected failure mode and a priority. A technician approves or defers it, and
  every decision is appended to an audit log.
- **Copilot.** Questions about the selected device are answered from its service
  manual, with page and figure citations. Voice input is supported.
- **Impact.** Reactive versus predictive maintenance on the held-out test slice.

## Layout

```
data/        FDA MAUDE ingestion and statistics, live openFDA recall and UDI lookups
simulator/   synthetic telemetry generator and a live producer
models/      risk model, work orders, priority, audit log, impact evaluation
copilot/     bridge to ../rag and voice input
ui/          Streamlit app
```

## Run

From this folder:

```bash
python simulator/telemetry_engine.py --devices 100 --days 120 --seed 7   # writes simulator/out_v2/telemetry.parquet
python models/risk_v2.py train                                           # retrains the risk model
streamlit run ui/app.py
```

The telemetry file is generated rather than stored because of its size. The
copilot panel needs processed manuals in `MANUAL_INDEX_DIR` (see the top-level
README) and API keys in `../.env`.

Optional live mode, in a second terminal:

```bash
python simulator/telemetry_producer.py
```

## Data

All telemetry is simulated. `data/PROVENANCE.md` classifies every variable as
real, manual-derived, expert-estimated, synthetic or model-calculated. MAUDE
reports are public FDA data and are used for failure categories only, never for
failure rates.
