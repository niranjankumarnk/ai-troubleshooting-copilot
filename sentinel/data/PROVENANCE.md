# Data Provenance — MedTech Sentinel

Every variable in the system is classified as one of:
**Real public data** · **Manual-derived** · **Expert-estimated** · **Synthetically generated** · **Model-calculated**

## Real public data
| Variable | Source | Notes |
|---|---|---|
| Adverse-event reports, failure-mode taxonomy (`product_problems`), narratives | FDA MAUDE via openFDA (`device/event`) | 3,662 reports across 6 device families. Used to identify *plausible problem categories only* — FDA states MAUDE cannot establish incidence, failure rates, or causality, so no probability in the simulator is tuned to MAUDE counts. |
| Device recalls (status, reason, firm, date) | openFDA `device/recall` | Live queries, 24h cache (`fda_live.py`). |
| Device identity (UDI-DI, company, model) | AccessGUDID via openFDA `device/udi` | (`gudid_live.py`) |
| Service-manual content, part numbers, figures, procedures | Manufacturer service manuals (Philips, GE, Ohmeda, Bear) | Copilot answers cite manual pages; RAG indexes built in the capstone pipeline. |

## Manual-derived
| Variable | Notes |
|---|---|
| Copilot troubleshooting steps, tools & parts lists, safety warnings | Extracted verbatim from the manuals by retrieval; the LLM is instructed to use only manual extracts. |
| Fault → component mapping in work orders | Informed by manual service sections (e.g., battery module part numbers). |

## Expert-estimated
| Variable | Notes |
|---|---|
| Department utilization baselines (ICU 22h/day, etc.) | Plausible-range estimates; to be reviewed by biomedical engineers before any external claim. |
| Downtime economics ($/hour by department, hours saved per caught failure) | Editable assumptions in the dashboard sidebar; defaults are order-of-magnitude estimates, not measurements. |
| Fault progression speeds, PM restoration effect, wrong-repair rate (12%) | Chosen for plausibility and variety, not calibrated to any real fleet. |

## Synthetically generated
| Variable | Notes |
|---|---|
| The device fleet (IDs, locations, ages, histories) | `fleet_sim.py` / `telemetry_engine.py`. |
| All telemetry (battery %, temperature, calibration drift, alarms, network disconnects, utilization) | Generated from a hidden per-device health process H_t; observables derive from H_t + noise, false alarms, and ~0.7% missing measurements. |
| Failure events and `failure_within_48h` labels | From the hidden fault process — never from any model's risk score (prevents label circularity). |
| Maintenance records/outcomes | Simulated work orders, incl. incorrect-repair outcomes. |

## Model-calculated
| Variable | Notes |
|---|---|
| Risk scores, failure ETAs, 7-day alarm volume, priority scores | Computed by `models/` from (synthetic) inputs. |
| Baseline classifier metrics (AUC 0.995 / PR-AUC 0.852, top-5 event detection 97%) | Evaluated with device-level train/test split **and** time cutoff (`out_v2/split.json`); features are observables only — `latent_health` and `injected_fault` are excluded from any model input. |

## Standing rules
1. Simulated content is always labeled as simulated in the UI and in presentations.
2. MAUDE informs *categories*, never *rates*.
3. `latent_health` / `injected_fault` are ground-truth-only columns: never model features.
4. Real hospital data (future pilot) enters only after de-identification (HIPAA Safe Harbor or Expert Determination), a data-use agreement, clinical-engineering approval, and an IRB determination.
