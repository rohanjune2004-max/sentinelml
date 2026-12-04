# SentinelML
Telemetry anomaly detection with log clustering and runbook retrieval, running fully locally.

![Live dashboard](docs/live.png)

## Quick start (Python 3.13, Node 22)
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cd web && npm install && npm run build && cd ..
    python -m sentinel.app             # http://127.0.0.1:8000

Tests: `python -m pytest -q`

Sending data to `/ingest/*` pauses the built-in simulator; pressing a scenario button resumes it.
The web type check and a clean `npm install` have not been run yet. Commit `web/package-lock.json` after the first install.

## Architecture
    simulator or /ingest/* -> bounded queue -> detector (z-score, EWMA, Isolation Forest; 2-of-3 vote)
                                            -> log templates and clusters
                                            -> incidents -> BM25 + LSA with rank fusion -> runbooks
    SQLite (SQLAlchemy) <- pipeline -> FastAPI, Server-Sent Events -> React + TypeScript dashboard

## Evaluation (SYNTHETIC data, 20 held-out fault episodes)
| Model | Precision | Recall | F1 | False positive rate |
|---|---|---|---|---|
| z-score | 1.00 | 0.95 | 0.97 | 0.000 |
| EWMA | 0.62 | 0.46 | 0.53 | 0.095 |
| Isolation Forest | 0.95 | 0.33 | 0.49 | 0.007 |
| Ensemble | 0.97 | 0.59 | 0.73 | 0.007 |

**The plain z-score beats the ensemble here.** The simulated baseline is nearly stationary, which
favours it. Whether the ensemble helps on real data is untested.
The ensemble detected 20 of 20 faults. Runbook retrieval, replayed through the live pipeline:
top-1 0.65, top-3 0.90 over 20 episodes; 19 of 20 faults produced a single incident. The quiet
period that closes an incident (30 points) was chosen on those same episodes, so treat both as optimistic.

## Evaluation on public data (NAB)
    git clone --depth 1 https://github.com/numenta/NAB ../NAB
    python -m sentinel.ml.nab ../NAB

24 real series (`realKnownCause`, `realAWSCloudwatch`), 48 labelled windows, single-metric form of
the detectors, no tuning. This is not the official NAB score. 10.6% of scored points are labelled anomalous.

| Model | Precision | Recall | F1 | Windows hit (of 48) | False alarm episodes |
|---|---|---|---|---|---|
| z-score | 0.25 | 0.16 | 0.20 | 23 | 291 |
| EWMA | 0.22 | 0.03 | 0.05 | 22 | 156 |
| Isolation Forest | 0.22 | 0.03 | 0.06 | 19 | 370 |
| Ensemble | 0.22 | 0.04 | 0.06 | 20 | 385 |

**These detectors perform poorly on real data**, and the ensemble does not beat the z-score.
Untested explanations: thresholds fitted on a short early period do not survive drift, and
requiring consecutive points suppresses coverage of long labelled windows.

### Tuning split (in progress)
The table above was computed on all 24 files before any tuning, so every file has been seen once.
Since then the files are split into 12 for tuning and 12 held out (`sentinel/data/nab_split.json`,
stratified by group, fixed before tuning). The held-out files have not been scored since the split.

    python -m sentinel.ml.nab ../NAB --split tune                      # fixed thresholds
    python -m sentinel.ml.nab ../NAB --split tune --window 2001 --quantile 99 --debounce 1
    python -m sentinel.ml.nab ../NAB --tune                            # grid, tuning split only

Findings on the tuning split only (not validated):
- Rolling quantile thresholds (`--window`) do not beat fixed ones. Best ensemble F1 0.039 vs 0.036
  for fixed thresholds with the same debounce, with more false alarm episodes (365 vs 247).
- Debounce matters more: with debounce 1, the z-score hits 22 of 23 windows rather than 9, but its
  false alarm episodes grow from 38 to 563.
- Point F1 rewards alarming often, so it is a poor objective on its own here.

## Command-log anomaly module (SYNTHETIC data)
`sentinel/ml/commands.py` flags obfuscated shell command lines. `CommandAnomalyDetector.train().check(cmd)`
returns a score, a decision and the most unusual features. It is not wired into the API or dashboard yet.

    python -m sentinel.ml.commands              # final report
    python -m sentinel.ml.commands --validate   # validation inside the training data

The decision comes from logistic regression on generic character statistics, trained on benign commands
and 5 obfuscation types. An Isolation Forest fitted on benign commands only is reported as a baseline.
Thresholds target 1% false positives on commands from templates the model has not seen.

Splits (`sentinel/ml/command_corpus.py`): benign templates, malicious payloads, address ranges and
obfuscation types are all separate between training and test. Malicious commands use reserved addresses only.

| Test set (500 commands each) | Classifier flagged | Classifier ROC AUC |
|---|---|---|
| Benign, unseen templates / fresh templates | 0.0% / 0.0% | n/a |
| 5 seen types, new payloads (mean) | 58% | 1.00 |
| 6 held-out types (mean) | 35% | 0.32 to 1.00 |
| 3 fresh types, written after the design was fixed (mean) | 48% | 1.00 |
| Plain malicious commands, no obfuscation | 0% | 0.80 |

Per type: octal escapes 100%, gzip+base64 60%, substring slicing 48%, and backslash insertion, string
reversal and glob paths 0%. Fresh: xxd hex 100%, brace expansion 45%, rot13 0%. The baseline flagged nothing.

**Read this with care:**
- The first test run used a different design (in-sample thresholds, character n-grams). It flagged 27%
  of benign commands from unseen templates, so its 87% detection on held-out types meant little. The
  design was then changed using validation inside the training data only. The held-out types had been
  seen once by then; the fresh types and fresh benign templates were written afterwards and scored once.
- The thresholds turned out stricter than intended: 0% false positives rather than 1%. Most AUCs are
  near 1.0, so a looser threshold would catch more, but none has been chosen without the test data.
- It detects obfuscation, not intent. Backslash insertion looks like ordinary commands to it (AUC 0.32).
- The generator, features and held-out types were all written by the same AI author, so these numbers are optimistic.

## Substitutions and limits
- FastAPI with SQLAlchemy Core on SQLite. Request bodies are validated by hand to keep a 512 KiB size cap,
  so `/docs` lists the routes but not their body schemas. Errors are JSON `{"detail": ...}`.
- React with esbuild rather than Next.js; plain CSS rather than Tailwind.
- "Dense" retrieval is TF-IDF + truncated SVD (LSA), not neural embeddings.
- Simulator and postmortems are fictional and AI-written; results are not production evidence.
- Ingested percentages must be 0 to 100.
- Single process. Throughput has not been load-tested.
- Intended for local use. Reads (`/api/state`, stream) have no authentication.

## Configuration
| Variable | Default | Purpose |
|---|---|---|
| SENTINEL_API_KEY | unset | Require `x-api-key` on ingest and simulate (the dashboard buttons do not send it) |
| SENTINEL_SIMULATE | 1 | Set 0 to use only your own data |
| SENTINEL_HOSTS | 127.0.0.1,localhost | Allowed Host headers |
| SENTINEL_BIND / PORT | 127.0.0.1 / 8000 | Listen address |

Built with AI assistance.
