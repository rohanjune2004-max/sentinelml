# SentinelML
Telemetry anomaly detection with log clustering and runbook retrieval, running fully locally.

![Live dashboard](docs/live.png)

## Quick start
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cd web && npm install && npm run build && cd ..
    python -m sentinel.app             # http://127.0.0.1:8000

Tests: `python -m pytest -q` (36 pass). Checked on Python 3.14.6 and Node 26 locally, and on Python 3.13
and Node 22 in CI, where the tests, `npm run typecheck` and `npm run build` pass.

Sending data to `/ingest/*` pauses the built-in simulator; pressing a scenario button resumes it.

## Architecture
    simulator or /ingest/* -> bounded queue -> detector (z-score, EWMA, Isolation Forest; 2-of-3 vote)
                                            -> log templates and clusters
                                            -> incidents -> BM25 + LSA with rank fusion -> runbooks
    SQLite (SQLAlchemy) <- pipeline -> FastAPI, Server-Sent Events -> React + TypeScript dashboard

All numbers below come from the commands shown next to them, except one marked experiment. Where a result is bad, it is reported as is.

## 1. Metric detectors on SYNTHETIC data
    python -m sentinel.ml.evaluate

20 test fault episodes (4 seeds x 5 scenarios), each 200 normal + 90 fault + 60 recovery points. The detector
was trained and thresholded on separate fault-free seeds, and no detector setting was tuned on the test episodes.

| Model | Precision | Recall | F1 | False positive rate | Mean time to detect (s) |
|---|---|---|---|---|---|
| z-score | 1.000 | 0.946 | 0.972 | 0.000 | 4.7 |
| EWMA | 0.624 | 0.457 | 0.528 | 0.095 | 4.8 |
| Isolation Forest | 0.946 | 0.328 | 0.487 | 0.007 | 2.7 |
| Ensemble | 0.966 | 0.591 | 0.734 | 0.007 | 4.8 |

- **The plain z-score beats the ensemble on every column**, including time to detect (4.7 s vs 4.8 s).
- EWMA has the worst false positive rate (9.5%). All 495 of its false positive points fall in the
  recovery phase after a fault, none before it.
- The ensemble detected 20 of 20 faults. Memory leaks took 16 s on average; the other scenarios took 2 s.
- Runbook retrieval: top-1 0.65, top-3 0.90 over 20 episodes. Each episode is replayed through the live
  pipeline, one simulated second per point, and the runbook matches of the first incident opened at or after
  the fault start are scored. The pipeline's query is that incident's contributing metrics plus its WARN/ERROR
  log-cluster templates. A hit means a returned postmortem's scenario equals the injected one; an episode with
  no incident would count as a miss.
- 19 of 20 episodes produced one incident; 1 produced two.
- **The incident and retrieval figures are not held out.** The 30-point quiet period that closes an incident
  was chosen after looking at incident fragmentation on these same test episodes, so both are optimistic.
  The detection table above does not use the pipeline and is not affected.

## 2. Metric detectors on public data (NAB)
    git clone --depth 1 https://github.com/numenta/NAB ../NAB      # measured at commit ea702d7
    python -m sentinel.ml.nab ../NAB

24 real series (`realKnownCause`, `realAWSCloudwatch`), 48 labelled windows, single-metric form of the
detectors, no tuning. This is not the official NAB score. 10.6% of scored points are labelled anomalous.

| Model | Precision | Recall | F1 | Windows hit (of 48) | False alarm episodes |
|---|---|---|---|---|---|
| z-score | 0.251 | 0.161 | 0.196 | 23 | 291 |
| EWMA | 0.220 | 0.030 | 0.053 | 22 | 156 |
| Isolation Forest | 0.218 | 0.033 | 0.057 | 19 | 370 |
| Ensemble | 0.223 | 0.036 | 0.062 | 20 | 385 |

**These detectors perform poorly on real data.** The best F1 is 0.196, fewer than half the windows are
hit, and the ensemble does not beat the z-score.

### Tuning attempts on NAB (tuning split only, not validated)
The table above covered all 24 files before any tuning. The files were then split into 12 for tuning and
12 held out (`sentinel/data/nab_split.json`, stratified by group, fixed before tuning). **The held-out
files have not been scored since the split, so none of the changes below has been validated.**

    python -m sentinel.ml.nab ../NAB --split tune [--window W --quantile Q --debounce D]
    python -m sentinel.ml.nab ../NAB --tune         # 36-setting grid, tuning split only

12 files, 23 labelled windows; 11.0% of scored points are labelled anomalous.

| Setting (tuning split) | z-score F1 | z-score windows hit | z-score false episodes | Ensemble F1 | Ensemble windows hit | Ensemble false episodes |
|---|---|---|---|---|---|---|
| Fixed thresholds, debounce 3 (original) | 0.098 | 9 | 38 | 0.012 | 7 | 3 |
| Fixed thresholds, debounce 1 | 0.118 | 22 | 563 | 0.036 | 20 | 247 |
| Rolling thresholds, best grid setting (window 2001, 99th percentile, debounce 1) | 0.076 | 22 | 439 | 0.039 | 20 | 365 |

- **Rolling quantile thresholds did not help.** Their best ensemble F1 (0.039) is about the same as
  fixed thresholds at the same debounce (0.036), with more false alarm episodes (365 vs 247), and the
  z-score got worse (0.076 vs 0.118).
- Lowering the debounce from 3 to 1 hits far more windows (z-score 9 to 22 of 23) at the cost of
  many more false alarm episodes (38 to 563).
- An experiment not kept in the code (so not reproducible from this repository), a rolling median
  band with a fixed width, reached z-score F1 0.147 but with 1,435 false alarm episodes on 12 files.
- Every F1 here is below 0.15. The settings with the best point F1 also raise the most false alarms.

## 3. Command obfuscation detector (SYNTHETIC data)
    python -m sentinel.ml.commands              # final report
    python -m sentinel.ml.commands --validate   # validation inside the training data

`sentinel/ml/commands.py` flags shell command lines that look **obfuscated**. **It is not a malware
detector:** in the results below it flagged 0% of plain malicious commands, and obfuscation can be harmless.
`CommandAnomalyDetector.train().check(cmd)` returns a score, a decision and the most unusual features.

In the app, send commands to `POST /ingest/commands` (same JSON, size and `x-api-key` rules as the other
ingest routes) and see flagged ones in the dashboard's **Command obfuscation** tab:

    curl -X POST http://127.0.0.1:8000/ingest/commands -H 'content-type: application/json' \
         -d '{"commands": [{"command": "ls -la /var/log", "host": "web01", "user": "dev"}]}'

- Body: `commands`, a list of 1 to 500 entries. `command` is 1 to 4,000 characters; longer ones are rejected,
  not truncated. `host` and `user` are optional and cut to 80 characters.
- Submitted commands are handled as text only. Nothing executes them, and a test blocks the usual ways
  of running a process while commands are ingested.
- Only flagged commands are stored (`commands` table). The others are only counted, since process start.
- Commands do not pause the metric simulator.
- The detector trains in the background at startup (2.5 s measured locally); the first batch waits for it.
The decision comes from logistic regression on character statistics, trained on benign commands and 5
obfuscation types. An Isolation Forest fitted on benign commands only is reported as a baseline.
Benign templates, payloads, address ranges and obfuscation types are separate between training and test
(`sentinel/ml/command_corpus.py`); malicious commands use reserved addresses only.

Final run, 500 commands per set:

| Test set | Classifier flagged | Classifier ROC AUC | Baseline flagged |
|---|---|---|---|
| Benign, unseen templates | 0.0% | n/a | 0.0% |
| Benign, fresh templates (written after the design was fixed) | 0.0% | n/a | 0.0% |
| 5 trained types, new payloads (mean) | 58.4% | 1.000 each | 0% |
| 6 held-out types (mean) | 34.6% | 0.315 to 1.000 | 0% |
| 3 fresh types (mean) | 48.3% | 1.000 each | 0% |
| Plain malicious commands, no obfuscation | 0.0% | 0.799 | 0% |

| Type | Group | Classifier flagged | Classifier ROC AUC |
|---|---|---|---|
| base64 | trained | 27.0% | 1.000 |
| quote insertion | trained | 44.4% | 1.000 |
| variable concatenation | trained | 25.2% | 1.000 |
| `${IFS}` spacing | trained | 95.6% | 1.000 |
| hex `printf` | trained | 100% | 1.000 |
| octal escapes | held out | 100% | 1.000 |
| gzip + base64 | held out | 59.8% | 1.000 |
| substring slicing | held out | 47.8% | 1.000 |
| backslash insertion | held out | **0%** | **0.315** |
| string reversal | held out | **0%** | 0.999 |
| glob paths | held out | **0%** | 0.973 |
| xxd hex | fresh | 100% | 1.000 |
| brace expansion | fresh | 44.8% | 1.000 |
| rot13 via `tr` | fresh | **0%** | 1.000 |

- **4 of 9 unseen types are never detected.** Backslash insertion scores lower than benign commands (ROC AUC 0.315).
- **The baseline never flagged an attack**, even where its ROC AUC was 1.000.
- **The threshold missed its target:** 0.0% false positives on unseen benign templates, against a target of 1%.
  In validation inside the training data (5 folds), the same method gave 3.1% false positives and
  detected 21.2% of the held-out training type.
- Even trained types are mostly missed at this threshold (base64 27.0%, variable concatenation 25.2%).
- **The first test run used a different design and was rejected.** It used in-sample thresholds and
  character n-grams. It flagged 27.2% of benign commands from unseen templates and 73.4% of plain malicious
  commands, so its 87% mean detection on held-out types was not meaningful. Later choices used only
  validation inside the training data. The held-out types had therefore been scored once before the
  final run; the fresh types and fresh benign templates had not.
- All data is synthetic and AI-written, by the same author as the features, who knew which types were held out.

## Substitutions and limits
- FastAPI with SQLAlchemy Core on SQLite. Request bodies are validated by hand to keep a 512 KiB size cap,
  so `/docs` lists the routes but not their body schemas. Errors are JSON `{"detail": ...}`.
- React with esbuild rather than Next.js; plain CSS rather than Tailwind.
- "Dense" retrieval is TF-IDF + truncated SVD (LSA), not neural embeddings.
- Simulator and postmortems are fictional and AI-written; results are not production evidence.
- Ingested percentages must be 0 to 100.
- Single process. Throughput has not been measured.
- Intended for local use. Reads (`/api/state`, stream) have no authentication.

## Configuration
| Variable | Default | Purpose |
|---|---|---|
| SENTINEL_API_KEY | unset | Require `x-api-key` on ingest and simulate (the dashboard buttons do not send it) |
| SENTINEL_SIMULATE | 1 | Set 0 to use only your own data |
| SENTINEL_HOSTS | 127.0.0.1,localhost | Allowed Host headers |
| SENTINEL_BIND / PORT | 127.0.0.1 / 8000 | Listen address |

Built with AI assistance.
