# Build contract (Python 3.13; allowed libs: numpy, scipy, scikit-learn, pydantic, fastapi, sqlalchemy, uvicorn, stdlib, pytest. No installs, no network.)

METRICS = ("cpu","memory","latency_ms","error_rate","rps")   # cpu/memory in percent, error_rate in percent
SCENARIOS = ("memory_leak","db_lockup","traffic_spike","latency_spike","cascading_500")

## ML (package sentinel.ml)
simulator.py: METRICS, SCENARIOS; class Simulator(seed=0): start(name) ("normal" stops a fault);
  step() -> {"metrics":{m:float}, "logs":[{"level":"INFO|WARN|ERROR","service":str,"message":str}], "label":str|None}
detector.py: class AnomalyDetector: classmethod train(seed=0); reset();
  update(metrics) -> {"score":float,"is_anomaly":bool,"votes":{"zscore":bool,"ewma":bool,"iforest":bool},
     "bands":{metric:[lo,hi]},"contributions":[{"metric":str,"z":float}]}   # all JSON-native types
templates.py: mask(message)->str; cluster_logs(logs)->[{"cluster":int,"template":str,"count":int,"level":str,"services":[str],"example":str}] by count desc
retrieval.py: load_postmortems()->list from sentinel/data/postmortems.json; class Retriever(docs): search(query,k=3)->
  [{"id","title","cause","remediation":[str],"score":float,"bm25_rank":int,"dense_rank":int,"confidence":float 0..1}]
commands.py: class CommandAnomalyDetector: classmethod train(seed=0); check(command)->{"score":float,"is_anomaly":bool,"votes":{"classifier":bool,"outlier":bool},"reasons":[{"feature":str,"z":float}]}
evaluate.py: run()->{"models":{"zscore"|"ewma"|"iforest"|"ensemble":{"precision","recall","f1","false_positive_rate","mttd",
     "confusion":{"tp","fp","fn","tn"}}},"by_scenario":{s:{"detected":int,"total":int,"mttd":float|null}},
     "feature_importance":[{"feature":str,"importance":float}],"retrieval":{"top1":float,"top3":float,"queries":int},"notes":[str]}

## Data
sentinel/data/postmortems.json: list of {"id":"PM-001","title","scenario": one of SCENARIOS or "other","symptoms":str,"cause":str,"remediation":[str]}

## HTTP API (same origin)
GET /api/state -> {"points":[Point],"incidents":[Incident],"clusters":[Cluster],"commands":[FlaggedCommand],"command_stats":{"checked":int,"flagged":int}}
FlaggedCommand = {"id":int,"ts":float,"command":str,"host":str,"user":str,"score":float,"is_anomaly":true,"votes":{"classifier":bool,"outlier":bool},"reasons":[{"feature","z"}]}
Point = {"ts":epoch seconds float,"metrics":{...},"score","is_anomaly","votes","bands"}
Incident = {"id":int,"started_at":float,"ended_at":float|null,"status":"open"|"resolved","peak_score":float,
            "contributions":[{"metric","z"}],"clusters":[Cluster],"matches":[Match]}
GET /api/stream : SSE, each data = {"type":"point","point":Point} | {"type":"incident","incident":Incident} | {"type":"clusters","clusters":[Cluster]} | {"type":"commands","commands":[FlaggedCommand],"stats":{"checked","flagged"}}
POST /api/simulate/{scenario|normal}  with header "x-sentinel: 1"
GET /api/evaluation -> evaluate.run() result, or HTTP 202 {"status":"running"} while computing (poll)
GET /api/incidents/{id}/replay -> {"incident":Incident,"points":[Point]}
POST /ingest/metrics  (JSON: the metrics)     POST /ingest/logs  (JSON: {"logs":[...]})
POST /ingest/commands (JSON: {"commands":[{"command":str 1..4000,"host"?:str,"user"?:str}], 1..500 entries; text only, never executed)
