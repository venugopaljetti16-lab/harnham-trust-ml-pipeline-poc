# Harnham — Contract Machine Learning Engineer POC

**Role:** Machine Learning Engineer (Contract) — Harnham
**Stack:** Python · Async ML Inference · Feature Store · Reproducible Training Pipelines
**Author:** Venu Gopal Jetti

---

## What This Demonstrates

Three production ML engineering components matching the Harnham contract role requirements:

| Module | Responsibility |
|---|---|
| `async_inference.py` | Async inference pipeline: priority queuing, batch aggregation, SLA tracking, backpressure |
| `feature_store.py` | Feature consistency: point-in-time read, schema validation, training/serving drift detection |
| `model_pipeline.py` | Reproducible training: dataset versioning, experiment tracking, evaluation gate, model promotion |

---

## Components

### 1. Async Inference Pipeline (`async_inference.py`)

Simulates an asynchronous ML inference pipeline for trust detection:

- **Priority queuing** — HIGH (real-time) > MEDIUM (near-real-time) > LOW (batch)
- **Batch aggregation** — configurable batch size for efficient GPU/CPU utilisation
- **SLA tracking** — per-request latency vs budget; compliance summary reporting
- **Backpressure** — drops LOW priority requests when queue reaches capacity
- **Monitoring** — SLA compliance %, drop rate, latency per tier

```python
pipeline = AsyncInferencePipeline("trust_model", batch_size=10)
pipeline.enqueue(InferenceRequest(id="r1", priority=RequestPriority.HIGH, ...))
result = pipeline.process_batch()
# result.sla_compliance_pct, result.avg_latency_ms, result.requests_dropped
```

### 2. Feature Store (`feature_store.py`)

Feature consistency layer ensuring training/serving parity:

- **Schema registry** — feature definitions with dtype, range constraints, nullability
- **Point-in-time reads** — retrieve feature vector exactly as it was at inference time (no data leakage)
- **Feature validation** — range checks, null checks, schema conformance
- **Drift detection** — compare serving mean to training baseline; warns at 10%, critical at 25% shift

```python
fs = FeatureStore()
fs.register_feature(FeatureDefinition("tx_amount", dtype="float", ...))
fs.record_training_stats("tx_amount", mean=50.0)
v = fs.read("user_123", as_of_ms=event_timestamp)   # point-in-time correct
reports = fs.detect_drift(serving_vectors)
# report.severity: NONE | WARNING | CRITICAL
```

### 3. Reproducible Training Pipeline (`model_pipeline.py`)

MLflow-inspired experiment tracking and model promotion:

- **Dataset versioning** — track S3/Databricks dataset versions and class balance
- **Experiment runs** — hyperparams, metrics, artifact URIs; full reproducibility
- **Evaluation gate** — accuracy ≥ 0.82, AUC ≥ 0.78, F1 ≥ 0.75; extreme imbalance check
- **Model promotion** — CANDIDATE → STAGING → PRODUCTION with audit log
- **Failure tracking** — failed runs recorded with reason for debugging

---

## Running the Tests

```bash
cd POC_Project/harnham-trust-ml-pipeline-poc
pytest test_platform.py -v
```

Expected: **31 tests passing**

---

## Skills Demonstrated

- Async ML inference pipelines (priority queuing, SLA tracking, backpressure — mirrors Kafka-backed serving)
- Feature store design (point-in-time correctness, training/serving consistency, drift detection)
- Reproducible training (dataset versioning, experiment tracking, evaluation gates — MLflow/SageMaker pattern)
- Trust/fraud ML domain (detection model patterns, class imbalance handling)
- Production ML observability (SLA compliance, drift monitoring, model promotion governance)
