"""
Tests for Harnham Contract ML Engineer Trust ML Pipeline POC.
Covers: AsyncInferencePipeline, FeatureStore, MLTrainingPipeline.
"""
import pytest
from async_inference import (
    AsyncInferencePipeline, InferenceRequest, RequestPriority,
    InferenceStatus,
)
from feature_store import (
    FeatureStore, FeatureDefinition, FeatureVector, FeatureStatus, DriftSeverity,
)
from model_pipeline import (
    MLTrainingPipeline, DatasetVersion, ModelStage, ExperimentStatus,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _req(req_id, priority=RequestPriority.MEDIUM, max_latency=500.0, features=None) -> InferenceRequest:
    return InferenceRequest(
        request_id=req_id,
        model_name="trust_model",
        features=features or {"tx_amount": 0.5, "velocity": 0.3},
        priority=priority,
        max_latency_ms=max_latency,
    )


def _dataset(records=2000, pos_rate=0.35) -> DatasetVersion:
    return DatasetVersion(
        dataset_id="trust_events",
        version="v2.0",
        record_count=records,
        positive_rate=pos_rate,
        feature_names=["tx_amount", "velocity", "age_days"],
        source_uri="s3://ml-data/trust/v2.0",
    )


def _good_metrics() -> dict:
    return {"accuracy": 0.90, "auc": 0.88, "f1": 0.85}


# ---------------------------------------------------------------------------
# AsyncInferencePipeline Tests
# ---------------------------------------------------------------------------

class TestAsyncInferencePipeline:
    def _pipe(self, batch_size=5):
        return AsyncInferencePipeline("trust_model", batch_size=batch_size)

    def test_enqueue_increases_queue_depth(self):
        pipe = self._pipe()
        pipe.enqueue(_req("r1"))
        assert pipe.get_queue_depth() == 1

    def test_process_batch_clears_queue(self):
        pipe = self._pipe(batch_size=3)
        for i in range(3):
            pipe.enqueue(_req(f"r{i}"))
        pipe.process_batch()
        assert pipe.get_queue_depth() == 0

    def test_high_priority_processed_first(self):
        pipe = self._pipe(batch_size=2)
        pipe.enqueue(_req("low", priority=RequestPriority.LOW))
        pipe.enqueue(_req("high", priority=RequestPriority.HIGH))
        pipe.process_batch()
        completed = pipe.get_completed()
        assert completed[0].request_id == "high"

    def test_completed_requests_have_results(self):
        pipe = self._pipe()
        pipe.enqueue(_req("r1"))
        pipe.process_batch()
        done = [r for r in pipe.get_completed() if r.status == InferenceStatus.COMPLETED]
        assert all(r.result is not None for r in done)

    def test_sla_met_for_high_priority_with_generous_budget(self):
        pipe = self._pipe()
        pipe.enqueue(_req("r1", priority=RequestPriority.HIGH, max_latency=500.0))
        pipe.process_batch()
        done = [r for r in pipe.get_completed() if r.request_id == "r1"][0]
        assert done.sla_met is True

    def test_sla_violated_for_low_priority_tight_budget(self):
        pipe = self._pipe()
        # LOW priority latency ~400ms + feature overhead, budget = 50ms → violation
        pipe.enqueue(_req("r1", priority=RequestPriority.LOW, max_latency=50.0))
        pipe.process_batch()
        done = [r for r in pipe.get_completed() if r.request_id == "r1"][0]
        assert done.sla_met is False

    def test_backpressure_drops_low_priority_when_queue_full(self):
        pipe = self._pipe()
        pipe.MAX_QUEUE_SIZE = 2
        pipe.enqueue(_req("r1"))
        pipe.enqueue(_req("r2"))
        result = pipe.enqueue(_req("r3", priority=RequestPriority.LOW))
        assert result is False
        dropped = [r for r in pipe.get_completed() if r.status == InferenceStatus.DROPPED]
        assert len(dropped) == 1

    def test_high_priority_not_dropped_when_queue_full(self):
        pipe = self._pipe()
        pipe.MAX_QUEUE_SIZE = 1
        pipe.enqueue(_req("r1"))
        result = pipe.enqueue(_req("r2", priority=RequestPriority.HIGH))
        assert result is True

    def test_flush_processes_all_remaining(self):
        pipe = self._pipe(batch_size=2)
        for i in range(6):
            pipe.enqueue(_req(f"r{i}"))
        pipe.flush()
        assert pipe.get_queue_depth() == 0

    def test_sla_compliance_summary(self):
        pipe = self._pipe()
        for i in range(3):
            pipe.enqueue(_req(f"r{i}", priority=RequestPriority.HIGH, max_latency=500.0))
        pipe.process_batch()
        summary = pipe.sla_compliance_summary()
        assert summary["total"] == 3
        assert summary["compliance_pct"] >= 0.0


# ---------------------------------------------------------------------------
# FeatureStore Tests
# ---------------------------------------------------------------------------

class TestFeatureStore:
    def _store(self):
        fs = FeatureStore()
        fs.register_feature(FeatureDefinition(
            feature_name="tx_amount", dtype="float",
            description="Transaction amount", expected_min=0.0, expected_max=10000.0,
        ))
        fs.register_feature(FeatureDefinition(
            feature_name="velocity", dtype="float",
            description="Tx velocity", expected_min=0.0, expected_max=1.0,
        ))
        return fs

    def _vec(self, entity_id="u1", ts=1000, features=None) -> FeatureVector:
        return FeatureVector(
            entity_id=entity_id,
            features=features or {"tx_amount": 50.0, "velocity": 0.3},
            timestamp_ms=ts,
        )

    def test_write_and_read_latest(self):
        fs = self._store()
        fs.write(self._vec(ts=1000))
        fs.write(self._vec(ts=2000, features={"tx_amount": 99.0, "velocity": 0.5}))
        v = fs.read("u1")
        assert v.features["tx_amount"] == 99.0

    def test_point_in_time_read(self):
        fs = self._store()
        fs.write(self._vec(ts=1000, features={"tx_amount": 50.0, "velocity": 0.3}))
        fs.write(self._vec(ts=3000, features={"tx_amount": 200.0, "velocity": 0.7}))
        v = fs.read("u1", as_of_ms=2000)
        assert v.features["tx_amount"] == 50.0

    def test_read_returns_none_for_unknown_entity(self):
        fs = self._store()
        assert fs.read("unknown") is None

    def test_point_in_time_before_all_vectors_returns_none(self):
        fs = self._store()
        fs.write(self._vec(ts=5000))
        assert fs.read("u1", as_of_ms=1000) is None

    def test_validation_passes_valid_vector(self):
        fs = self._store()
        results = fs.validate(self._vec())
        assert all(r.passed for r in results)

    def test_validation_fails_out_of_range(self):
        fs = self._store()
        results = fs.validate(self._vec(features={"tx_amount": 20000.0, "velocity": 0.3}))
        tx_result = next(r for r in results if r.feature_name == "tx_amount")
        assert not tx_result.passed

    def test_validation_fails_null_non_nullable(self):
        fs = self._store()
        results = fs.validate(self._vec(features={"tx_amount": None, "velocity": 0.3}))
        tx_result = next(r for r in results if r.feature_name == "tx_amount")
        assert not tx_result.passed

    def test_no_drift_within_tolerance(self):
        fs = self._store()
        fs.record_training_stats("tx_amount", 50.0)
        vectors = [self._vec(f"u{i}", features={"tx_amount": 51.0, "velocity": 0.3}) for i in range(5)]
        reports = fs.detect_drift(vectors)
        tx = next(r for r in reports if r.feature_name == "tx_amount")
        assert tx.severity == DriftSeverity.NONE

    def test_warning_drift(self):
        fs = self._store()
        fs.record_training_stats("tx_amount", 50.0)
        # 15% shift → warning
        vectors = [self._vec(f"u{i}", features={"tx_amount": 57.5, "velocity": 0.3}) for i in range(5)]
        reports = fs.detect_drift(vectors)
        tx = next(r for r in reports if r.feature_name == "tx_amount")
        assert tx.severity == DriftSeverity.WARNING

    def test_critical_drift(self):
        fs = self._store()
        fs.record_training_stats("tx_amount", 50.0)
        # 40% shift → critical
        vectors = [self._vec(f"u{i}", features={"tx_amount": 70.0, "velocity": 0.3}) for i in range(5)]
        reports = fs.detect_drift(vectors)
        tx = next(r for r in reports if r.feature_name == "tx_amount")
        assert tx.severity == DriftSeverity.CRITICAL


# ---------------------------------------------------------------------------
# MLTrainingPipeline Tests
# ---------------------------------------------------------------------------

class TestMLTrainingPipeline:
    def _pipeline(self):
        return MLTrainingPipeline()

    def test_start_run_creates_experiment(self):
        p = self._pipeline()
        run = p.start_run("run-1", "trust_model", _dataset(), {"lr": 0.01})
        assert run.status == ExperimentStatus.RUNNING

    def test_start_run_rejects_small_dataset(self):
        p = self._pipeline()
        with pytest.raises(ValueError):
            p.start_run("run-1", "trust_model", _dataset(records=100), {})

    def test_complete_run_logs_metrics(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(), {"lr": 0.01})
        run = p.complete_run("run-1", _good_metrics(), "s3://models/v1")
        assert run.status == ExperimentStatus.COMPLETED
        assert run.metrics["accuracy"] == 0.90

    def test_promotion_to_staging_passes(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(), {"lr": 0.01})
        p.complete_run("run-1", _good_metrics(), "s3://models/v1")
        decision = p.evaluate_for_promotion("run-1", ModelStage.STAGING)
        assert decision.approved is True
        assert decision.target_stage == ModelStage.STAGING

    def test_promotion_fails_low_accuracy(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(), {"lr": 0.01})
        p.complete_run("run-1", {"accuracy": 0.70, "auc": 0.88, "f1": 0.85}, "s3://models/v1")
        decision = p.evaluate_for_promotion("run-1", ModelStage.STAGING)
        assert decision.approved is False
        assert any("accuracy" in r.lower() for r in decision.reasons)

    def test_promotion_fails_low_auc(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(), {"lr": 0.01})
        p.complete_run("run-1", {"accuracy": 0.90, "auc": 0.60, "f1": 0.85}, "s3://models/v1")
        decision = p.evaluate_for_promotion("run-1", ModelStage.STAGING)
        assert decision.approved is False

    def test_promotion_warns_on_imbalanced_dataset(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(pos_rate=0.30), {"lr": 0.01})
        p.complete_run("run-1", _good_metrics(), "s3://models/v1")
        decision = p.evaluate_for_promotion("run-1", ModelStage.STAGING)
        # mildly imbalanced → warning not failure
        assert decision.approved is True
        assert len(decision.warnings) >= 1

    def test_promotion_fails_extreme_imbalance(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(pos_rate=0.98), {"lr": 0.01})
        p.complete_run("run-1", _good_metrics(), "s3://models/v1")
        decision = p.evaluate_for_promotion("run-1", ModelStage.STAGING)
        assert decision.approved is False

    def test_promoted_model_in_registry(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(), {})
        p.complete_run("run-1", _good_metrics(), "s3://models/v1")
        p.evaluate_for_promotion("run-1", ModelStage.STAGING)
        registered = p.get_registered_models("trust_model")
        assert len(registered) == 1
        assert registered[0]["stage"] == ModelStage.STAGING.value

    def test_fail_run_records_failure(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(), {})
        run = p.fail_run("run-1", "OOM during training")
        assert run.status == ExperimentStatus.FAILED

    def test_audit_log_contains_all_events(self):
        p = self._pipeline()
        p.start_run("run-1", "trust_model", _dataset(), {})
        p.complete_run("run-1", _good_metrics(), "s3://models/v1")
        p.evaluate_for_promotion("run-1", ModelStage.STAGING)
        events = [e["event"] for e in p.get_audit()]
        assert "run_started" in events
        assert "run_completed" in events
        assert "promoted" in events
