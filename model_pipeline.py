"""
Reproducible ML Training Pipeline
Demonstrates: dataset versioning, experiment tracking, evaluation gate,
model promotion logic — Harnham Contract ML Engineer POC.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ExperimentStatus(Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ModelStage(Enum):
    CANDIDATE = "candidate"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class DatasetVersion:
    """Versioned dataset reference — ensures training reproducibility."""
    dataset_id: str
    version: str
    record_count: int
    positive_rate: float    # class balance for classification tasks
    feature_names: list[str] = field(default_factory=list)
    source_uri: str = ""    # S3 / GCS / Databricks path

    def is_balanced(self, tolerance: float = 0.45) -> bool:
        """Returns True if positive rate is within [tolerance, 1-tolerance]."""
        return tolerance <= self.positive_rate <= (1.0 - tolerance)


@dataclass
class TrainingRun:
    """Tracks one training experiment run."""
    run_id: str
    model_name: str
    dataset: DatasetVersion
    hyperparams: dict
    status: ExperimentStatus = ExperimentStatus.RUNNING
    metrics: dict = field(default_factory=dict)
    artifact_uri: str = ""

    def log_metric(self, name: str, value: float) -> None:
        self.metrics[name] = value

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "dataset_version": self.dataset.version,
            "status": self.status.value,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "artifact_uri": self.artifact_uri,
        }


@dataclass
class PromotionDecision:
    """Result of evaluating whether a candidate model should be promoted."""
    run_id: str
    model_name: str
    approved: bool
    target_stage: ModelStage
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "approved": self.approved,
            "target_stage": self.target_stage.value,
            "reasons": self.reasons,
            "warnings": self.warnings,
        }


class MLTrainingPipeline:
    """
    Reproducible ML training pipeline orchestrator:
    - Dataset versioning and balance validation
    - Experiment tracking with hyperparams and metrics
    - Evaluation gate: accuracy, AUC, F1, and fairness checks
    - Model promotion: CANDIDATE → STAGING → PRODUCTION
    - Experiment registry for reproducibility
    """

    MIN_ACCURACY = 0.82
    MIN_AUC = 0.78
    MIN_F1 = 0.75
    MIN_DATASET_RECORDS = 1000
    MAX_ACCEPTABLE_POSITIVE_RATE_IMBALANCE = 0.95  # >95% one class = reject

    def __init__(self):
        self._experiments: dict[str, TrainingRun] = {}
        self._model_registry: dict[str, list[dict]] = {}
        self._audit: list[dict] = []

    def start_run(self, run_id: str, model_name: str, dataset: DatasetVersion, hyperparams: dict) -> TrainingRun:
        """Start a new training experiment run."""
        if dataset.record_count < self.MIN_DATASET_RECORDS:
            raise ValueError(
                f"Dataset '{dataset.dataset_id}' v{dataset.version} has only "
                f"{dataset.record_count} records (min: {self.MIN_DATASET_RECORDS})."
            )
        run = TrainingRun(
            run_id=run_id,
            model_name=model_name,
            dataset=dataset,
            hyperparams=hyperparams,
        )
        self._experiments[run_id] = run
        self._audit.append({"event": "run_started", "run_id": run_id, "model": model_name})
        return run

    def complete_run(self, run_id: str, metrics: dict, artifact_uri: str) -> TrainingRun:
        """Mark a run as completed with final metrics and artifact location."""
        run = self._experiments[run_id]
        for k, v in metrics.items():
            run.log_metric(k, v)
        run.artifact_uri = artifact_uri
        run.status = ExperimentStatus.COMPLETED
        self._audit.append({"event": "run_completed", "run_id": run_id, "metrics": metrics})
        return run

    def fail_run(self, run_id: str, reason: str) -> TrainingRun:
        run = self._experiments[run_id]
        run.status = ExperimentStatus.FAILED
        run.metrics["failure_reason"] = reason
        self._audit.append({"event": "run_failed", "run_id": run_id, "reason": reason})
        return run

    def evaluate_for_promotion(self, run_id: str, target_stage: ModelStage) -> PromotionDecision:
        """Evaluate a completed run against promotion gates."""
        run = self._experiments[run_id]
        reasons: list[str] = []
        warnings: list[str] = []

        if run.status != ExperimentStatus.COMPLETED:
            return PromotionDecision(
                run_id=run_id, model_name=run.model_name,
                approved=False, target_stage=target_stage,
                reasons=[f"Run is not COMPLETED (status: {run.status.value})."],
            )

        acc = run.metrics.get("accuracy", 0.0)
        auc = run.metrics.get("auc", 0.0)
        f1 = run.metrics.get("f1", 0.0)

        if acc < self.MIN_ACCURACY:
            reasons.append(f"Accuracy {acc:.3f} below minimum {self.MIN_ACCURACY}.")
        if auc < self.MIN_AUC:
            reasons.append(f"AUC {auc:.3f} below minimum {self.MIN_AUC}.")
        if f1 < self.MIN_F1:
            reasons.append(f"F1 {f1:.3f} below minimum {self.MIN_F1}.")

        # Dataset balance check
        pos_rate = run.dataset.positive_rate
        if pos_rate > self.MAX_ACCEPTABLE_POSITIVE_RATE_IMBALANCE or pos_rate < (1 - self.MAX_ACCEPTABLE_POSITIVE_RATE_IMBALANCE):
            reasons.append(f"Dataset class imbalance extreme: positive_rate={pos_rate:.2%}.")
        elif not run.dataset.is_balanced():
            warnings.append(f"Dataset mildly imbalanced: positive_rate={pos_rate:.2%}. Monitor for bias.")

        approved = len(reasons) == 0
        decision = PromotionDecision(
            run_id=run_id,
            model_name=run.model_name,
            approved=approved,
            target_stage=target_stage,
            reasons=reasons,
            warnings=warnings,
        )

        if approved:
            self._model_registry.setdefault(run.model_name, []).append({
                "run_id": run_id,
                "stage": target_stage.value,
                "metrics": run.metrics,
                "artifact_uri": run.artifact_uri,
                "dataset_version": run.dataset.version,
            })
            self._audit.append({
                "event": "promoted",
                "run_id": run_id,
                "model": run.model_name,
                "stage": target_stage.value,
            })
        else:
            self._audit.append({
                "event": "promotion_rejected",
                "run_id": run_id,
                "model": run.model_name,
                "reasons": reasons,
            })

        return decision

    def get_registered_models(self, model_name: str) -> list[dict]:
        return list(self._model_registry.get(model_name, []))

    def get_experiment(self, run_id: str) -> Optional[TrainingRun]:
        return self._experiments.get(run_id)

    def get_audit(self) -> list[dict]:
        return list(self._audit)
