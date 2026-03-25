"""
ML Feature Store — Consistency & Point-in-Time Correctness
Demonstrates: feature versioning, training/serving consistency,
drift detection, and feature validation — Harnham ML Engineer POC.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class FeatureStatus(Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    EXPERIMENTAL = "experimental"


class DriftSeverity(Enum):
    NONE = "none"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class FeatureDefinition:
    """Schema definition for a feature in the feature store."""
    feature_name: str
    dtype: str                          # float | int | bool | str
    description: str
    version: int = 1
    status: FeatureStatus = FeatureStatus.ACTIVE
    expected_min: Optional[float] = None
    expected_max: Optional[float] = None
    nullable: bool = False


@dataclass
class FeatureVector:
    """A point-in-time snapshot of features for one entity."""
    entity_id: str
    features: dict[str, Any]
    timestamp_ms: int                   # epoch ms — point-in-time correctness
    version: int = 1


@dataclass
class DriftReport:
    """Drift assessment for a single feature."""
    feature_name: str
    severity: DriftSeverity
    training_mean: float
    serving_mean: float
    drift_magnitude: float
    message: str

    def to_dict(self) -> dict:
        return {
            "feature_name": self.feature_name,
            "severity": self.severity.value,
            "training_mean": round(self.training_mean, 4),
            "serving_mean": round(self.serving_mean, 4),
            "drift_magnitude": round(self.drift_magnitude, 4),
            "message": self.message,
        }


@dataclass
class ValidationResult:
    feature_name: str
    passed: bool
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "feature_name": self.feature_name,
            "passed": self.passed,
            "violations": self.violations,
        }


class FeatureStore:
    """
    Feature store for ML training/serving consistency:
    - Feature schema registry with versioning
    - Point-in-time feature retrieval (training/serving parity)
    - Feature validation against schema constraints
    - Training vs serving distribution drift detection
    """

    DRIFT_WARNING_THRESHOLD = 0.10     # 10% shift in mean
    DRIFT_CRITICAL_THRESHOLD = 0.25    # 25% shift

    def __init__(self):
        self._schema: dict[str, FeatureDefinition] = {}
        self._store: dict[str, list[FeatureVector]] = {}  # entity_id → vectors
        self._training_stats: dict[str, float] = {}        # feature_name → training mean

    def register_feature(self, definition: FeatureDefinition) -> None:
        self._schema[definition.feature_name] = definition

    def record_training_stats(self, feature_name: str, mean: float) -> None:
        """Record the training-time distribution mean for drift comparison."""
        self._training_stats[feature_name] = mean

    def write(self, vector: FeatureVector) -> None:
        """Write a feature vector to the store for a given entity."""
        self._store.setdefault(vector.entity_id, []).append(vector)

    def read(self, entity_id: str, as_of_ms: Optional[int] = None) -> Optional[FeatureVector]:
        """
        Point-in-time correct feature read.
        Returns the most recent vector at or before `as_of_ms`.
        If as_of_ms is None, returns the latest vector.
        """
        vectors = self._store.get(entity_id, [])
        if not vectors:
            return None
        if as_of_ms is None:
            return max(vectors, key=lambda v: v.timestamp_ms)
        eligible = [v for v in vectors if v.timestamp_ms <= as_of_ms]
        if not eligible:
            return None
        return max(eligible, key=lambda v: v.timestamp_ms)

    def validate(self, vector: FeatureVector) -> list[ValidationResult]:
        """Validate a feature vector against registered schema constraints."""
        results: list[ValidationResult] = []
        for feat_name, definition in self._schema.items():
            violations: list[str] = []
            value = vector.features.get(feat_name)

            if value is None:
                if not definition.nullable:
                    violations.append(f"Feature '{feat_name}' is null but nullable=False.")
                results.append(ValidationResult(feat_name, passed=len(violations) == 0, violations=violations))
                continue

            # Range checks for numeric features
            if definition.dtype in ("float", "int"):
                if definition.expected_min is not None and value < definition.expected_min:
                    violations.append(
                        f"Value {value} below min {definition.expected_min} for '{feat_name}'."
                    )
                if definition.expected_max is not None and value > definition.expected_max:
                    violations.append(
                        f"Value {value} above max {definition.expected_max} for '{feat_name}'."
                    )

            results.append(ValidationResult(feat_name, passed=len(violations) == 0, violations=violations))
        return results

    def detect_drift(self, serving_vectors: list[FeatureVector]) -> list[DriftReport]:
        """
        Compare serving distribution (mean) vs training stats for drift.
        Only computes drift for features with recorded training stats.
        """
        if not serving_vectors:
            return []

        reports: list[DriftReport] = []
        feature_names = set(self._training_stats.keys())

        for feat_name in feature_names:
            training_mean = self._training_stats[feat_name]
            values = [
                v.features[feat_name]
                for v in serving_vectors
                if feat_name in v.features and isinstance(v.features[feat_name], (int, float))
            ]
            if not values:
                continue
            serving_mean = sum(values) / len(values)
            if training_mean == 0:
                drift_magnitude = abs(serving_mean)
            else:
                drift_magnitude = abs(serving_mean - training_mean) / abs(training_mean)

            if drift_magnitude >= self.DRIFT_CRITICAL_THRESHOLD:
                severity = DriftSeverity.CRITICAL
                msg = f"CRITICAL drift on '{feat_name}': serving mean {serving_mean:.4f} vs training {training_mean:.4f} ({drift_magnitude:.1%} shift)."
            elif drift_magnitude >= self.DRIFT_WARNING_THRESHOLD:
                severity = DriftSeverity.WARNING
                msg = f"WARNING drift on '{feat_name}': {drift_magnitude:.1%} shift from training mean."
            else:
                severity = DriftSeverity.NONE
                msg = f"No drift on '{feat_name}': {drift_magnitude:.1%} shift — within tolerance."

            reports.append(DriftReport(
                feature_name=feat_name,
                severity=severity,
                training_mean=training_mean,
                serving_mean=serving_mean,
                drift_magnitude=drift_magnitude,
                message=msg,
            ))
        return reports

    def get_schema(self) -> dict[str, FeatureDefinition]:
        return dict(self._schema)
