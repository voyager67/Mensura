# Architecture Decision Record & Schema Migration Plan (Expansion Release)

## 1. Modular Monolith Decision
- **Baseline Preserved**: Live workspace `mensura/` @ `f84eded` (`v0.1.0rc1`, 47/47 baseline tests passing). Zero destructive rewrites of `core/`, `schema/`, `ingestion/`, `adapters/`, `design/`, `estimators/`, `comparison/`, `power/`, `allocation/`, `ppi/`, `sequential/`, or `reporting/`.
- **Architecture**: Modular monolith inside `src/mensura/` with strict module boundaries:
  - `platform/`: SQLite local metadata store (`db.py`), RBAC & audit log (`auth.py`), idempotent job runner (`jobs.py`), typed plugin registry (`plugins.py`).
  - Data/Trace Plane: `traces/` (B1), `agents/` (B7), `multimodal/` (B8).
  - Quality Analysis: `judges/` (B4), `integrity/` (B5), `annotation/` (B6), `slices/` (B10).
  - Production Intelligence & Research Workbench: `drift/` (B2), `ci/` (B3), `efficiency/` (B9), `workbench/` (B11 & B12).
  - Unified Interfaces: `cli/main.py` (all existing commands + 12 expansion command groups), `api/service.py` + `api/dashboard.html` (multi-view tabbed dashboard), `Dockerfile` + `compose.yaml`.

## 2. Schema Migration & Backward Compatibility
- `ScoreRecord v1` (`schema_version = "1.0.0"`) is preserved untouched.
- New platform entities (`TraceRecord`, `SpanRecord`, `AgentTrajectory`, `MediaArtifact`, `JudgeProfile`, `AnnotationProject`, `DriftMonitor`, `SliceDefinition`, `PriceSheet`, `ExperimentRun`, `ModelRegistryEntry`, `BenchmarkRegistryEntry`) live in dedicated versioned models alongside `ScoreRecord v1`.
- SQLite metadata store uses explicit `schema_migrations` tracking (`v1_core` -> `v2_platform_expansion`) with reversible `downgrade()` support and never mutates historical experiment manifests.
