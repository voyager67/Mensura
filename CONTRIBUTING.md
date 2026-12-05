# Contributing to MENSURA

## Scientific & Engineering Standards
1. **Attribution over novelty**: MENSURA is research infrastructure. Attribute established statistical methods accurately and never claim MENSURA invented G-theory, crossed mixed models, D-study allocation, PPI, or sequential confidence sequences.
2. **Strict validation gates**:
   - No variance component blocked by M3 diagnostics may be passed to an estimator.
   - No M4 estimator may feed M5/M6 unless it passes its preregistered validation criteria and is marked `STABLE`.
   - Never loosen a preregistered test threshold after observing output merely to pass.
3. **Evidence discipline**: Label features `STABLE`, `EXPERIMENTAL`, `PLANNED`, `UNAVAILABLE`, `UNIDENTIFIED`, or `FAILED`.
4. **CPU-first CI**: Never require a GPU or gated dataset download for `make test` or `make reproduce-quick`.
5. **Licensing**: Do not add dependencies with unknown or incompatible licenses; never redistribute benchmark item text (MMLU, GSM8K, AI2 ARC).
