# Test Matrix & Execution Evidence

| Suite | File | Tests | Local Sandbox Result (`Python 3.11.2`, `Pydantic 1.10.4`) |
|---|---|---|---|
| M1 Foundation | `tests/unit/test_m1_foundation.py` | 6 | PASS |
| M2 Adapters | `tests/adapters/test_m2_adapters.py` | 4 | PASS |
| M3 Design Diagnostics | `tests/unit/test_m3_design.py` | 6 | PASS |
| M4 Estimators & Recovery | `tests/statistical/test_m4_estimators.py` | 6 | PASS |
| M4 Numerical Checks (Production REML FD Gradient, 21-pt GH, Bootstrap) | `tests/statistical/test_m4_numerical_checks.py` | 3 | PASS |
| M5 Comparison, Power & MDE | `tests/statistical/test_m5_comparison_power.py` | 3 | PASS |
| M6 Allocation, PPI & Sequential CS | `tests/statistical/test_m6_allocation_ppi_seq.py` | 3 | PASS |
| M7 EvalCard & CLI | `tests/integration/test_m7_evalcard_cli.py` | 2 | PASS |
| M7 FastAPI & Dashboard | `tests/integration/test_m7_api_dashboard.py` | 3 | PASS |
| Property Invariants | `tests/property/test_invariants.py` | 5 | PASS |
| Defect Regressions | `tests/regression/test_defect_regressions.py` | 2 | PASS |
| Edge-Case, Zip-Slip Security & Certified Convex-GP Lower Bound | `tests/regression/test_edge_cases_security.py` | 3 | PASS |
| Reproducibility Determinism | `tests/reproducibility/test_determinism.py` | 1 | PASS |
| **Total Local CPU Suite** | **13 test modules** | **47** | **47/47 PASS** |

External CI matrix (`.github/workflows/ci.yml`) targets Python `3.11` (`pydantic>=1.10,<2.0` and `pydantic>=2.0,<3.0`), `3.12` (`pydantic>=2.0,<3.0`), and `3.13` (`pydantic>=2.0,<3.0`) with `ruff`, `mypy`, `pytest`, `reproduce_quick.py`, and `verify_release.py --core`.
