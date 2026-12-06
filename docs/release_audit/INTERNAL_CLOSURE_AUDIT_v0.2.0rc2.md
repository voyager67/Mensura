# MENSURA Internal Closure Audit (`v0.2.0rc2`)

**Date:** 2026-12-06 | **Version:** `0.2.0rc2` | **Status:** `INTERNAL RC READY FOR EXTERNAL VALIDATION`

## 1. Summary of Internal Closure Corrections (`v0.2.0rc1` -> `v0.2.0rc2`)

1. **Authentication & Authorization Hardening (`src/mensura/platform/auth.py`, `src/mensura/api/service.py`)**:
   - Eliminated caller-supplied `X-Mensura-Role` / `X-Mensura-Actor` header trust completely.
   - Implemented server-validated `TokenAuthProvider` using constant-time `hmac.compare_digest` Bearer token lookup.
   - Separated `production` mode (fails closed with HTTP 401 when unconfigured or missing/invalid token) from `local_dev` mode (least-privilege non-admin fallback only when zero tokens are configured; admin/owner routes still require a configured admin/owner Bearer token).
   - Verified full RBAC matrix (`401` unauthenticated, `403` forbidden, `viewer`, `annotator`, `researcher`, `admin`, `owner`) with immutable audit events.
2. **AgentEval Sandbox Honesty & Resource Limits (`src/mensura/agents/evaluator.py`)**:
   - Explicitly raises `FeatureUnavailableError` when `allow_untrusted_code=True` rather than silently downgrading to an ordinary subprocess.
   - Enforces POSIX `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_CORE=0`, fresh temp working directory, stripped environment, and clean timeout handling for trusted local fixtures, returning `"isolation_level": "trusted_fixture_rlimit_subprocess"` and `"safe_for_untrusted_code": False`.
3. **Durable SQLite Persistence (`src/mensura/platform/db.py`, `src/mensura/api/service.py`)**:
   - Added reversible Schema Migration v3 (`datasets`, `experiments`, `trace_spans` tables alongside `workspaces`, `projects`, `audit_events`, `jobs`, `entity_store`) with WAL mode on disk and ANSI SQL PostgreSQL-compatible DDL.
   - Replaced in-memory Python dicts/lists in `service.py` with durable `MetadataStore` reads/writes for datasets, experiments, trace spans, annotation workspaces, media artifacts, workbench runs, and reproduction bundles.
   - Added explicit `DELETE /api/datasets/{id}`, `GET /api/datasets/{id}/export`, and `DELETE /api/traces/{id}` endpoints.
   - Verified end-to-end survival across application restarts on disk.
4. **Full B1–B12 REST API & 9-Tab Dashboard Completion (`src/mensura/api/service.py`, `src/mensura/api/dashboard.html`)**:
   - Added missing REST endpoints for B6 HumanReview, B8 Multimodal artifacts/metrics, B11 Workbench runs (with HTTP 409 immutability enforcement), and B12 Reproduction bundles.
   - Completed all 9 dashboard tabs wired to live backend endpoints (zero decorative controls) with a Bearer token header input.
5. **Release Verifier & Documentation Reconciliation (`scripts/verify_release.py`, `README.md`, `docs/`)**:
   - Upgraded `verify_release.py` to distinguish all 5 gate states (`INTERNAL_PASSED`, `INTERNAL_FAILED`, `ENV_BLOCKED`, `EXTERNAL_PASSED`, `EXTERNAL_NOT_RUN`), dynamically parse actual test counts, and audit all B1–B12 modules.
   - Created authoritative `docs/release_audit/EXTERNAL_VALIDATION_HANDOFF.md`.

## 2. License, Packaging & Clean-Install Verification

- `LICENSE` (Apache-2.0), `NOTICE`, and `THIRD_PARTY_NOTICES.md` verified present and included in wheel/sdist metadata.
- Built `dist/mensura-0.2.0rc2-py3-none-any.whl` and `dist/mensura-0.2.0rc2.tar.gz`.
- Verified clean out-of-tree installation from the built wheel and CLI execution (`mensura --version` -> `0.2.0rc2`).

## 3. External Validation Verdict

Internal closure is complete and verified (`66/66` internal tests passed, `0` failed, `0` skipped, `0` AST static lint/typing issues). **MENSURA `v0.2.0rc2` is ready for external validation** via `docs/release_audit/EXTERNAL_VALIDATION_HANDOFF.md`. It is **not** certified as externally validated until those external checks are executed and pass.
