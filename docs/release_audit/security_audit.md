# Security Audit

- **Credentials / Secrets:** Zero hardcoded API keys, tokens, or credentials in repository.
- **Redaction:** Structured JSON logger (`mensura.core.logging.redact_text`), EvalCard outputs, and FastAPI responses redact secret token patterns (`sk-*`, `AIza*`, `ghp_*`, `hf_*`) and absolute local filesystem paths (`/home/*`, `/Users/*`, `/working_dir/*`), verified by unit and API integration tests.
- **FastAPI Sandboxing (`src/mensura/api/service.py`):**
  - Zero arbitrary server-side filesystem reads/writes (datasets imported strictly via JSON payloads or built-in synthetic sample).
  - Hard upload payload cap (`MAX_UPLOAD_BYTES = 5 MiB`, returning HTTP 413 on violation) and record count cap (`MAX_RECORDS = 10,000`).
  - Verified by `tests/integration/test_m7_api_dashboard.py`.
