# Security Policy

## Scope
MENSURA processes evaluation logs locally on CPU/GPU and generates JSON/Markdown EvalCards.

## Built-In Safeguards
- No hardcoded credentials or remote telemetry.
- Structured JSON logs and EvalCard outputs automatically redact common API key patterns (`sk-...`, `AIza...`, `ghp_...`, `hf_...`) and absolute local filesystem paths (`/home/...`, `/Users/...`, `/working_dir/...`).
- EvalCards are designed to store item IDs, scores, and aggregate statistics rather than raw private prompts or copyrighted benchmark item text.

## Reporting a Vulnerability
Please report security issues privately to the maintainers rather than opening a public issue.
