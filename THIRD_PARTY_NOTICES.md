# Third-Party Notices & Dataset/Upstream Provenance

MENSURA code is licensed under Apache-2.0. Core runtime dependencies are open-source Python packages:

- **NumPy** (BSD-3-Clause)
- **SciPy** (BSD-3-Clause)
- **Pandas** (BSD-3-Clause)
- **PyArrow** (Apache-2.0)
- **Pydantic** (MIT)
- **Click** (BSD-3-Clause)
- **Rich** (MIT)
- **Matplotlib** (PSF-compatible)
- **jsonschema** (MIT)
- **PyYAML** (MIT)

Optional Bayesian extras (not required for CPU core):
- **JAX** (Apache-2.0)
- **NumPyro** (Apache-2.0)

## Upstream Harness References (No Copied Code)
- `EleutherAI/lm-evaluation-harness` (pinned M0 commit `d6de816`, MIT) — adapter schema compatibility only.
- `UKGovernmentBEIS/inspect_ai` (pinned M0 commit `987f9fa` / v0.3.295, MIT) — adapter schema compatibility only.
- `allenai/OLMES` (pinned M0 commit `5a51f50`, Apache-2.0) — adapter schema compatibility only.

## Excluded / Unverified Upstreams
- `adamkarvonen/SAEBench` (`2b89061`): No license file or `pyproject.toml` license field found in M0 audit; zero code copied or depended on.
- `GLIDE`: Repository/license not located in M0 search; zero code depended on.

## Dataset & Model-Output Policies
- **DOVE / DOVE_Lite**: CDLA-Permissive-2.0, gated (`bc1129e223f3f48f0e4180694cde261e02da685e`). Not required for CI; keep agreement text with any redistributed data.
- **MMLU / GSM8K / AI2 ARC**: Do not redistribute benchmark question/item text; store IDs, scores, and derived statistics only.
- **Public Generated Text**: Restrict public pilot outputs to Apache-2.0 model families (e.g., Qwen2.5-7B-Instruct, OLMo-2-1124-7B-Instruct) unless another model's license terms are separately cleared.
