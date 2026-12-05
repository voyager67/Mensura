# Empirical Audits Status (H-R1 & H-R2)

- **Real-Data H-R1 (Design-Repair Cost Audit):** `NOT RUN` (offline sandbox lacks gated `DOVE_Lite` credentials and outbound network access).
- **Real-Data H-R2 (Cross-Family Variance-Component Transfer Audit):** `NOT RUN` (offline sandbox lacks GPU and model-serving access for >=3 disjoint Apache-2.0 model-family pairs).
- **Reproducible Protocols & Synthetic Validation Harnesses:** Executed locally on CPU (`experiments/H-R1/run_hr1_audit.py` -> `hr1_synthetic_results.json`; `experiments/H-R2/run_hr2_audit.py` -> `hr2_synthetic_results.json`). Synthetic results are strictly labeled as synthetic stress tests and are never presented as real-world LLM measurements.
