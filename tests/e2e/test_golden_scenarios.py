"""Comprehensive Golden End-to-End Scenarios (G2), Auth/RBAC/Sandbox Security (G3), Durable Persistence, API & CLI tests."""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from fastapi.testclient import TestClient

from mensura.agents import (
    AgentStep,
    AgentTrajectory,
    EnvironmentVersion,
    ToolCallRecord,
    compare_agent_runs,
    run_sandboxed_agent_fixture,
    summarize_agent_runs,
)
from mensura.annotation import AnnotationTask, AnnotationWorkspace
from mensura.api.service import create_app
from mensura.ci import (
    EXIT_FAIL_REGRESSION,
    EXIT_INCONCLUSIVE,
    EXIT_INVALID_CONFIG,
    EXIT_PASS,
    EvalCIConfig,
    evaluate_ci_gate,
)
from mensura.cli.main import cli
from mensura.core.errors import FeatureUnavailableError, MensuraError
from mensura.drift import MonitoringWindow, compute_psi, create_monitor
from mensura.efficiency import (
    PriceSheet,
    ResourceObservation,
    compute_pareto_frontier,
    summarize_efficiency,
)
from mensura.integrity import (
    audit_contamination,
    audit_split_leakage,
    build_benchmark_integrity_card,
    fingerprint_text,
)
from mensura.judges import (
    PairwiseJudgment,
    calibrate_judge_against_gold,
    compute_cohens_kappa,
    compute_krippendorff_alpha_nominal,
    estimate_position_bias,
    randomize_pairwise_assignments,
)
from mensura.multimodal import (
    Modality,
    apply_corruption_transform,
    evaluate_cross_modal_consistency,
    register_media_artifact,
    score_temporal_iou,
    score_word_error_rate,
)
from mensura.platform import (
    Actor,
    JobManager,
    JobStatus,
    MetadataStore,
    PermissionErrorMensura,
    PluginRegistry,
    Role,
    TokenAuthProvider,
    require_permission,
)
from mensura.schema import OutcomeType, ScoreRecord
from mensura.slices import analyze_slices
from mensura.traces import get_trace_tree, import_traces, search_traces, trace_to_dataset
from mensura.workbench import (
    BenchmarkRegistryEntry,
    ModelRegistryEntry,
    ResearchWorkbench,
    build_reproduction_bundle,
    verify_reproduction_bundle,
)


def _make_paired_records(
    scores: list[float], *, system_id: str, metric: str = "accuracy"
) -> list[ScoreRecord]:
    return [
        ScoreRecord(
            benchmark_id="ci_bench",
            metric_name=metric,
            system_id=system_id,
            item_id=f"item_{i:03d}",
            template_id="tpl_0",
            run_id="run_0",
            judge_id="judge_0",
            score=float(s),
            outcome_type=OutcomeType.CONTINUOUS,
            source_harness="synthetic_ci",
            metadata={
                "domain": "math" if i % 2 == 0 else "code",
                "tier": "rare" if i < 3 else "common",
            },
        )
        for i, s in enumerate(scores)
    ]


class TestPlatformFoundationAndSecurity(unittest.TestCase):
    """Platform SQLite v3 migrations, RBAC, Bearer Auth, Sandbox honesty, Jobs, Plugins."""

    def test_sqlite_migrations_reversible_and_audit(self) -> None:
        store = MetadataStore(":memory:")
        self.assertEqual(store.current_schema_version(), 3)

        store.create_workspace("Research Lab", "u_admin")
        store.record_audit_event(
            actor_id="u_admin",
            actor_role="admin",
            action="create",
            resource_type="workspace",
            resource_id="ws_1",
            status="allowed",
        )
        events = store.list_audit_events(limit=10)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["action"], "create")

        store.migrate_down(target_version=0)
        self.assertEqual(store.current_schema_version(), 0)
        store.migrate_up()
        self.assertEqual(store.current_schema_version(), 3)
        store.close()

    def test_rbac_enforcement_and_audit_denial(self) -> None:
        store = MetadataStore(":memory:")
        viewer = Actor("u_view", Role.VIEWER)
        admin = Actor("u_adm", Role.ADMIN)

        require_permission(admin, "workspace:manage", audit_store=store)
        with self.assertRaises(PermissionErrorMensura):
            require_permission(viewer, "workspace:manage", audit_store=store)

        events = store.list_audit_events()
        outcomes = {e["status"] for e in events}
        self.assertIn("allowed", outcomes)
        self.assertIn("denied", outcomes)
        store.close()

    def test_bearer_auth_matrix_and_no_header_spoofing(self) -> None:
        # 1. Production mode with NO tokens configured MUST fail closed (401)
        prod_unconfigured = TestClient(create_app(mode="production"))
        r_fail_closed = prod_unconfigured.get("/api/experiments")
        self.assertEqual(r_fail_closed.status_code, 401)

        # 2. Local dev mode MUST ignore spoofed X-Mensura-Role: owner header
        local_client = TestClient(create_app(mode="local_dev"))
        r_spoof = local_client.post(
            "/api/workspaces",
            json={"name": "Spoofed"},
            headers={"X-Mensura-Role": "owner", "X-Mensura-Actor": "attacker"},
        )
        self.assertEqual(r_spoof.status_code, 403)

        # 3. Server-validated Bearer token matrix across all roles
        auth = TokenAuthProvider(
            tokens={
                "tok-viewer": Actor("u_viewer", Role.VIEWER),
                "tok-annotator": Actor("u_ann", Role.ANNOTATOR),
                "tok-researcher": Actor("u_res", Role.RESEARCHER),
                "tok-admin": Actor("u_adm", Role.ADMIN),
                "tok-owner": Actor("u_own", Role.OWNER),
            },
            mode="production",
        )
        client = TestClient(create_app(auth_provider=auth))

        # Missing / invalid token -> 401
        self.assertEqual(client.get("/api/experiments").status_code, 401)
        self.assertEqual(
            client.get(
                "/api/experiments", headers={"Authorization": "Bearer wrong-token"}
            ).status_code,
            401,
        )

        # Viewer: read allowed (200), write forbidden (403)
        h_view = {"Authorization": "Bearer tok-viewer"}
        self.assertEqual(client.get("/api/experiments", headers=h_view).status_code, 200)
        self.assertEqual(client.post("/api/datasets/sample", headers=h_view).status_code, 403)

        # Annotator: project/plugins read ok, dataset write forbidden (403), workspace manage forbidden (403)
        h_ann = {"Authorization": "Bearer tok-annotator"}
        self.assertEqual(client.get("/api/plugins", headers=h_ann).status_code, 200)
        self.assertEqual(client.post("/api/datasets/sample", headers=h_ann).status_code, 403)

        # Researcher: dataset write ok (200), workspace manage & audit forbidden (403)
        h_res = {"Authorization": "Bearer tok-researcher"}
        ds_id = client.post("/api/datasets/sample", headers=h_res).json()["dataset_id"]
        self.assertEqual(
            client.post("/api/workspaces", json={"name": "No"}, headers=h_res).status_code, 403
        )
        self.assertEqual(client.get("/api/audit", headers=h_res).status_code, 403)
        self.assertEqual(client.delete(f"/api/datasets/{ds_id}", headers=h_res).status_code, 403)

        # Admin: workspace manage, audit read, and dataset delete allowed (200)
        h_adm = {"Authorization": "Bearer tok-admin"}
        self.assertEqual(
            client.post("/api/workspaces", json={"name": "Admin Lab"}, headers=h_adm).status_code,
            200,
        )
        self.assertEqual(client.get("/api/audit", headers=h_adm).status_code, 200)
        self.assertEqual(client.delete(f"/api/datasets/{ds_id}", headers=h_adm).status_code, 200)

        # Owner: wildcard allowed
        h_own = {"Authorization": "Bearer tok-owner"}
        self.assertEqual(
            client.post("/api/workspaces", json={"name": "Owner Lab"}, headers=h_own).status_code,
            200,
        )

    def test_agenteval_sandbox_denies_untrusted_and_enforces_timeout(self) -> None:
        with self.assertRaises(FeatureUnavailableError):
            run_sandboxed_agent_fixture("print('hi')", allow_untrusted_code=True)

        ok_res = run_sandboxed_agent_fixture("print('trusted_ok')", timeout_seconds=2.0)
        self.assertEqual(ok_res["returncode"], 0)
        self.assertFalse(ok_res["timed_out"])
        self.assertFalse(ok_res["safe_for_untrusted_code"])
        self.assertEqual(ok_res["isolation_level"], "trusted_fixture_rlimit_subprocess")

        timeout_res = run_sandboxed_agent_fixture(
            "import time; time.sleep(5)", timeout_seconds=0.15
        )
        self.assertTrue(timeout_res["timed_out"])
        self.assertEqual(timeout_res["returncode"], -1)

    def test_job_manager_idempotency_and_failure(self) -> None:
        jm = JobManager()
        j1 = jm.submit("reml_fit", lambda: {"ok": True}, idempotency_key="key-123")
        j2 = jm.submit("reml_fit", lambda: {"ok": False}, idempotency_key="key-123")
        self.assertEqual(j1.job_id, j2.job_id)
        self.assertEqual(jm.get(j1.job_id).status, JobStatus.SUCCEEDED)
        self.assertEqual(jm.get(j1.job_id).result, {"ok": True})

        j3 = jm.submit(
            "failing_task", lambda: (_ for _ in ()).throw(RuntimeError("boom")), max_retries=1
        )
        self.assertEqual(jm.get(j3.job_id).status, JobStatus.FAILED)

    def test_plugin_registry(self) -> None:
        reg = PluginRegistry()
        reg.register("scorer", "exact_match", lambda a, b: float(a == b), version="1.0.0")
        desc = reg.get("scorer", "exact_match")
        self.assertEqual(desc.version, "1.0.0")
        self.assertEqual(desc.handler("x", "x"), 1.0)


class TestGoldenScenariosG2(unittest.TestCase):
    """All 9 Golden End-to-End Scenarios from Section G2."""

    def test_g2_1_trace_intelligence_to_score_records(self) -> None:
        raw_spans = [
            {
                "trace_id": "tr_100",
                "span_id": "sp_root",
                "name": "agent_orchestrator",
                "operation": "invoke_agent",
                "start_time_ms": 0.0,
                "end_time_ms": 500.0,
                "model": "gpt-eval",
                "input_tokens": 200,
                "output_tokens": 80,
                "cost_usd": 0.004,
                "input_payload": "api_key=sk-secret-12345678901234567890",
            },
            {
                "trace_id": "tr_100",
                "span_id": "sp_tool",
                "parent_span_id": "sp_root",
                "name": "calculator",
                "operation": "execute_tool",
                "tool_name": "calc",
                "start_time_ms": 50.0,
                "end_time_ms": 300.0,
                "status": "error",
                "error_class": "TimeoutError",
            },
        ]
        spans = import_traces(raw_spans, payload_policy="redacted")
        self.assertEqual(len(spans), 2)
        self.assertNotIn("sk-secret-12345678901234567890", spans[0].input_payload or "")

        found = search_traces(spans, tool_name="calc")
        self.assertEqual(len(found["traces"]), 1)

        tree = get_trace_tree(spans, "tr_100")
        self.assertTrue(tree.is_valid_tree)
        self.assertEqual(tree.span_count, 2)
        self.assertEqual(len(tree.error_waterfall), 1)
        self.assertEqual(tree.total_input_tokens, 200)

        records = trace_to_dataset(
            spans,
            benchmark_id="prod_traces",
            metric_name="span_ok",
            scorer_fn=lambda s: 1.0 if s.status == "ok" else 0.0,
            outcome_type=OutcomeType.BINARY,
        )
        self.assertEqual(len(records), 2)
        self.assertIn("trace:tr_100:span:", records[0].source_record_id or "")

    def test_g2_2_driftwatch_monitoring_and_gates(self) -> None:
        rng = np.random.default_rng(7)
        base_scores = tuple(float(x) for x in rng.normal(0.82, 0.04, size=40))
        shifted_scores = tuple(float(x) for x in rng.normal(0.65, 0.05, size=40))

        base = MonitoringWindow("w0", "2026-11-01", "2026-11-07", "v1", "b1", "acc", base_scores)
        curr = MonitoringWindow("w1", "2026-11-08", "2026-11-14", "v1", "b1", "acc", shifted_scores)
        incompat = MonitoringWindow(
            "w2", "2026-11-15", "2026-11-21", "v1", "b2", "acc", shifted_scores
        )
        small = MonitoringWindow("w3", "2026-11-22", "2026-11-28", "v1", "b1", "acc", (0.5, 0.6))

        mon = create_monitor("mon_prod", base, min_samples=20)
        mon.ingest_window(curr)
        mon.ingest_window(incompat)
        mon.ingest_window(small)

        res1 = mon.run_drift_checks()
        by_id = {c["window_id"]: c for c in res1["checks"]}
        self.assertEqual(by_id["w1"]["status"], "checked")
        self.assertIn("degradation", {a["classification"] for a in res1["alerts"]})
        self.assertEqual(by_id["w2"]["status"], "incompatible_version")
        self.assertEqual(by_id["w3"]["status"], "low_power")

        alert_id = res1["alerts"][0]["alert_id"]
        n_alerts_before = len(res1["alerts"])
        res2 = mon.run_drift_checks()
        self.assertEqual(len(res2["alerts"]), n_alerts_before)

        acked = mon.ack_alert(alert_id, note="Investigating prompt rollout")
        self.assertTrue(acked.acknowledged)

    def test_g2_3_evalci_regression_gate_exit_codes(self) -> None:
        base_vals = [0.80 + (i % 5) * 0.01 for i in range(25)]
        pass_vals = [v + 0.01 for v in base_vals]
        reg_vals = [v - 0.20 for v in base_vals]

        base = _make_paired_records(base_vals, system_id="base")
        cand_pass = _make_paired_records(pass_vals, system_id="cand_ok")
        cand_reg = _make_paired_records(reg_vals, system_id="cand_bad")

        cfg = EvalCIConfig(
            primary_metric="accuracy", non_inferiority_margin=0.05, min_paired_items=15
        )
        with tempfile.TemporaryDirectory() as tmp:
            r_pass = evaluate_ci_gate(base, cand_pass, cfg, output_dir=tmp)
            self.assertEqual(r_pass.exit_code, EXIT_PASS)
            self.assertTrue((Path(tmp) / "evalci_gate.json").exists())
            self.assertTrue((Path(tmp) / "pr_comment.md").exists())

        self.assertEqual(evaluate_ci_gate(base, cand_reg, cfg).exit_code, EXIT_FAIL_REGRESSION)
        self.assertEqual(
            evaluate_ci_gate(base[:5], cand_pass[:5], cfg).exit_code, EXIT_INCONCLUSIVE
        )
        self.assertEqual(
            evaluate_ci_gate(
                base,
                cand_pass,
                EvalCIConfig(primary_metric="accuracy", non_inferiority_margin=-0.1),
            ).exit_code,
            EXIT_INVALID_CONFIG,
        )

    def test_g2_4_judgelab_reliability_bias_and_calibration(self) -> None:
        assigns = randomize_pairwise_assignments(
            [f"q{i}" for i in range(20)], "sys_a", "sys_b", seed=9
        )
        self.assertEqual(len(assigns), 20)
        self.assertGreater(compute_cohens_kappa([1, 1, 0, 0, 1, 0], [1, 1, 0, 1, 1, 0]), 0.5)
        self.assertGreater(
            compute_krippendorff_alpha_nominal([[1, 0, 1, 0], [1, 0, 1, 0], [None, 0, 1, None]]),
            0.9,
        )

        judgments = [
            PairwiseJudgment(
                f"q{i}",
                "j1",
                "A",
                "B",
                presented_first="A" if i % 2 == 0 else "B",
                winner="A" if i % 2 == 0 else "B",
                rubric_version="r1",
                randomization_seed=1,
            )
            for i in range(16)
        ]
        pb = estimate_position_bias(judgments)
        self.assertAlmostEqual(pb["position_1_win_rate"], 1.0)
        self.assertLess(pb["p_value_two_sided"], 0.01)

        probs = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9] * 4
        gold = [0, 0, 0, 0, 1, 1, 1, 1] * 4
        cal = calibrate_judge_against_gold(probs, gold, train_fraction=0.5, seed=11)
        self.assertEqual(cal["n_train"], 16)
        self.assertIn("held_out_calibrated_ece", cal)

    def test_g2_5_benchmarkguard_integrity_and_zero_raw_text(self) -> None:
        items = {
            "q1": "What is the capital of France?",
            "q2": "what is the capital of france",
            "q3": "Explain how quicksort partitions an array in Python.",
            "q4": "Explain how quicksort partitions an array in Java.",
        }
        leak = audit_split_leakage({"t1": items["q1"]}, {"e1": items["q2"], "e2": items["q3"]})
        self.assertGreaterEqual(leak["n_exact_leaks"], 1)

        known_hash = fingerprint_text(items["q1"])
        contam = audit_contamination(items, known_corpus_hashes={known_hash})
        self.assertGreaterEqual(len(contam["direct_evidence_items"]), 1)

        card = build_benchmark_integrity_card(
            benchmark_id="b5_demo",
            version="1.0",
            license_id="Apache-2.0",
            items=items,
            known_corpus_hashes={known_hash},
        )
        self.assertFalse(card.contains_raw_item_text)
        self.assertNotIn("capital of France", json.dumps(card.to_dict()))

    def test_g2_6_humanreview_blind_adjudication_and_export(self) -> None:
        ws = AnnotationWorkspace("p1", "b_human", "helpfulness", "rubric_v1")
        ws.add_tasks(
            [
                AnnotationTask(
                    "t1",
                    "item_1",
                    "sys_secret",
                    "Prompt 1",
                    "Output 1",
                    "rubric_v1",
                    gold_label=1.0,
                ),
                AnnotationTask("t2", "item_2", "sys_secret", "Prompt 2", "Output 2", "rubric_v1"),
            ]
        )
        assigns = ws.create_balanced_assignments(
            ["alice@lab.org", "bob@lab.org"], overlap_per_task=2, seed=5
        )
        self.assertEqual(len(assigns), 4)

        blind = ws.get_blind_task_view(assigns[0].assignment_id, assigns[0].annotator_id)
        self.assertNotIn("system_id", blind)
        self.assertNotIn("gold_label", blind)

        t1_assigns = [a for a in assigns if a.task_id == "t1"]
        r1 = ws.submit_response(
            t1_assigns[0].assignment_id, t1_assigns[0].annotator_id, score=0.9, rationale="Clear"
        )
        r1_dup = ws.submit_response(
            t1_assigns[0].assignment_id, t1_assigns[0].annotator_id, score=0.1, rationale="Ignored"
        )
        self.assertEqual(r1.score, r1_dup.score)
        ws.submit_response(
            t1_assigns[1].assignment_id, t1_assigns[1].annotator_id, score=0.2, rationale="Weak"
        )

        self.assertEqual(ws.disagreement_queue(tol=0.5), ["t1"])
        ws.adjudicate("t1", "reviewer_lead", final_score=0.75, reason_code="rubric_clarified")
        exported = ws.export_pseudonymous_score_records()
        self.assertGreaterEqual(len(exported), 1)
        for rec in exported:
            self.assertNotIn("alice@lab.org", rec.judge_id)

    def test_g2_7_agenteval_and_multimodal(self) -> None:
        env_v1 = EnvironmentVersion("code_env", "1.0", seed=1)
        env_v2 = EnvironmentVersion("code_env", "2.0", seed=1)
        traj_fail = AgentTrajectory(
            run_id="r1",
            agent_id="agent_a",
            task_id="task_1",
            environment=env_v1,
            steps=(
                AgentStep(
                    0,
                    "tool_call",
                    ToolCallRecord("search", False, False, expected_tool="grep"),
                    tokens=100,
                    cost_usd=0.01,
                    latency_ms=120.0,
                ),
            ),
            task_completed=False,
            timed_out=True,
        )
        summary = summarize_agent_runs([traj_fail])
        self.assertEqual(summary["success_rate"], 0.0)
        self.assertIsNone(summary["cost_per_successful_task_usd"])
        self.assertTrue(summary["zero_success_censored"])

        traj_b = AgentTrajectory("r2", "agent_b", "task_1", env_v2, (), task_completed=True)
        self.assertFalse(compare_agent_runs([traj_fail], [traj_b])["paired_comparison_valid"])

        art = register_media_artifact(
            modality=Modality.IMAGE, mime_type="image/png", raw_bytes=b"\x89PNG\r\n\x1a\n1234"
        )
        corrupted, _ = apply_corruption_transform(
            art,
            raw_bytes=b"\x89PNG\r\n\x1a\n1234",
            transform_name="byte_mask",
            parameters={"mask_fraction": 0.25},
        )
        self.assertEqual(corrupted.lineage.parent_artifact_id, art.artifact_id)
        self.assertAlmostEqual(
            score_word_error_rate("the quick brown fox", "the quick red fox"), 0.25
        )
        self.assertAlmostEqual(score_temporal_iou((1.0, 5.0), (3.0, 7.0)), 2.0 / 6.0)
        with self.assertRaises(FeatureUnavailableError):
            evaluate_cross_modal_consistency(
                available_modalities={Modality.IMAGE},
                required_modalities={Modality.IMAGE, Modality.AUDIO},
                text_a="a",
                text_b="b",
            )

    def test_g2_8_efficiency_pareto_and_slices(self) -> None:
        sheet = PriceSheet("acme", "m1", "2026-12-01", "USD", 0.002, 0.006, "public_pricing")
        obs = [
            ResourceObservation("sys_a", 120.0, 500, 100, True, 0.85),
            ResourceObservation("sys_a", 180.0, 600, 120, True, 0.88),
            ResourceObservation("sys_a", 250.0, 700, 150, False, 0.40),
        ]
        eff = summarize_efficiency(obs, price_sheet=sheet)
        self.assertEqual(eff["cost_basis"], "estimated")
        self.assertEqual(eff["energy_status"], "UNAVAILABLE")

        pareto = compute_pareto_frontier(
            [
                {
                    "id": "A",
                    "mean_quality_score": 0.90,
                    "cost_per_request_usd": 0.02,
                    "latency_ms_p95": 200,
                },
                {
                    "id": "B",
                    "mean_quality_score": 0.85,
                    "cost_per_request_usd": 0.03,
                    "latency_ms_p95": 250,
                },
                {
                    "id": "C",
                    "mean_quality_score": 0.82,
                    "cost_per_request_usd": 0.005,
                    "latency_ms_p95": 90,
                },
            ]
        )
        self.assertEqual({p["id"] for p in pareto}, {"A", "C"})

        recs = _make_paired_records([0.8 + 0.01 * (i % 4) for i in range(30)], system_id="sys_a")
        sl = analyze_slices(
            recs, slice_columns=["domain", "tier"], min_cell_count=10, multiplicity="bh"
        )
        self.assertIn("descriptive subgroup", sl["disclaimer"].lower())
        self.assertGreaterEqual(len([s for s in sl["slices"] if s["suppressed"]]), 1)

    def test_g2_9_workbench_immutability_and_reproduction_bundle(self) -> None:
        wb = ResearchWorkbench()
        wb.register_model(ModelRegistryEntry("m1", "openai", "v1", "rev123", "proprietary"))
        wb.register_benchmark(BenchmarkRegistryEntry("b1", "1.0", "Apache-2.0", "hash123", 100))
        exp = wb.create_experiment(
            name="Baseline",
            model_id="m1",
            benchmark_id="b1",
            config={"lr": 0.0},
            preregistered_primary_metric="accuracy",
            seed=42,
            data_hash="dh1",
            code_commit="abc123",
        )
        wb.complete_experiment(exp.run_id, {"accuracy": 0.84})
        with self.assertRaises(MensuraError):
            wb.complete_experiment(exp.run_id, {"accuracy": 0.99})

        exp.record_amendment("notes", "Added footnote")
        self.assertEqual(len(exp.amendments), 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_file = root / "scores.jsonl"
            data_file.write_text('{"score": 0.84}\n', encoding="utf-8")
            bundle_dir = root / "bundle"
            build_reproduction_bundle(
                bundle_dir=bundle_dir,
                experiment=exp,
                input_files=[data_file],
                commands=["mensura status"],
            )
            self.assertTrue((bundle_dir / "report.html").exists())
            self.assertEqual(
                verify_reproduction_bundle(bundle_dir / "reproduction_bundle.json", root), []
            )

            data_file.write_text('{"score": 0.99}\n', encoding="utf-8")
            self.assertGreaterEqual(
                len(verify_reproduction_bundle(bundle_dir / "reproduction_bundle.json", root)), 1
            )


class TestExpandedAPIAndCLI(unittest.TestCase):
    """Integration tests for full B1-B12 API routes, durable SQLite restarts, and CLI."""

    def test_durable_persistence_across_restarts_and_full_b1_b12_api(self) -> None:
        auth = TokenAuthProvider(
            tokens={"tok-admin": Actor("admin_1", Role.ADMIN)},
            mode="production",
        )
        headers = {"Authorization": "Bearer tok-admin"}

        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "mensura_durable.sqlite3"
            app1 = create_app(db_path=db_file, auth_provider=auth)
            c1 = TestClient(app1)

            # 1. Dataset + Export
            ds_id = c1.post("/api/datasets/sample", headers=headers).json()["dataset_id"]
            self.assertEqual(
                c1.get(f"/api/datasets/{ds_id}/export", headers=headers).status_code, 200
            )

            # 2. Trace
            c1.post(
                "/api/traces/import",
                json={
                    "spans": [
                        {
                            "trace_id": "t_pers",
                            "span_id": "s1",
                            "name": "root",
                            "operation": "chat",
                            "start_time_ms": 0,
                            "end_time_ms": 50,
                        }
                    ]
                },
                headers=headers,
            )

            # 3. HumanReview annotation workspace
            ws_id = c1.post(
                "/api/annotations/workspaces",
                json={
                    "benchmark_id": "b_hr",
                    "tasks": [
                        {
                            "task_id": "t1",
                            "item_id": "i1",
                            "system_id": "s_hidden",
                            "prompt_preview": "P",
                            "output_preview": "O",
                            "rubric_version": "v1",
                        }
                    ],
                },
                headers=headers,
            ).json()["workspace_id"]
            assigns = c1.post(
                f"/api/annotations/workspaces/{ws_id}/assign",
                json={"annotators": ["a1", "a2"], "overlap_per_task": 2},
                headers=headers,
            ).json()["assignments"]
            a0 = assigns[0]
            blind = c1.get(
                f"/api/annotations/workspaces/{ws_id}/tasks/{a0['assignment_id']}?annotator_id={a0['annotator_id']}",
                headers=headers,
            ).json()
            self.assertNotIn("system_id", blind)
            self.assertEqual(
                c1.post(
                    f"/api/annotations/workspaces/{ws_id}/submit",
                    json={
                        "assignment_id": a0["assignment_id"],
                        "annotator_id": a0["annotator_id"],
                        "score": 0.9,
                    },
                    headers=headers,
                ).status_code,
                200,
            )

            # 4. Multimodal artifact & metrics
            b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\n1234").decode("ascii")
            self.assertEqual(
                c1.post(
                    "/api/multimodal/artifacts",
                    json={"modality": "image", "mime_type": "image/png", "content_base64": b64_png},
                    headers=headers,
                ).status_code,
                200,
            )
            self.assertEqual(
                c1.post(
                    "/api/multimodal/metrics",
                    json={
                        "reference": "a b c",
                        "hypothesis": "a b d",
                        "pred_interval": [0, 2],
                        "true_interval": [1, 3],
                    },
                    headers=headers,
                ).status_code,
                200,
            )

            # 5. Workbench run (immutable once completed) + Report bundle
            run_id = c1.post(
                "/api/workbench/runs",
                json={"name": "Durable Run", "model_id": "m1", "benchmark_id": "b1"},
                headers=headers,
            ).json()["run_id"]
            self.assertEqual(
                c1.post(
                    f"/api/workbench/runs/{run_id}/complete",
                    json={"metrics": {"acc": 0.88}},
                    headers=headers,
                ).status_code,
                200,
            )
            self.assertEqual(
                c1.post(
                    f"/api/workbench/runs/{run_id}/complete",
                    json={"metrics": {"acc": 0.99}},
                    headers=headers,
                ).status_code,
                409,
            )
            self.assertEqual(
                c1.post(
                    "/api/reports/bundle",
                    json={"run_id": run_id, "name": "Durable Run"},
                    headers=headers,
                ).status_code,
                200,
            )

            c1.close()
            app1.state.store.close()

            # --- RESTART APP #2 AGAINST SAME SQLITE FILE ---
            app2 = create_app(db_path=db_file, auth_provider=auth)
            c2 = TestClient(app2)
            self.assertEqual(
                c2.get(f"/api/datasets/{ds_id}/diagnose", headers=headers).status_code, 200
            )
            self.assertEqual(
                c2.get("/api/traces/t_pers/tree", headers=headers).json()["span_count"], 1
            )
            self.assertEqual(
                len(
                    c2.get(f"/api/annotations/workspaces/{ws_id}/export", headers=headers).json()[
                        "records"
                    ]
                ),
                1,
            )
            self.assertEqual(len(c2.get("/api/workbench/runs", headers=headers).json()["runs"]), 1)
            self.assertEqual(
                len(c2.get("/api/reports/bundles", headers=headers).json()["bundles"]), 1
            )

            # Explicit deletion persists
            self.assertEqual(c2.delete(f"/api/datasets/{ds_id}", headers=headers).status_code, 200)
            self.assertEqual(
                c2.get(f"/api/datasets/{ds_id}/diagnose", headers=headers).status_code, 404
            )
            self.assertEqual(c2.delete("/api/traces/t_pers", headers=headers).status_code, 200)
            self.assertEqual(c2.get("/api/traces/t_pers/tree", headers=headers).status_code, 404)
            c2.close()
            app2.state.store.close()

    def test_expanded_cli_commands(self) -> None:
        runner = CliRunner()
        res_status = runner.invoke(cli, ["status"])
        self.assertEqual(res_status.exit_code, 0)
        parsed = json.loads(res_status.output)
        self.assertEqual(parsed["b1_trace_intelligence_otel_mlflow"], "STABLE")
        self.assertEqual(parsed["estimator_ordinal_clmm"], "UNAVAILABLE")

        res_wer = runner.invoke(
            cli, ["multimodal", "wer", "--reference", "a b c d", "--hypothesis", "a b x d"]
        )
        self.assertEqual(res_wer.exit_code, 0)
        self.assertAlmostEqual(json.loads(res_wer.output)["wer"], 0.25)

        res_tiou = runner.invoke(
            cli, ["multimodal", "temporal-iou", "--pred", "0", "4", "--true", "2", "6"]
        )
        self.assertEqual(res_tiou.exit_code, 0)
        self.assertAlmostEqual(json.loads(res_tiou.output)["temporal_iou"], 1.0 / 3.0)

        with tempfile.TemporaryDirectory() as tmp:
            res_rep = runner.invoke(
                cli,
                [
                    "report",
                    "bundle",
                    "--run-id",
                    "r1",
                    "--name",
                    "Demo",
                    "--model-id",
                    "m1",
                    "--benchmark-id",
                    "b1",
                    "--output-dir",
                    tmp,
                ],
            )
            self.assertEqual(res_rep.exit_code, 0)
            self.assertTrue((Path(tmp) / "report.html").exists())

    def test_compute_psi_rejects_empty_arrays_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            compute_psi(np.array([]), np.array([]))

    def test_api_invalid_payloads_never_return_500(self) -> None:
        client = TestClient(create_app(), raise_server_exceptions=False)
        bad_requests = [
            client.post(
                "/api/traces/import",
                content=b"{bad-json",
                headers={"Content-Type": "application/json"},
            ),
            client.post("/api/drift/evaluate", json={}),
            client.post("/api/ci/evaluate", json={}),
            client.post("/api/judges/audit", json={"rater_a": [], "rater_b": []}),
            client.post("/api/benchmarks/audit", json={}),
            client.post("/api/efficiency/summarize", json={"observations": []}),
        ]
        for resp in bad_requests:
            self.assertIn(
                resp.status_code, (400, 422), f"Unexpected {resp.status_code}: {resp.text}"
            )


if __name__ == "__main__":
    unittest.main()
