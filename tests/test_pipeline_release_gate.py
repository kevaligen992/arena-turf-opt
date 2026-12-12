"""End-to-end release-gating tests: pending review, supplementary re-measurement,
concurrent leaderboard publishing, five-state equivalence, and performance budgets."""

from __future__ import annotations

import concurrent.futures
import unittest

from arena_turf_opt.footing_probe import FootingProbeService
from arena_turf_opt.hoof_arbiter import ArenaSafetyBounds
from arena_turf_opt.paddock_feed import PaddockObservation, build_sample_paddock_records
from arena_turf_opt.pipeline import ArenaTurfPipeline, load_default_configs
from arena_turf_opt.sand_rescale import SandRescaleService
from arena_turf_opt.bounce_ranker import RuleEpochSpec


def _valid_record(record_id: str, mix_id: str, ts: int, shard_id: str = "shard-ok") -> PaddockObservation:
    return PaddockObservation(
        record_id=record_id, arena_id="arena-ok", shard_id=shard_id, mix_id=mix_id,
        observed_at=ts, sand_mesh_mm=0.23, felt_ratio_pct=4.2, moisture_pct=13.4,
        rebound_kn=72.0, shear_mpa=0.44, drain_mmh=52.0, target_elasticity=0.8,
    )


class TestReleaseGating(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = ArenaTurfPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipe.close()

    def test_fault_probe_values_never_reach_leaderboard(self) -> None:
        records = [
            PaddockObservation(
                record_id="fault-moisture", arena_id="arena-x", shard_id="shard-x",
                mix_id="mix-solo-fault", observed_at=1_700_000_100, sand_mesh_mm=0.22,
                felt_ratio_pct=4.2, moisture_pct=None, rebound_kn=70.0, shear_mpa=0.42,
                drain_mmh=50.0, target_elasticity=0.9,
            ),
            PaddockObservation(
                record_id="fault-rebound", arena_id="arena-x", shard_id="shard-x",
                mix_id="mix-solo-fault", observed_at=1_700_000_200, sand_mesh_mm=0.22,
                felt_ratio_pct=4.2, moisture_pct=13.0, rebound_kn=99999.0, shear_mpa=0.42,
                drain_mmh=50.0, target_elasticity=0.9,
            ),
            _valid_record("ok-1", "mix-ok", 1_700_000_300),
        ]
        res = self.pipe.rank_and_commit_batch("gate-batch-1", records)
        self.assertEqual(set(res["pending_review_record_ids"]), {"fault-moisture", "fault-rebound"})
        ranked_mixes = [item["mix_id"] for item in res["ranked_mixes"]]
        self.assertNotIn("mix-solo-fault", ranked_mixes)
        self.assertIn("mix-ok", ranked_mixes)
        self.assertEqual(res["active_count"], 1)

    def test_late_supplementary_record_reflected_in_arbitration_and_leaderboard(self) -> None:
        faulty = PaddockObservation(
            record_id="probe-gap", arena_id="arena-y", shard_id="shard-y",
            mix_id="mix-baltic-fine-42", observed_at=1_700_000_100, sand_mesh_mm=0.22,
            felt_ratio_pct=4.2, moisture_pct=None, rebound_kn=70.0, shear_mpa=0.42,
            drain_mmh=50.0, target_elasticity=0.85,
        )
        res1 = self.pipe.rank_and_commit_batch(
            "supp-batch-1", [faulty, _valid_record("ok-1", "mix-ok", 1_700_000_300)]
        )
        self.assertEqual(res1["pending_review_record_ids"], ["probe-gap"])
        self.assertNotIn("mix-baltic-fine-42", [m["mix_id"] for m in res1["ranked_mixes"]])

        # Late supplementary re-measurement (补测) with a valid moisture reading.
        supplementary = PaddockObservation(
            record_id="probe-gap-resubmit", arena_id="arena-y", shard_id="shard-y",
            mix_id="mix-baltic-fine-42", observed_at=1_700_000_200, sand_mesh_mm=0.22,
            felt_ratio_pct=4.2, moisture_pct=13.6, rebound_kn=70.0, shear_mpa=0.42,
            drain_mmh=50.0, target_elasticity=0.85,
        )
        res2 = self.pipe.rank_and_commit_batch("supp-batch-2", [supplementary])
        self.assertEqual(res2["pending_review_record_ids"], [])
        ranked = {item["mix_id"]: item for item in res2["ranked_mixes"]}
        self.assertIn("mix-baltic-fine-42", ranked)
        self.assertEqual(ranked["mix-baltic-fine-42"]["support_count"], 1)
        self.assertEqual(res2["active_count"], 1)
        self.assertIn("mix-baltic-fine-42", res2["reconciliation"]["post_order"])
        self.assertEqual(res2["reconciliation"]["pre_order"], res2["reconciliation"]["post_order"])

    def test_concurrent_rank_requests_serialize_consistently(self) -> None:
        records = build_sample_paddock_records(count=48)
        n_threads = 8
        chunks = [records[i::n_threads] for i in range(n_threads)]
        batch_ids = [f"conc-batch-{i:02d}" for i in range(n_threads)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
            futures = [
                pool.submit(self.pipe.rank_and_commit_batch, bid, chunk)
                for bid, chunk in zip(batch_ids, chunks)
            ]
            responses = [f.result(timeout=30) for f in futures]

        versions = sorted(res["checkpoint_version"] for res in responses)
        base_version = min(versions)
        self.assertEqual(versions, list(range(base_version, base_version + n_threads)))
        self.assertEqual(len(set(versions)), n_threads)

        # Serially replay the batches in committed checkpoint order on a fresh
        # pipeline; final weights must match the concurrent run exactly.
        ordered = sorted(zip((res["checkpoint_version"] for res in responses), batch_ids, chunks))
        serial = ArenaTurfPipeline(":memory:")
        try:
            for _, bid, chunk in ordered:
                serial.rank_and_commit_batch(bid, chunk)
            concurrent_weights = self.pipe.vault.get_latest_checkpoint().weights
            serial_weights = serial.vault.get_latest_checkpoint().weights
            self.assertIsNotNone(concurrent_weights)
            for fname in serial_weights:
                self.assertAlmostEqual(
                    concurrent_weights[fname], serial_weights[fname], places=12
                )
        finally:
            serial.close()


class TestEquivalenceAndBudgetsWithFaults(unittest.TestCase):
    def test_five_state_equivalence_holds_with_faulty_and_pending_records(self) -> None:
        mixes_cfg, bounds_cfg = load_default_configs()
        scaler_spec = SandRescaleService.spec_from_config(mixes_cfg)
        ranker_spec = RuleEpochSpec(
            epoch_id=scaler_spec.rule_epoch,
            initial_weights=mixes_cfg["initial_weights"],
            l2_lambda=float(mixes_cfg["l2_lambda"]),
            learning_rate=float(mixes_cfg["learning_rate"]),
            clip_norm=float(mixes_cfg["clip_norm"]),
        )
        records = build_sample_paddock_records(count=18, include_csi5=True)
        records.extend(
            [
                PaddockObservation(
                    record_id="miss-moi-99", arena_id="arena-north-01", shard_id="shard-north",
                    mix_id="mix-baltic-fine-42", observed_at=1_700_000_999,
                    sand_mesh_mm=0.22, felt_ratio_pct=4.2, moisture_pct=None,
                    rebound_kn=70.0, shear_mpa=0.42, drain_mmh=50.0,
                ),
                PaddockObservation(
                    record_id="miss-reb-98", arena_id="arena-east-02", shard_id="shard-east",
                    mix_id="mix-coastal-balanced-38", observed_at=1_700_000_998,
                    sand_mesh_mm=0.25, felt_ratio_pct=3.8, moisture_pct=13.0,
                    rebound_kn=99999.0, shear_mpa=0.42, drain_mmh=50.0,
                ),
            ]
        )
        report = FootingProbeService().verify_five_state_equivalence(
            observations=records,
            scaler_spec=scaler_spec,
            ranker_spec=ranker_spec,
            safety_bounds=ArenaSafetyBounds.from_config(bounds_cfg),
            micro_batch_size=5,
            tolerance=1e-12,
        )
        self.assertTrue(report.passed)
        self.assertEqual(set(report.state_orders.values()), {report.reference_order})

    def test_benchmark_meets_one_second_and_eight_mb_budgets(self) -> None:
        mixes_cfg, bounds_cfg = load_default_configs()
        scaler_spec = SandRescaleService.spec_from_config(mixes_cfg)
        ranker_spec = RuleEpochSpec(
            epoch_id=scaler_spec.rule_epoch,
            initial_weights=mixes_cfg["initial_weights"],
            l2_lambda=float(mixes_cfg["l2_lambda"]),
            learning_rate=float(mixes_cfg["learning_rate"]),
            clip_norm=float(mixes_cfg["clip_norm"]),
        )
        bench = FootingProbeService().run_throughput_benchmark(
            paddocks=600, batch_size=16, scaler_spec=scaler_spec,
            ranker_spec=ranker_spec,
            safety_bounds=ArenaSafetyBounds.from_config(bounds_cfg),
        )
        self.assertLess(bench.elapsed_ms, 1000.0)
        self.assertLess(bench.peak_kb, 8192.0)


if __name__ == "__main__":
    unittest.main()
