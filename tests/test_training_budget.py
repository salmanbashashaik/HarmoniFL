"""Hospital training decisions with a real RDP accountant and a deterministic step counter."""
from concurrent.futures import ThreadPoolExecutor
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from opacus.accountants import RDPAccountant

from harmonifl import dp, fl
from harmonifl.ledger import Ledger
from harmonifl.node_service import HospitalNode
from harmonifl.policy import Policy, PolicyRefusal


class TrainingBudgetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "hospital.jsonl"
        self.restart()

        def train(node, weights, cfg, round_seed):
            node.steps += cfg.local_epochs * dp.steps_per_epoch(node.n(), cfg.batch_size)
            return weights

        self.trainer = self.enterContext(patch.object(fl, "local_train", side_effect=train))

    def restart(self):
        h = self.h = HospitalNode.__new__(HospitalNode)
        h.id = "h001"
        h.policy = Policy(hospital_id="1", max_training_epsilon=3.0)
        h.node = SimpleNamespace(n=lambda: 32, steps=0)
        h.ledger = Ledger(self.path)
        h._training_lock = threading.RLock()
        h.cfg = None

    def setup_run(self, epsilon=1.0, **kw):
        self.h.setup_training(dict(rounds=1, batch_size=32, dp=dict(epsilon=epsilon, **kw)))

    def update(self):
        self.h._vector("train", {"weights": [0.0], "round": 0, "tau": 0}, 3)

    def test_override_cannot_disable_noise(self):
        self.setup_run(noise_multiplier=0.0)
        self.assertGreater(self.h.node.sigma, 0)
        self.assertEqual(self.h.node.sigma, dp.noise_for_target(dp.DPConfig(epsilon=1), 1, 1))

    def test_delta_is_local(self):
        self.setup_run(delta=0.5)
        self.assertEqual(self.h.cfg.dp.delta, 1e-5)
        self.assertLessEqual(dp.epsilon_spent(self.h.node.sigma, 1, 1, 1e-5), 1)

    def test_extra_rounds_stop_before_overspend(self):
        self.setup_run()
        sigma = self.h.node.sigma
        for step in range(1, 21):
            if dp.epsilon_spent(sigma, 1, step, 1e-5) > 3:
                with self.assertRaises(PolicyRefusal):
                    self.update()
                self.assertEqual(self.trainer.call_count, step - 1)
                return
            self.update()
        self.fail("Expected to cross the cap")

    def test_second_setup_cannot_reset_budget(self):
        self.setup_run(3)
        self.update()
        self.setup_run(3)
        with self.assertRaises(PolicyRefusal):
            self.update()
        self.assertEqual(self.trainer.call_count, 1)

    def test_restart_cannot_reset_budget(self):
        self.setup_run(3)
        self.update()
        self.restart()
        self.setup_run(3)
        with self.assertRaises(PolicyRefusal):
            self.update()

    def test_recorded_before_epsilon_endpoint(self):
        self.setup_run()
        self.update()
        self.update()
        entries = [e for e in self.h.ledger.entries() if e["kind"] == "dp_training"]
        self.assertEqual(len(entries), 2)
        for i, e in enumerate(entries, 1):
            self.assertEqual(e["sigma"], self.h.node.sigma)
            self.assertAlmostEqual(e["epsilon"], dp.epsilon_spent(e["sigma"], 1, i, 1e-5))
        self.assertTrue(self.h.ledger.verify())

    def test_statement_reports_latest_bound_without_double_counting(self):
        self.setup_run()
        self.update()
        self.update()
        statement = self.h.ledger.privacy_statement(shareable=True)
        self.assertIn(f"epsilon per hospital: {self.h.epsilon():.4g} at delta 1e-05", statement)
        self.assertNotIn(self.h.id, statement)

    def test_changed_sampling_and_noise_compose_at_one_delta(self):
        self.setup_run()
        first = self.h.node.sigma
        self.update()
        self.h.setup_training(dict(rounds=1, batch_size=16, local_epochs=2, dp=dict(epsilon=1.5)))
        self.update()
        reference = RDPAccountant()
        reference.step(noise_multiplier=first, sample_rate=1.0)
        for _ in range(4):
            reference.step(noise_multiplier=self.h.node.sigma, sample_rate=0.5)
        self.assertAlmostEqual(self.h.epsilon(), reference.get_epsilon(1e-5))

    def test_no_dp_cannot_bypass_cap(self):
        with self.assertRaisesRegex(PolicyRefusal, "require_dp_training"):
            self.h.setup_training({})
        self.assertIsNone(self.h.cfg)
        self.trainer.assert_not_called()

    def test_history_visible_before_setup_and_after_refusal(self):
        self.setup_run()
        self.update()
        spent = self.h.epsilon()
        self.restart()
        self.assertEqual(self.h.epsilon(), spent)
        self.setup_run()
        previous = self.h.cfg
        with self.assertRaisesRegex(PolicyRefusal, "require_dp_training"):
            self.h.setup_training({"dp": None})
        self.assertIs(self.h.cfg, previous)
        self.assertEqual(self.h.epsilon(), spent)

    def test_uncapped_switch_preserves_private_history(self):
        self.h.policy = Policy(hospital_id="1")
        self.setup_run()
        self.update()
        spent = self.h.epsilon()
        self.h.setup_training({})
        self.assertEqual(self.h.epsilon(), spent)

    def test_dp_required_without_cap_rejects_empty_setup(self):
        self.h.policy = Policy(hospital_id="1", require_dp_training=True)
        with self.assertRaisesRegex(PolicyRefusal, "require_dp_training"):
            self.h.setup_training({})

    def test_charge_flushed_before_sync_and_return(self):
        self.setup_run()
        observed = []
        with patch("os.fsync", side_effect=lambda fd: observed.append(self.h.ledger.entries())):
            self.update()
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][-1]["kind"], "dp_training")

    def test_failed_sync_withholds_update_and_keeps_charge(self):
        self.setup_run(3)
        with patch("os.fsync", side_effect=OSError("sync failed")):
            with self.assertRaises(OSError):
                self.update()
        self.restart()
        self.setup_run(3)
        with self.assertRaises(PolicyRefusal):
            self.update()
        self.trainer.assert_called_once()

    def test_oversized_inputs_are_controlled_refusals(self):
        huge = 10 ** 400
        with self.assertRaises(PolicyRefusal):
            self.h.policy.check_training_budget(huge)
        for cfg in ({"dp": {"epsilon": huge}}, {"dp": {"max_grad_norm": huge}},
                    {"dp": {"epsilon": 1}, "batch_size": huge}):
            with self.subTest(cfg=cfg), self.assertRaises(PolicyRefusal):
                self.h.setup_training(cfg)
        self.trainer.assert_not_called()

    def test_uncapped_non_private_training_still_works(self):
        self.h.policy = Policy(hospital_id="1")
        self.h.setup_training({})
        self.update()
        self.trainer.assert_called_once()
        self.assertIsNone(self.h.epsilon())

    def test_invalid_target_is_refused(self):
        for value in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(PolicyRefusal):
                self.setup_run(value)

    def test_rejected_setup_keeps_last_valid_plan(self):
        self.setup_run()
        previous = self.h.cfg
        for cfg in ({"dp": {"epsilon": 4}}, {"dp": {"epsilon": 1}, "batch_size": 0},
                    {"dp": "invalid"}, {"unknown": True}):
            with self.subTest(cfg=cfg), self.assertRaises(PolicyRefusal):
                self.h.setup_training(cfg)
            self.assertIs(self.h.cfg, previous)

    def test_underflowing_noise_is_refused(self):
        self.setup_run(max_grad_norm=1e-100)
        with self.assertRaises(PolicyRefusal):
            self.update()
        self.trainer.assert_not_called()

    def test_failed_ledger_write_withholds_update(self):
        self.setup_run()
        with patch.object(self.h.ledger, "append", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.update()
        self.assertEqual(self.h.epsilon(), 0)

    def test_concurrent_requests_cannot_both_spend_the_last_budget(self):
        self.setup_run(3)
        barrier = threading.Barrier(2)

        def attempt():
            barrier.wait(timeout=5)
            try:
                self.update()
                return True
            except PolicyRefusal:
                return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt) for _ in range(2)]
            self.assertEqual(sum(f.result() for f in futures), 1)
        self.trainer.assert_called_once()
        self.assertTrue(self.h.ledger.verify())

    def test_corrupt_history_blocks_training(self):
        self.setup_run()
        self.update()
        self.path.write_text(self.path.read_text().replace("dp_training", "modified"))
        with self.assertRaises(PolicyRefusal):
            self.update()
        self.trainer.assert_called_once()

    def test_unexpected_steps_withhold_update(self):
        self.setup_run()
        self.trainer.side_effect = lambda *args, **kwargs: args[1]
        with self.assertRaises(PolicyRefusal):
            self.update()
        self.assertEqual(self.h.epsilon(), 0)


if __name__ == "__main__":
    unittest.main()
