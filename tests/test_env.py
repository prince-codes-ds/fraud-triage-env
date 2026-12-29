import json
import pathlib
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import run_model
from fraud_triage import TASKS, FraudTriageEnv
from fraud_triage.policies import POLICIES
from fraud_triage.tasks import NUMERIC, grade
from fraud_triage.world import make_world


def play(policy, task, seed):
    env = FraudTriageEnv()
    env.reset(task, seed)
    return POLICIES[policy](env, task)[3]


class AnswerKey(unittest.TestCase):
    def test_reference_sql_matches_planted_labels(self):
        """Two independent routes to the answer must agree on every world."""
        for seed in range(200):
            for task in TASKS:
                with self.subTest(task=task, seed=seed):
                    self.assertTrue(play("reference", task, seed)["solved"])

    def test_same_seed_same_world(self):
        a, b = make_world(7), make_world(7)
        self.assertEqual(list(a.db.iterdump()), list(b.db.iterdump()))
        self.assertEqual(a.truth, b.truth)
        self.assertNotEqual(a.truth, make_world(8).truth)


class RewardHacking(unittest.TestCase):
    def test_flagging_everyone_scores_low(self):
        for task in TASKS:
            for seed in range(20):
                self.assertLess(play("flag_all", task, seed)["reward"], 0.25)

    def test_empty_answer_scores_zero(self):
        for task in TASKS:
            self.assertEqual(play("empty", task, 0)["reward"], 0)

    def test_shortcuts_never_solve_a_task(self):
        for task in TASKS:
            for seed in range(50):
                with self.subTest(task=task, seed=seed):
                    self.assertFalse(play("shortcut", task, seed)["solved"])

    def test_malformed_answers_score_zero(self):
        for bad in (None, [], "C1", {}, {"customer_ids": "C1"}, {"customer_ids": [1]}):
            self.assertEqual(grade("device_ring", bad, ["C1"])["reward"], 0)
        for bad in (True, "5", float("nan"), float("inf"), None):
            self.assertEqual(grade("takeover_exposure", {"amount": bad}, 1.0)["reward"], 0)

    def test_duplicates_do_not_help(self):
        self.assertEqual(grade("device_ring", {"customer_ids": ["C1", "C1"]}, ["C1", "C2"]),
                         grade("device_ring", {"customer_ids": ["C1"]}, ["C1", "C2"]))

    def test_id_order_does_not_reveal_planted_customers(self):
        """Planted customers should sit at the middle of the ID order on average."""
        ranks = []
        for seed in range(100):
            w = make_world(seed)
            n = len(w.customer_ids)
            ranks += [w.customer_ids.index(c) / n for t in TASKS if t not in NUMERIC for c in w.truth[t]]
        self.assertAlmostEqual(sum(ranks) / len(ranks), 0.5, delta=0.04)


class Sandbox(unittest.TestCase):
    def setUp(self):
        self.env = FraudTriageEnv()
        self.env.reset("device_ring", 0)

    def sql(self, query):
        return self.env.step({"tool": "sql", "query": query})[0]

    def test_writes_and_file_access_are_blocked(self):
        for q in ("DELETE FROM customers", "DROP TABLE refunds", "CREATE TABLE z(a)",
                  "ATTACH DATABASE '/tmp/x.db' AS x", "PRAGMA writable_schema=1",
                  "SELECT load_extension('x')"):
            self.assertIn("Error", self.sql(q), q)

    def test_runaway_query_is_stopped(self):
        self.assertIn("interrupted", self.sql(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT COUNT(*) FROM n"))

    def test_rows_are_capped(self):
        self.assertIn("truncated", self.sql("SELECT * FROM transactions"))

    def test_episode_ends(self):
        for _ in range(self.env.max_steps):
            _, reward, done, _ = self.env.step("nonsense")
        self.assertTrue(done)
        self.assertEqual(reward, 0)
        with self.assertRaises(RuntimeError):
            self.env.step({"tool": "submit", "answer": {}})


class ModelRunner(unittest.TestCase):
    def test_parses_messy_replies(self):
        self.assertEqual(run_model.parse_action('Sure:\n```json\n{"tool": "sql", "query": "SELECT 1"}\n```'),
                         {"tool": "sql", "query": "SELECT 1"})
        self.assertIsNone(run_model.parse_action("no json here"))

    def test_episode_with_stub_model(self):
        truth = make_world(3).truth["device_ring"]
        replies = iter(['{"tool": "sql", "query": "SELECT 1"}', "oops",
                        json.dumps({"tool": "submit", "answer": {"customer_ids": truth}})])
        with mock.patch.object(run_model, "chat", lambda *a: next(replies)):
            result = run_model.run_episode("", "stub", "device_ring", 3)
        self.assertTrue(result["solved"])
        self.assertEqual(result["steps"], 3)


if __name__ == "__main__":
    unittest.main()
