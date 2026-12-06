"""Original tests for Practice 9."""

import unittest

import numpy as np

from student import ShardedVectorStore, TransactionAborted, Unavailable

NODES = ["n1", "n2", "n3", "n4", "n5"]
DIM = 8


class ExtraTests(unittest.TestCase):
    def test_two_failures_in_a_row_then_recovery(self):
        store = ShardedVectorStore(NODES, DIM, write_quorum=1)
        a, b, c = store.placement("doc")
        store.upsert("doc", np.ones(DIM), "v1")
        store.fail(a)
        store.fail(b)
        self.assertEqual(store.upsert("doc", -np.ones(DIM), "v2"), [c])
        self.assertTrue(store.search(np.ones(DIM), 1)["complete"])
        self.assertEqual(store.recover(a), 1)
        self.assertEqual(store.recover(b), 1)
        store.fail(c)
        self.assertEqual(store.get("doc"), "v2")  # both repaired replicas serve the new version

    def test_complete_search_can_return_an_old_version(self):
        # W=1 < N=3: the only node that saw v2 fails before the others return.
        store = ShardedVectorStore(NODES, DIM, write_quorum=1)
        a, b, c = store.placement("doc")
        store.upsert("doc", np.ones(DIM), "v1")
        store.fail(a)
        store.fail(b)
        store.upsert("doc", -np.ones(DIM), "v2")
        store.fail(c)
        store.recover(a)
        store.recover(b)
        answer = store.search(np.ones(DIM), 1)
        self.assertTrue(answer["complete"])
        self.assertEqual(store.get("doc"), "v1")
        self.assertAlmostEqual(answer["results"][0][1], 1.0)  # the old vector

    def test_empty_store_and_k_larger_than_store(self):
        store = ShardedVectorStore(NODES, DIM)
        answer = store.search(np.ones(DIM), 5)
        self.assertEqual((answer["results"], answer["complete"]), ([], True))
        store.upsert("only", np.ones(DIM), "x")
        self.assertEqual([d for d, _ in store.search(np.ones(DIM), 50)["results"]], ["only"])

    def test_overwriting_does_not_count_against_capacity(self):
        store = ShardedVectorStore(["a", "b"], DIM, replication=1, write_quorum=1, capacity=1)
        node = store.placement("x")[0]
        other = next(d for d in (f"y{i}" for i in range(99)) if store.placement(d)[0] == node)
        store.upsert("x", np.ones(DIM), "1")
        store.upsert("x", np.ones(DIM), "2")           # replaces, still one document
        with self.assertRaises(TransactionAborted):
            store.upsert(other, np.ones(DIM), "3")      # a second document does not fit
        self.assertEqual(store.get("x"), "2")

    def test_add_node_while_another_is_down_is_fixed_on_recovery(self):
        store = ShardedVectorStore(NODES, DIM)
        for i in range(100):
            store.upsert(f"doc{i}", np.random.default_rng(i).normal(size=DIM), str(i))
        store.fail("n1")
        store.add_node("n6")
        store.recover("n1")
        for node, docs in store.copies().items():
            expected = sorted(f"doc{i}" for i in range(100) if node in store.placement(f"doc{i}"))
            self.assertEqual(docs, expected, node)

    def test_unavailable_write_leaves_no_trace_in_a_batch(self):
        store = ShardedVectorStore(NODES, DIM)
        down = store.placement("b")[:2]
        for n in down:
            store.fail(n)
        with self.assertRaises(Unavailable):
            store.upsert_many([("a", np.ones(DIM), ""), ("b", np.ones(DIM), "")])
        store.recover(down[0])
        self.assertIsNone(store.get("a"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
