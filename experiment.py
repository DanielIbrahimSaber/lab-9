import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # labs/lab09
from vector_search import HNSWIndex  # noqa: E402

from student import ShardedVectorStore  # noqa: E402

N, DIM, NODES = 2000, 32, [f"n{i}" for i in range(1, 9)]
rng = np.random.default_rng(0)
VECS = rng.normal(size=(N, DIM))
BATCH = [(f"doc{i}", v, f"text{i}") for i, v in enumerate(VECS)]


def rebalancing_and_balance():
    print("Adding a node (8 -> 9 nodes)")
    print("| vnodes | copies moved | fraction moved | ideal (1/9) | min docs/node | max docs/node | max/mean |")
    print("|---|---|---|---|---|---|---|")
    for vnodes in (1, 16, 128):
        store = ShardedVectorStore(NODES, DIM, vnodes=vnodes)
        store.upsert_many(BATCH)
        counts = [len(d) for d in store.copies().values()]
        moved = store.add_node("n9")
        print(f"| {vnodes} | {moved} | {moved / 6000:.3f} | {1 / 9:.3f} | {min(counts)} | {max(counts)} "
              f"| {max(counts) / np.mean(counts):.2f} |")


def ann_search():
    print("\nExact vs HNSW per node")
    store = ShardedVectorStore(NODES[:5], DIM)
    store.upsert_many(BATCH)
    queries = rng.normal(size=(100, DIM))
    truth = [[d for d, _ in store.search(q, 10)["results"]] for q in queries]
    exact_dist = np.mean([store.search(q, 10)["distances"] for q in queries])
    indexes = {}
    for node, docs in store.data.items():
        ids = sorted(docs)
        indexes[node] = (ids, HNSWIndex(DIM).build(np.array([docs[d][1] for d in ids])))
    print("| method | recall@10 | distances / query |")
    print("|---|---|---|")
    print(f"| exact | 1.000 | {exact_dist:.0f} |")
    for ef in (10, 50):
        recall, dist = [], []
        for q, true in zip(queries, truth):
            qn, found, used = q / np.linalg.norm(q), {}, 0
            for node, (ids, index) in indexes.items():
                start = index.distance_count
                for i in index.search(qn, 10, ef=ef):
                    found[ids[i]] = float(store.data[node][ids[i]][1] @ qn)
                used += index.distance_count - start
            top = sorted(found, key=lambda d: (-found[d], d))[:10]
            recall.append(len(set(top) & set(true)) / 10)
            dist.append(used)
        print(f"| HNSW ef={ef} | {np.mean(recall):.3f} | {np.mean(dist):.0f} |")


rebalancing_and_balance()
ann_search()
