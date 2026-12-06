# Practice 9 results

## Representation choices

- Each node stores `{doc_id: (version, unit_vector, text)}`. Each `upsert_many` call takes one new, increasing version number, and "newest" means the largest version.
- The ring holds `vnodes` points per node, hashed with `blake2b`.

## The six required cases

| # | Case | Observed outcome |
|---|---|---|
| 1 | 5 docs, `replication=3`, then `add_node("n6")` | Each doc sits on 3 distinct nodes (e.g. `d0 -> n3, n1, n5`). After adding n6 only `d2` and `d3` change placement, so 2 copies move. |
| 2 | Search with one node down, then with all replicas of `d0` down | One node down: `complete=True`, results equal exact search. All replicas of `d0` down: `complete=False` and `d0` is missing from the results. |
| 3 | Write while one replica is down, then `recover` | The down node still holds `v1` while live replicas return `v2`. `recover` returns 1. With every other replica failed, the recovered node alone returns `v2`. |
| 4 | Write with fewer than `write_quorum` live replicas | `Unavailable` is raised and 0 copies are stored. The quorum rule ensures an acknowledged write is on at least `W` nodes, so one node failing cannot erase it. |
| 5 | Batch of 12 docs with `capacity=3` | `TransactionAborted` is raised and 0 copies are kept on any node. |
| 6 | `W=1 < N=3` stale read | `complete=True` but the old version is returned (sequence below). |

Sequence for case 6 (`W=1`, placement `a, b, c`): write `v1`, fail `a` and `b`, write `v2` (reaches only `c`), fail `c`, recover `a` and `b`. Every document has a live copy, so `complete=True`, but the only live copies are `v1`, so `search` and `get` return `v1`. The rule `R + W > N` prevents this. With `N=3`, `W=2` and `R=2`, every read quorum overlaps every write quorum, so a read reaches a copy of the latest acknowledged write. With `W=2`, the step-3 write would fail with `Unavailable`.

## Experiment

Adding a node (8 -> 9 nodes)

| vnodes | copies moved | fraction moved | ideal (1/9) | min docs/node | max docs/node | max/mean |
|---|---|---|---|---|---|---|
| 1 | 696 | 0.116 | 0.111 | 141 | 1676 | 2.23 |
| 16 | 656 | 0.109 | 0.111 | 616 | 885 | 1.18 |
| 128 | 680 | 0.113 | 0.111 | 724 | 794 | 1.06 |

Exact vs HNSW per node

| method | recall@10 | distances / query |
|---|---|---|
| exact | 1.000 | 6000 |
| HNSW ef=10 | 0.968 | 1144 |
| HNSW ef=50 | 0.999 | 2953 |

Interpretation: the fraction of copies moved is close to the ideal 1/9 for every `vnodes` value, while balance improves as `vnodes` grows (max/mean 2.23, 1.18, 1.06). HNSW needs far fewer distance computations than exact search, and a larger `ef` raises recall at higher cost.

## CAP analysis

During a partition, reads stay available: `search` and `get` answer from live nodes, and `complete=False` flags missing data. Writes need `write_quorum` live replicas for each document, otherwise they are refused. Lowering `write_quorum` to 1 favors availability, so writes almost always succeed but the newest version can be hidden or lost (case 6). Raising it to `replication` favors consistency, so reads see the newest version but one down replica blocks writes for its documents.

## Key invariants

- Placement depends only on the ring, not on which nodes are up.
- A failed or aborted batch leaves no document on any node.
- After `add_node`, `remove_node` or `recover`, every live node holds exactly the documents whose placement includes it, at their newest version.
- `search` returns each document once, at its newest version.

## Known simplifications

- Single process, no threads, no persistence, no deletes, no hinted handoff.
- Rebalancing touches only live nodes. A down node is repaired and pruned when it recovers.
- `remove_node` reads the leaving node's disk even if it is down.
- `recover` repairs every stale document, not only those placed on the recovered node.
- Capacity is checked on writes only, not during rebalancing.

## Test runs

```
python test_student.py   -> Ran 17 tests ... OK
python test_extra.py     -> Ran 6 tests ... OK
```
