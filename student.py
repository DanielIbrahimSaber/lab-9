import bisect
import hashlib

import numpy as np


class Unavailable(Exception):
    """A read or write could not reach enough live replicas to succeed."""


class TransactionAborted(Exception):
    """A batch write was rejected by at least one live replica, so no changes were made."""


def _hash(text):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


class ShardedVectorStore:
    """Consistent-hash placement, replicas with a write quorum, scatter-gather k-NN, 2PC batches."""

    def __init__(self, nodes, dim: int, *, replication: int = 3, write_quorum: int = 2,
                 vnodes: int = 64, capacity: int | None = None):
        nodes = list(nodes)
        if (not isinstance(dim, int) or dim < 1 or vnodes < 1 or len(set(nodes)) != len(nodes)
                or any(not isinstance(n, str) or not n for n in nodes)
                or not 1 <= write_quorum <= replication <= len(nodes)):
            raise ValueError("invalid store parameters")
        self.dim, self.replication, self.write_quorum = dim, replication, write_quorum
        self.vnodes, self.capacity = vnodes, capacity
        self.data = {n: {} for n in nodes}
        self.up = set(nodes)
        self.written = set()  
        self.clock = 0
        self._build_ring()

    def _build_ring(self):
        self.ring = sorted((_hash(f"{n}#{i}"), n) for n in self.data for i in range(self.vnodes))
        self.keys = [h for h, _ in self.ring]

    def _vector(self, v):
        try:
            v = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("vector must be numeric")
        if v.shape != (self.dim,) or not np.isfinite(v).all() or not v.any():
            raise ValueError("vector must have dim finite numbers and not be all zeros")
        return v / np.linalg.norm(v)

    def _check_node(self, name):
        if name not in self.data:
            raise KeyError(name)

    # ---------------------------------------------------- membership and failures
    def placement(self, doc_id: str) -> list[str]:
        start = bisect.bisect(self.keys, _hash(doc_id))
        found = []
        for i in range(len(self.ring)):
            node = self.ring[(start + i) % len(self.ring)][1]
            if node not in found:
                found.append(node)
            if len(found) == self.replication:
                break
        return found

    def _repair(self, extra=()):
        newest = {}
        for store in [self.data[n] for n in self.up] + list(extra):
            for doc, rec in store.items():
                if doc not in newest or rec[0] > newest[doc][0]:
                    newest[doc] = rec
        count = 0
        for doc, rec in newest.items():
            for n in self.placement(doc):
                if n in self.up and self.data[n].get(doc, (-1,))[0] < rec[0]:
                    self.data[n][doc] = rec
                    count += 1
        return count

    def _prune(self):
        for n in self.up:
            for doc in list(self.data[n]):
                place = self.placement(doc)
                if n not in place and any(m in self.up and doc in self.data[m] for m in place):
                    del self.data[n][doc]

    def add_node(self, name: str) -> int:
        if not isinstance(name, str) or not name or name in self.data:
            raise ValueError("node name must be a new non-empty string")
        self.data[name] = {}
        self.up.add(name)
        self._build_ring()
        count = self._repair()
        self._prune()
        return count

    def remove_node(self, name: str) -> int:
        self._check_node(name)
        if len(self.data) - 1 < self.replication:
            raise ValueError("too few nodes would remain")
        leaving = self.data.pop(name)
        self.up.discard(name)
        self._build_ring()
        count = self._repair(extra=[leaving])
        self._prune()
        return count

    def fail(self, name: str) -> None:
        self._check_node(name)
        self.up.discard(name)

    def recover(self, name: str) -> int:
        self._check_node(name)
        self.up.add(name)
        count = self._repair()
        self._prune()
        return count

    def live_nodes(self) -> list[str]:
        return sorted(self.up)

    # ------------------------------------------------------------------- data
    def upsert(self, doc_id: str, vector, text: str = "") -> list[str]:
        return self.upsert_many([(doc_id, vector, text)])[doc_id]

    def upsert_many(self, items) -> dict[str, list[str]]:
        docs = {}
        for doc_id, vector, text in items:
            if not isinstance(doc_id, str) or not doc_id or doc_id in docs:
                raise ValueError(f"invalid or duplicate id {doc_id!r}")
            docs[doc_id] = (self._vector(vector), text)
        targets = {d: [n for n in self.placement(d) if n in self.up] for d in docs}
        if any(len(t) < self.write_quorum for t in targets.values()):
            raise Unavailable("fewer than write_quorum live replicas")
        involved = {n for t in targets.values() for n in t}
        if self.capacity is not None:
            for n in involved:
                mine = {d for d, t in targets.items() if n in t}
                if len(mine | set(self.data[n])) > self.capacity:
                    raise TransactionAborted(f"{n} is full")
        self.clock += 1
        for d, nodes in targets.items():
            for n in nodes:
                self.data[n][d] = (self.clock, *docs[d])
        self.written |= set(docs)
        return targets

    def get(self, doc_id: str):
        found = [self.data[n][doc_id] for n in self.placement(doc_id)
                 if n in self.up and doc_id in self.data[n]]
        if found:
            return max(found, key=lambda rec: rec[0])[2]
        if doc_id in self.written:
            raise Unavailable(doc_id)
        return None

    def search(self, query, k: int) -> dict:
        q = self._vector(query)
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        best = {} 
        distances = 0
        for n in sorted(self.up):
            store = self.data[n]
            distances += len(store)
            if not store:
                continue
            scores = np.array([rec[1] for rec in store.values()]) @ q
            local = sorted(zip(-scores, store))[:k]  
            for neg, doc in local:
                version = store[doc][0]
                if doc not in best or version > best[doc][0]:
                    best[doc] = (version, -float(neg))
        merged = sorted(best.items(), key=lambda item: (-item[1][1], item[0]))[:k]
        return {
            "results": [(doc, score) for doc, (_, score) in merged],
            "complete": all(any(d in self.data[n] for n in self.up) for d in self.written),
            "nodes_asked": len(self.up),
            "distances": distances,
        }

    def copies(self) -> dict[str, list[str]]:
        return {n: sorted(store) for n, store in self.data.items()}
