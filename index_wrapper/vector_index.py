from typing import Any, Dict, Optional

import faiss
import numpy as np


class VectorIndex:
    """
    FAISS wrapper using HNSW (graph-based ANN).
    - Supports cosine similarity (via normalization) or L2 distance.
    - Uses IndexHNSWFlat for ANN instead of brute-force flat index.
    - Update() rebuilds the index for simplicity (benchmark-friendly).
    """

    def __init__(
        self, dim: int, use_cosine: bool = True, hnsw_m: int = 32, ef_search: int = 64
    ):
        """
        Args:
            dim: dimension of embeddings
            use_cosine: if True, normalize embeddings and use inner product
            hnsw_m: number of neighbors per node in HNSW graph (higher = more accuracy, more memory)
            ef_search: controls accuracy/speed tradeoff at query time
        """
        self.dim = dim
        self.use_cosine = use_cosine
        self.hnsw_m = hnsw_m
        self.ef_search = ef_search
        self.index = None
        self.id_index = None
        self.emb = None
        self.metadata = None

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        if not self.use_cosine:
            return X
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X / norms

    def build(self, embeddings: np.ndarray, metadata: Optional[list[dict]] = None):
        self.emb = embeddings.astype("float32")

        if self.use_cosine:
            base = faiss.IndexHNSWFlat(
                self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT
            )
            normed = self._normalize(self.emb)
            self.index = base
            self.index.hnsw.efSearch = self.ef_search
            self.id_index = faiss.IndexIDMap(self.index)
            ids = np.arange(len(normed)).astype(np.int64)
            self.id_index.add_with_ids(normed, ids)
        else:
            base = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_L2)
            self.index = base
            self.index.hnsw.efSearch = self.ef_search
            self.id_index = faiss.IndexIDMap(self.index)
            ids = np.arange(len(self.emb)).astype(np.int64)
            self.id_index.add_with_ids(self.emb, ids)

        self.metadata = metadata or [{} for _ in range(len(self.emb))]

    def add(self, vectors: np.ndarray, metadata: Optional[list[dict]] = None):
        v = vectors.astype("float32")
        start_id = len(self.emb)
        self.emb = np.vstack([self.emb, v])
        ids = np.arange(start_id, start_id + len(v)).astype(np.int64)
        to_add = self._normalize(v) if self.use_cosine else v
        self.id_index.add_with_ids(to_add, ids)
        if metadata is None:
            metadata = [{} for _ in range(len(v))]
        self.metadata.extend(metadata)

    def update(self, idx: int, new_vec: np.ndarray):
        # rebuild to keep logic simple & correct for benchmarking
        self.emb[idx] = new_vec.reshape(1, -1)
        self._rebuild()

    def _rebuild(self):
        if self.use_cosine:
            base = faiss.IndexHNSWFlat(
                self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT
            )
            base.hnsw.efSearch = self.ef_search
            self.index = base
            self.id_index = faiss.IndexIDMap(self.index)
            normed = self._normalize(self.emb)
            ids = np.arange(len(self.emb)).astype(np.int64)
            self.id_index.add_with_ids(normed, ids)
        else:
            base = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_L2)
            base.hnsw.efSearch = self.ef_search
            self.index = base
            self.id_index = faiss.IndexIDMap(self.index)
            ids = np.arange(len(self.emb)).astype(np.int64)
            self.id_index.add_with_ids(self.emb, ids)

    def search(self, queries: np.ndarray, k: int = 10):
        Q = queries.astype("float32")
        Qn = self._normalize(Q) if self.use_cosine else Q
        D, I = self.id_index.search(Qn, k)
        return D, I

    def search_with_filter(
        self,
        query: np.ndarray,
        k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ):
        if not metadata_filter:
            return self.search(query.reshape(1, -1), k)

        # filter candidates manually
        mask = np.array(
            [
                all(
                    self.metadata[i].get(k_) == v_ for k_, v_ in metadata_filter.items()
                )
                for i in range(len(self.metadata))
            ]
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return np.array([[np.inf] * k], dtype="float32"), np.array(
                [[-1] * k], dtype="int64"
            )

        X = self.emb[idxs]
        q = query.astype("float32").reshape(1, -1)
        if self.use_cosine:
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
            qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
            sims = (Xn @ qn.T).reshape(-1)
            order = np.argsort(-sims)[:k]
            scores = sims[order]
            ids = idxs[order]
            return scores.reshape(1, -1), ids.reshape(1, -1)
        else:
            dists = np.linalg.norm(X - q, axis=1)
            order = np.argsort(dists)[:k]
            scores = dists[order]
            ids = idxs[order]
            return scores.reshape(1, -1), ids.reshape(1, -1)
