import faiss
import numpy as np

from .base import BaseIndex  # assuming you have BaseIndex


class FaissHNSWWrap(BaseIndex):
    def __init__(self, dim, metric="l2", M=32, ef_construction=200, ef_search=64):
        if metric == "l2":
            metric_type = faiss.METRIC_L2
        elif metric == "ip":
            metric_type = faiss.METRIC_INNER_PRODUCT
        else:
            raise ValueError("Unsupported metric: choose 'l2' or 'ip'")

        # HNSW index (graph-based ANN)
        self.index = faiss.IndexHNSWFlat(dim, M, metric_type)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        self.dim = dim

    def add(self, vectors, ids=None):
        vectors = np.array(vectors).astype("float32")
        if ids is not None:
            ids = np.array(ids).astype("int64")
            self.index.add_with_ids(vectors, ids)
        else:
            self.index.add(vectors)

    def search(self, queries, k=10):
        queries = np.array(queries).astype("float32")
        distances, indices = self.index.search(queries, k)
        return distances, indices

    def count(self):
        return self.index.ntotal
