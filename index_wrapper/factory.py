from .vector_index import VectorIndex


def IndexFactory(backend: str, dim: int, metric="l2", hnsw_m=32, ef_search=64):
    backend = backend.lower()
    if backend == "faiss":
        use_cosine = metric.lower() not in ("l2", "euclid", "l2distance")
        return VectorIndex(
            dim=dim, use_cosine=use_cosine, hnsw_m=hnsw_m, ef_search=ef_search
        )
        raise ValueError(f"Unknown backend: {backend}")
