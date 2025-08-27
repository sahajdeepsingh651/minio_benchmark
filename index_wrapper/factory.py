from .faiss_wrapper import FaissWrapper


def IndexFactory(backend: str, dim: int, metric="l2"):
    """
    Create an index backend by name.
    Example: IndexFactory("faiss", dim=128, metric="l2")
    """
    backend = backend.lower()

    if backend == "faiss":
        return FaissWrapper(dim, metric)

    raise ValueError(f"Unknown backend: {backend}")
