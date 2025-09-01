class BaseIndex:
    def add(self, vectors, ids=None):
        """Insert vectors into the index."""
        raise NotImplementedError

    def search(self, queries, k=10):
        """Search the index and return top-k results."""
        raise NotImplementedError

    def count(self):
        """Return number of vectors in the index."""
        raise NotImplementedError
