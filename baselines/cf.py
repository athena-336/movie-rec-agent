"""Item-item cosine collaborative filtering on liked movies (history only)."""
import numpy as np


class ItemCF:
    def __init__(self, liked, items):
        """liked: {user_id: set of movie_id}; items: all catalog movie ids."""
        self.items = sorted(items)
        self.col = {m: i for i, m in enumerate(self.items)}
        x = np.zeros((len(liked), len(self.items)), dtype="float32")
        for row, movies in enumerate(liked.values()):
            for m in movies:
                if m in self.col:
                    x[row, self.col[m]] = 1
        norm = np.linalg.norm(x, axis=0)
        self.x = x / np.where(norm == 0, 1, norm)
        self.popularity = x.sum(axis=0)

    def rank(self, history, candidates):
        profile = np.zeros(len(self.items), dtype="float32")
        for m in history:
            if m in self.col:
                profile[self.col[m]] = 1
        scores = self.x.T @ (self.x @ profile)

        def key(m):
            i = self.col[m]
            return (-float(scores[i]), -float(self.popularity[i]), m)  # popularity breaks ties

        return sorted((m for m in candidates if m in self.col), key=key)
