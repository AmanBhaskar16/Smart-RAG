import numpy as np
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, corpus, model_name):
        self.model = SentenceTransformer(model_name)
        self.corpus = corpus
        self.emb = self.model.encode(corpus, batch_size=64, normalize_embeddings=True,
                                     show_progress_bar=True)

    def search(self, query, k=4):
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.emb @ q
        idx = np.argsort(-sims)[:k]
        return [(self.corpus[i], float(sims[i])) for i in idx]

    def support(self, answer, passages):
        """Max cosine similarity between the answer and retrieved passages (evidence support)."""
        if not answer.strip():
            return 0.0
        a = self.model.encode([answer], normalize_embeddings=True, show_progress_bar=False)[0]
        p = self.model.encode(passages, normalize_embeddings=True, show_progress_bar=False)
        return float(np.max(p @ a))
