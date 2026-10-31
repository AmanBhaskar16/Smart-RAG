"""Baseline RAG vs Smart RAG (Answer - Retrieve - Abstain)."""
import time
import config as C


def _ctx(hits):
    return "\n\n".join(f"[{i+1}] {t}" for i, (t, _) in enumerate(hits))


class BaselineRAG:
    """Always retrieve, always answer."""
    def __init__(self, retriever, generator, conf_mode=C.CONF_MODE):
        self.r, self.g = retriever, generator
        self.conf_mode = conf_mode

    def run(self, q):
        t0 = time.time()
        hits = self.r.search(q, C.TOP_K)
        ans, conf = self.g.generate(q, _ctx(hits), conf_mode=self.conf_mode)
        return {"answer": ans, "action": "retrieve", "retrievals": 1,
                "confidence": conf, "latency": time.time() - t0}


class SmartRAG:
    """
    Step 1: closed-book answer + confidence (token probability).
            conf >= tau_direct            -> ANSWER directly (no retrieval)
    Step 2: else RETRIEVE, regenerate with context.
            final = 0.5*answer_conf + 0.5*evidence_support
            final < tau_abstain           -> ABSTAIN
            else                          -> answer from retrieved context
    """
    def __init__(self, retriever, generator, tau_direct=C.TAU_DIRECT,
                 tau_abstain=C.TAU_ABSTAIN, conf_mode=C.CONF_MODE):
        self.r, self.g = retriever, generator
        self.tau_direct, self.tau_abstain = tau_direct, tau_abstain
        self.conf_mode = conf_mode

    def run(self, q):
        t0 = time.time()
        ans, conf = self.g.generate(q, conf_mode=self.conf_mode)
        if conf >= self.tau_direct:
            return {"answer": ans, "action": "answer", "retrievals": 0,
                    "confidence": conf, "latency": time.time() - t0}
        hits = self.r.search(q, C.TOP_K)
        ans, a_conf = self.g.generate(q, _ctx(hits), conf_mode=self.conf_mode)
        support = self.r.support(ans, [t for t, _ in hits])
        final = 0.5 * a_conf + 0.5 * support
        if final < self.tau_abstain:
            return {"answer": "I don't know (insufficient evidence).", "action": "abstain",
                    "retrievals": 1, "confidence": final, "latency": time.time() - t0}
        return {"answer": ans, "action": "retrieve", "retrievals": 1,
                "confidence": final, "latency": time.time() - t0}
