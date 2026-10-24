"""Sweep tau_direct to plot accuracy vs. retrieval-calls trade-off (good for the report)."""
import argparse, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from data import load_hotpot
from retriever import Retriever
from generator import Generator
from pipelines import SmartRAG
from evaluate import run, summarize

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); a = ap.parse_args()
questions, corpus = load_hotpot(a.n)
ret, gen = Retriever(corpus, C.EMBED_MODEL), Generator(C.LLM_MODEL, C.MAX_NEW_TOKENS)

pts = []
for td in [0.5, 0.65, 0.8, 0.9, 1.01]:          # 1.01 == always retrieve
    s = summarize(run(SmartRAG(ret, gen, td, C.TAU_ABSTAIN), questions, f"tau_direct={td}"))
    pts.append({"tau_direct": td, **s}); print(td, s["accuracy"], s["avg_retrievals"])
json.dump(pts, open("results/sweep.json", "w"), indent=1)

plt.plot([p["avg_retrievals"] for p in pts], [p["accuracy"] for p in pts], "o-")
plt.xlabel("Avg retrieval calls / query"); plt.ylabel("Accuracy"); plt.title("Smart RAG: accuracy vs retrieval cost")
plt.grid(True); plt.savefig("results/tradeoff.png", dpi=150, bbox_inches="tight")
