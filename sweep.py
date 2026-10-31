"""Sweep tau_direct × conf_mode to compare accuracy vs. retrieval-calls trade-off."""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from data import load_hotpot
from retriever import Retriever
from generator import Generator
from pipelines import SmartRAG
from evaluate import run, summarize

CONF_MODES = ["mean", "min", "blend"]
TAU_VALUES = [0.5, 0.65, 0.8, 0.9, 1.01]       # 1.01 == always retrieve

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()

questions, corpus = load_hotpot(a.n)
ret, gen = Retriever(corpus, C.EMBED_MODEL), Generator(C.LLM_MODEL, C.MAX_NEW_TOKENS)

os.makedirs("results", exist_ok=True)

all_results = {}
for mode in CONF_MODES:
    print(f"\n{'='*50}")
    print(f"  conf_mode = {mode}")
    print(f"{'='*50}")
    pts = []
    for td in TAU_VALUES:
        s = summarize(run(SmartRAG(ret, gen, td, C.TAU_ABSTAIN, conf_mode=mode),
                          questions, f"{mode} tau={td}"))
        pts.append({"tau_direct": td, **s})
        print(f"  tau={td:.2f}  acc={s['accuracy']:.3f}  "
              f"retrievals={s['avg_retrievals']:.2f}  abstain={s['abstain_rate']:.2f}")
    all_results[mode] = pts

json.dump(all_results, open("results/sweep_modes.json", "w"), indent=1)

# --- Plot: one line per mode ---
markers = {"mean": "o-", "min": "s--", "blend": "D-."}
colors  = {"mean": "#1f77b4", "min": "#ff7f0e", "blend": "#2ca02c"}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: accuracy vs retrieval cost
ax = axes[0]
for mode, pts in all_results.items():
    ax.plot([p["avg_retrievals"] for p in pts],
            [p["accuracy"] for p in pts],
            markers[mode], color=colors[mode], label=mode, markersize=7)
    for p in pts:
        ax.annotate(f'{p["tau_direct"]:.2f}',
                    (p["avg_retrievals"], p["accuracy"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)
ax.set_xlabel("Avg retrieval calls / query")
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy vs Retrieval Cost")
ax.legend(title="conf_mode")
ax.grid(True, alpha=0.3)

# Right: accuracy on answered vs abstain rate
ax = axes[1]
for mode, pts in all_results.items():
    ax.plot([p["abstain_rate"] for p in pts],
            [p["accuracy_on_answered"] for p in pts],
            markers[mode], color=colors[mode], label=mode, markersize=7)
ax.set_xlabel("Abstain Rate")
ax.set_ylabel("Accuracy on Answered")
ax.set_title("Precision vs Coverage Trade-off")
ax.legend(title="conf_mode")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/tradeoff_modes.png", dpi=150, bbox_inches="tight")
print(f"\nSaved: results/tradeoff_modes.png")

# --- Print summary table ---
print(f"\n{'Mode':<8} {'tau':>6} {'Acc':>7} {'Acc/Ans':>8} {'Retr':>6} {'Abstain':>8} {'Latency':>8}")
print("-" * 60)
for mode, pts in all_results.items():
    for p in pts:
        print(f"{mode:<8} {p['tau_direct']:>6.2f} {p['accuracy']:>7.3f} "
              f"{p['accuracy_on_answered']:>8.3f} {p['avg_retrievals']:>6.2f} "
              f"{p['abstain_rate']:>8.3f} {p['avg_latency_s']:>8.2f}")
