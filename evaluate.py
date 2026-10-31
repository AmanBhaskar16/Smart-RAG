"""Run Baseline RAG and Smart RAG on the same questions, save separate results + comparison table."""
import argparse, json, os
import numpy as np
from tqdm import tqdm
import config as C
from data import load_hotpot
from retriever import Retriever
from generator import Generator
from pipelines import BaselineRAG, SmartRAG
from metrics import em, f1, correct


def summarize(rows):
    answered = [r for r in rows if r["action"] != "abstain"]
    wrong = [r for r in answered if not r["correct"]]
    n = len(rows)
    return {
        "n": n,
        "EM": np.mean([r["em"] for r in rows]),
        "F1": np.mean([r["f1"] for r in rows]),
        "accuracy": np.mean([r["correct"] for r in rows]),
        "accuracy_on_answered": np.mean([r["correct"] for r in answered]) if answered else 0.0,
        "hallucination_rate": len(wrong) / n,
        "avg_retrievals": np.mean([r["retrievals"] for r in rows]),
        "abstain_rate": 1 - len(answered) / n,
        "direct_answer_rate": np.mean([r["action"] == "answer" for r in rows]),
        "avg_latency_s": np.mean([r["latency"] for r in rows]),
    }


def run(pipe, questions, name):
    rows = []
    for q in tqdm(questions, desc=name):
        o = pipe.run(q["question"])
        o.update(question=q["question"], gold=q["answer"],
                 em=em(o["answer"], q["answer"]), f1=f1(o["answer"], q["answer"]),
                 correct=correct(o["answer"], q["answer"]) and o["action"] != "abstain")
        rows.append(o)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tau_direct", type=float, default=C.TAU_DIRECT)
    ap.add_argument("--tau_abstain", type=float, default=C.TAU_ABSTAIN)
    ap.add_argument("--conf_mode", choices=["mean", "min", "blend"], default=C.CONF_MODE)
    a = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    questions, corpus = load_hotpot(a.n)
    print(f"{len(questions)} questions, {len(corpus)} passages, conf_mode={a.conf_mode}")
    ret, gen = Retriever(corpus, C.EMBED_MODEL), Generator(C.LLM_MODEL, C.MAX_NEW_TOKENS)

    base = run(BaselineRAG(ret, gen, conf_mode=a.conf_mode), questions, "Baseline RAG")
    smart = run(SmartRAG(ret, gen, a.tau_direct, a.tau_abstain, conf_mode=a.conf_mode),
                questions, "Smart RAG")
    json.dump(base, open("results/baseline_results.json", "w"), indent=1)
    json.dump(smart, open("results/smart_results.json", "w"), indent=1)

    sb, ss = summarize(base), summarize(smart)
    json.dump({"baseline": sb, "smart": ss}, open("results/summary.json", "w"), indent=1)

    lines = ["| Metric | Baseline RAG | Smart RAG |", "|---|---|---|"]
    for k in sb:
        f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
        lines.append(f"| {k} | {f(sb[k])} | {f(ss[k])} |")
    table = "\n".join(lines)
    open("results/comparison.md", "w").write(table)
    print("\n" + table)
