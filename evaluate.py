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


def _save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def run(pipe, questions, name, out_path=None, save_every=100, resume=False):
    rows = []
    if resume and out_path and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            rows = json.load(f)
        print(f"[{name}] Resuming from {len(rows)}/{len(questions)} saved results")
        questions = questions[len(rows):]

    for i, q in enumerate(tqdm(questions, desc=name), start=1):
        o = pipe.run(q["question"])
        o.update(question=q["question"], gold=q["answer"],
                 em=em(o["answer"], q["answer"]), f1=f1(o["answer"], q["answer"]),
                 correct=correct(o["answer"], q["answer"]) and o["action"] != "abstain")
        rows.append(o)
        if out_path and save_every > 0 and i % save_every == 0:
            _save_json(rows, out_path)

    if out_path:
        _save_json(rows, out_path)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=C.N_SAMPLES)
    ap.add_argument("--split", type=str, default=C.SPLIT)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tau_direct", type=float, default=C.TAU_DIRECT)
    ap.add_argument("--tau_abstain", type=float, default=C.TAU_ABSTAIN)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    questions, corpus = load_hotpot(a.n, split=a.split, offset=a.offset)
    print(f"{len(questions)} questions ({a.split}[{a.offset}:{a.offset + a.n}]), {len(corpus)} passages")
    ret, gen = Retriever(corpus, C.EMBED_MODEL), Generator(C.LLM_MODEL, C.MAX_NEW_TOKENS)

    base = run(BaselineRAG(ret, gen), questions, "Baseline RAG",
               out_path="results/baseline_results.json", save_every=a.save_every, resume=a.resume)
    smart = run(SmartRAG(ret, gen, a.tau_direct, a.tau_abstain), questions, "Smart RAG",
                out_path="results/smart_results.json", save_every=a.save_every, resume=a.resume)

    sb, ss = summarize(base), summarize(smart)
    _save_json({"split": a.split, "offset": a.offset, "baseline": sb, "smart": ss}, "results/summary.json")

    lines = ["| Metric | Baseline RAG | Smart RAG |", "|---|---|---|"]
    for k in sb:
        f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
        lines.append(f"| {k} | {f(sb[k])} | {f(ss[k])} |")
    table = "\n".join(lines)
    with open("results/comparison.md", "w", encoding="utf-8") as f:
        f.write(table)
    print("\n" + table)
