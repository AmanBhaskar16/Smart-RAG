"""HotpotQA (distractor setting) -> questions + a self-contained corpus."""
from datasets import load_dataset


def load_hotpot(n=200, split="validation", offset=0):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"{split}[{offset}:{offset + n}]")
    questions, corpus, seen = [], [], set()
    for ex in ds:
        questions.append({"id": ex["id"], "question": ex["question"], "answer": ex["answer"]})
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            text = f"{title}: {' '.join(s.strip() for s in sents)}"
            if text not in seen:
                seen.add(text)
                corpus.append(text)
    return questions, corpus
