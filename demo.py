"""Interactive demo: shows Answer / Retrieve / Abstain decision per query."""
import config as C
from data import load_hotpot
from retriever import Retriever
from generator import Generator
from pipelines import SmartRAG

questions, corpus = load_hotpot(200)
smart = SmartRAG(Retriever(corpus, C.EMBED_MODEL), Generator(C.LLM_MODEL, C.MAX_NEW_TOKENS),
                 conf_mode=C.CONF_MODE)
print(f"Smart RAG demo (conf_mode={C.CONF_MODE}). Type a question (or 'q' to quit).")
while True:
    q = input("\nQ> ").strip()
    if q.lower() in {"q", "quit"}: break
    o = smart.run(q)
    print(f"Decision  : {o['action'].upper()}  (retrievals={o['retrievals']}, conf={o['confidence']:.2f})")
    print(f"Answer    : {o['answer']}\nLatency   : {o['latency']:.2f}s")
