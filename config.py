EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # CPU ok. GPU/Colab: "Qwen/Qwen2.5-1.5B-Instruct"
TOP_K = 4
MAX_NEW_TOKENS = 24

# Smart RAG thresholds (tune with sweep.py)
TAU_DIRECT = 0.80    # closed-book confidence >= this -> answer without retrieval
TAU_ABSTAIN = 0.45   # post-retrieval confidence < this -> abstain

# Confidence mode: "mean" | "min" | "blend"
CONF_MODE = "mean"
