# Smart RAG: Decide When to Answer or Search

**Minor Project No. 15, IIIT Ranchi**

A retrieval-augmented QA system that decides, for each query, whether to **Answer** directly, **Retrieve** evidence first, or **Abstain** when the evidence is insufficient. It is compared against a Baseline RAG that always retrieves.

## How it works

**Baseline RAG:** query → embedding → top-4 cosine retrieval → context → LLM answer (always retrieves).

**Smart RAG (Answer–Retrieve–Abstain):**
1. Generate a closed-book answer. Confidence = exp(mean token log-prob).
2. If confidence ≥ `TAU_DIRECT`, **answer directly** (0 retrieval calls).
3. Otherwise **retrieve** the top-4 passages and regenerate with context.
   Final score = 0.5 × answer confidence + 0.5 × answer–evidence similarity.
4. If the final score < `TAU_ABSTAIN`, **abstain**. Otherwise return the answer.

Baseline and Smart RAG results are stored separately (`results/baseline_results.json`, `results/smart_results.json`).

## Stack

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- LLM: `Qwen/Qwen2.5-0.5B-Instruct`
- Dataset: HotpotQA (distractor setting)
- Retrieval: NumPy cosine similarity over a corpus built from the dataset passages

## Results

Setup: 100 HotpotQA validation questions, CPU-only laptop (Intel i7, 8 GB RAM), `TAU_DIRECT=0.80`, `TAU_ABSTAIN=0.45`.

| Metric | Baseline RAG | Smart RAG |
|---|---|---|
| EM | 0.220 | 0.220 |
| F1 | 0.310 | 0.326 |
| Accuracy | 0.360 | 0.390 |
| Accuracy on answered | 0.360 | 0.500 |
| Incorrect-answer rate | 0.640 | 0.390 |
| Avg. retrievals / query | 1.00 | 0.91 |
| Abstain rate | 0.00 | 0.22 |
| Direct-answer rate | 0.00 | 0.09 |
| Avg. latency (s) | 3.67 | 4.70 |

**Takeaways**
- Smart RAG abstained on 22% of queries. This raised accuracy on answered queries from 0.36 to 0.50 and cut incorrect answers, at the cost of lower coverage.
- Overall EM and accuracy are comparable. The differences are within noise at n=100.
- With the default threshold, only 9% of queries were answered without retrieval, and the extra closed-book call adds about 28% latency.

### Threshold sweep (n=50)

Varying `TAU_DIRECT` shows the accuracy vs. retrieval-cost trade-off (`results/tradeoff.png`):

| TAU_DIRECT | Accuracy | Avg. retrievals / query |
|---|---|---|
| 0.50 | 0.46 | 0.46 |
| 0.65 | 0.46 | 0.74 |
| 0.80 (default) | 0.42 | 0.88 |
| 0.90 | 0.34 | 0.98 |
| 1.01 (always retrieve) | 0.34 | 1.00 |

Lower thresholds gave higher accuracy with fewer retrieval calls on this sample. With only 50 questions this is a trend, not a conclusive result.

![Accuracy vs retrieval cost](results/tradeoff.png)

## Demo

`python demo.py` shows the decision for each query:

| Query | Decision | Retrievals | Confidence |
|---|---|---|---|
| Who is older, Annie Morton or Terry Richardson? | ANSWER | 0 | 0.90 |
| Were Scott Derrickson and Ed Wood of the same nationality? | RETRIEVE | 1 | 0.48 |
| What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell? | ABSTAIN | 1 | 0.26 |

## Project structure

```
config.py       model names, top-k, thresholds
data.py         HotpotQA loader and corpus builder
retriever.py    sentence-transformer embeddings and cosine search
generator.py    Qwen generation with token-probability confidence
pipelines.py    BaselineRAG and SmartRAG
metrics.py      EM, F1, correctness
evaluate.py     runs both pipelines, writes results/
sweep.py        threshold sweep, writes results/tradeoff.png
demo.py         interactive demo
results/        outputs of the runs
```

## Setup and usage

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt accelerate

python evaluate.py --n 100     # Baseline vs Smart comparison
python sweep.py --n 50         # threshold sweep and plot
python demo.py                 # interactive demo
```

The first run downloads the dataset and models (about 1.2 GB). Everything runs on CPU.

## Limitations

- The 0.5B model's confidence is weakly calibrated, so the closed-book step answers directly on few queries.
- Evaluation uses small samples (50 to 100 questions), so small differences are not statistically significant.
- The extra closed-book call increases latency.
- The small model sometimes ignores answer format (for example, giving a nationality for a yes/no question).
- Correctness uses a lenient string match (EM, containment, or F1 ≥ 0.5), not human judgment.

## Future work

- Evaluate on a larger held-out set, with thresholds tuned on a separate split.
- Test Natural Questions, TriviaQA and TruthfulQA.
- Better confidence estimation (calibration, ensembles, a learned router).
- Larger LLMs such as Qwen 1.5B/7B or Llama on GPU.

## Authors

Aman Bhaskar,Ayush Singhal and Priyanshu Saharan, Minor Project No. 15, IIIT Ranchi.