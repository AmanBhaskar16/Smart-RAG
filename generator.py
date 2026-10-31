import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    def __init__(self, model_name, max_new_tokens=24):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def generate(self, question, context=None, conf_mode="mean"):
        """Returns (answer, confidence). Confidence = exp(mean token log-prob) in [0,1].
        conf_mode: "mean" (geometric mean), "min" (worst token), "blend" (0.5*mean + 0.5*min).
        """
        if context:
            sys = ("Answer the question using ONLY the context. "
                   "Reply with a short phrase (a few words), no explanation.")
            user = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        else:
            sys = "Answer the question from your own knowledge. Reply with a short phrase (a few words), no explanation."
            user = f"Question: {question}\nAnswer:"
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                  output_scores=True, return_dict_in_generate=True)
        gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        logps = [s.item() for s, t in zip(scores, gen_ids) if t.item() != self.tok.eos_token_id
                 and t.item() != self.tok.pad_token_id]

        if not logps:
            conf = 0.0
        elif conf_mode == "mean":
            conf = math.exp(sum(logps) / len(logps))
        elif conf_mode == "min":
            conf = math.exp(min(logps))
        elif conf_mode == "blend":
            conf = math.exp(0.5 * sum(logps) / len(logps) + 0.5 * min(logps))
        else:
            raise ValueError(f"Unknown conf_mode: {conf_mode!r}")

        answer = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        return answer, conf
