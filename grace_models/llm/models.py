"""Local MedGemma / Gemma 3 inference: zero-shot Yes/No probabilities + frozen embeddings, in one pass.

Per stay:
  1. Build one chat prompt per target: [instruction + patient summary] + [question]. The bracketed
     prefix is the same for every target (AMI, AHF, AFib, in-hospital death, LVEF<40).
  2. Run the prefix ONCE (KV cache + hidden states). From the hidden states take mean-pooled
     embeddings over the patient-summary tokens (last layer and a middle layer) for the
     frozen-feature + linear-head experiment.
  3. For each target, run only the question tokens on a copy of the cache and read the next-token
     logits: P(yes) = sigmoid(logsumexp(yes tokens) - logsumexp(no tokens)). `mass` = total
     probability on yes+no tokens, a format-compliance check (should be close to 1).
If the prefix does not tokenize as an exact prefix of the full prompt, or the cache copy fails, the
code falls back to a full forward pass per question (slower, same result).

The models are not fine-tuned (proposal 3.3). The 4B pair is the main comparison; both are
Gemma3ForConditionalGeneration checkpoints fed text only. The 27B pair needs ~55 GB of GPU memory in bf16
(one 80 GB A100/H100, or several GPUs: device_map="auto" spreads the layers).
Precision: bf16 on GPUs that support it (A100/H100/L40/RTX 30xx+), else fp32 (V100, CPU). Never fp16: Gemma
activations overflow in fp16.
"""
from __future__ import annotations

import copy
import math
import os

import numpy as np

MODELS = {
    # key: (HF repo, note)
    "medgemma-4b": ("google/medgemma-4b-it", "MedGemma 4B instruction-tuned (multimodal ckpt, text-only use)"),
    "gemma3-4b": ("google/gemma-3-4b-it", "Gemma 3 4B instruction-tuned (general-domain counterpart)"),
    "medgemma-27b": ("google/medgemma-27b-text-it", "MedGemma 27B text-only; needs ~55 GB in bf16"),
    "gemma3-27b": ("google/gemma-3-27b-it", "Gemma 3 27B; needs ~55 GB in bf16"),
}
PAIRS = {"4b": ("medgemma-4b", "gemma3-4b"), "27b": ("medgemma-27b", "gemma3-27b")}

INSTRUCTION = (
    "You are an emergency medicine physician. Below is the information recorded in the emergency "
    "department for an adult patient, up to {window} hours after arrival. Use only this information."
)
VISIT = "for this emergency department visit or any hospital admission that follows it"
QUESTIONS = {
    "ami": f"Will this patient be diagnosed with an acute myocardial infarction (STEMI or NSTEMI) {VISIT}?",
    "ahf": f"Will this patient be diagnosed with acute or acute-on-chronic (decompensated) heart failure {VISIT}?",
    "afib": ("Will this patient be diagnosed with atrial fibrillation (new or pre-existing: paroxysmal, "
             f"persistent, or permanent) {VISIT}?"),
    # extra tasks (grace_data.extra_outcomes). LVEF is only labeled for stays that got an echo after t_pred,
    # so the question is conditional on that echo, matching the label definition.
    "death_hosp": "Will this patient die during this emergency department visit or the hospital admission that follows it?",
    "lvef_lt40": ("If this patient has an echocardiogram later during this emergency department visit or the "
                  "hospital admission that follows it, will the left ventricular ejection fraction be below 40%?"),
}
ALL_QUESTION_KEYS = tuple(QUESTIONS)
ANSWER_FORMAT = "Answer with a single word: Yes or No."
QUESTION_MARK = "Question:"
YES_WORDS = ("Yes", "yes", " Yes", " yes", "YES")
NO_WORDS = ("No", "no", " No", " no", "NO")


def pick_device(pref: str = "auto"):
    import torch
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(model_key: str, device: str = "auto", offline: bool = False):
    """-> (model, tokenizer, device). Weights come from the HF cache (accept the Gemma / Health AI
    Developer Foundations terms on huggingface.co and `huggingface-cli login` once first)."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    repo = MODELS[model_key][0]
    dev = pick_device(device)
    dtype = pick_dtype(dev)
    tok = AutoTokenizer.from_pretrained(repo)
    cfg = AutoConfig.from_pretrained(repo)
    if cfg.model_type == "gemma3":  # multimodal checkpoint; we pass text only
        from transformers import Gemma3ForConditionalGeneration as Cls
    else:
        Cls = AutoModelForCausalLM
    if dev.type == "cuda" and torch.cuda.device_count() > 1:
        # 27B on several GPUs: accelerate spreads the layers; inputs go to the first GPU
        model = Cls.from_pretrained(repo, torch_dtype=dtype, device_map="auto").eval()
        dev = torch.device("cuda:0")
    else:
        model = Cls.from_pretrained(repo, torch_dtype=dtype).to(dev).eval()
    print(f"loaded {repo} on {dev} ({dtype}, {torch.cuda.device_count() if dev.type == 'cuda' else 0} GPU(s))")
    return model, tok, dev


def pick_dtype(dev):
    import torch
    if dev.type == "cuda":
        # native bf16 needs compute capability >= 8 (A100, L40, H100). is_bf16_supported() also reports
        # emulated (slow) bf16 on V100, so check the capability directly.
        return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float32
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def _answer_ids(tok, words) -> list[int]:
    ids = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if len(t) == 1:
            ids.add(t[0])
    if not ids:
        raise RuntimeError(f"no single-token encoding for {words}")
    return sorted(ids)


def build_prompt(tok, window_h: int, summary: str, radiology: str, question: str) -> tuple[str, str, str]:
    """-> (full chat string, the patient-data text, the question text)."""
    body = summary
    if radiology:
        body += "\n\nRadiology reports signed so far (most recent last):\n" + radiology
    q = f"{QUESTION_MARK} {question}\n{ANSWER_FORMAT}"
    content = INSTRUCTION.format(window=window_h) + "\n\n" + body + "\n\n" + q
    full = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True)
    return full, body, q


class Scorer:
    def __init__(self, model, tok, device, window_h: int, max_prompt_tokens: int = 3072,
                 targets=ALL_QUESTION_KEYS, mid_layer: int | None = None):
        self.model, self.tok, self.device, self.window_h = model, tok, device, window_h
        self.max_prompt_tokens = max_prompt_tokens
        self.targets = list(targets)
        self.yes = _answer_ids(tok, YES_WORDS)
        self.no = _answer_ids(tok, NO_WORDS)
        n_layers = self._n_layers()
        self.mid_layer = mid_layer if mid_layer is not None else (2 * n_layers) // 3
        self.use_cache_trick = True

    def _n_layers(self) -> int:
        c = self.model.config
        c = getattr(c, "text_config", c)
        return int(c.num_hidden_layers)

    def _ids(self, s: str):
        return self.tok(s, add_special_tokens=False, return_tensors="pt").input_ids[0]

    def _fit(self, summary: str, radiology: str) -> tuple[str, bool]:
        """Trim radiology (oldest text first) until the longest prompt fits max_prompt_tokens."""
        longest = max((QUESTIONS[t] for t in self.targets), key=len)
        rad, truncated = radiology, False
        while True:
            full, _, _ = build_prompt(self.tok, self.window_h, summary, rad, longest)
            n = len(self._ids(full))
            if n <= self.max_prompt_tokens or not rad:
                return rad, truncated
            keep = max(0, int(len(rad) * self.max_prompt_tokens / n * 0.95) - 50)
            rad, truncated = (rad[-keep:] if keep > 0 else ""), True

    def _yes_prob(self, logits) -> tuple[float, float]:
        import torch
        lp = torch.log_softmax(logits.float(), dim=-1)
        ly, ln = torch.logsumexp(lp[self.yes], 0), torch.logsumexp(lp[self.no], 0)
        logit = float(ly - ln)
        mass = float(torch.exp(torch.logsumexp(torch.stack([ly, ln]), 0)))
        return logit, mass

    def score(self, summary: str, radiology: str) -> dict:
        """-> {logit_<t>, p_<t>, mass_<t>, n_tokens, truncated, cache_used, emb_last, emb_mid}"""
        import torch
        rad, truncated = self._fit(summary, radiology)
        prompts = {t: build_prompt(self.tok, self.window_h, summary, rad, QUESTIONS[t]) for t in self.targets}
        full0, body, _ = prompts[self.targets[0]]
        cut = full0.index(QUESTION_MARK, full0.index(body) + len(body))
        prefix_ids = self._ids(full0[:cut])
        head_len = len(self._ids(full0[:full0.index(body)]))   # tokens before the patient data
        out = {"truncated": truncated, "n_tokens": 0, "cache_used": False}

        with torch.inference_mode():
            pre = self.model(input_ids=prefix_ids[None].to(self.device), use_cache=True,
                             output_hidden_states=True)
            hs = pre.hidden_states
            span = slice(min(head_len, len(prefix_ids) - 1), len(prefix_ids))
            out["emb_last"] = hs[-1][0, span].float().mean(0).cpu().numpy().astype(np.float16)
            out["emb_mid"] = hs[self.mid_layer][0, span].float().mean(0).cpu().numpy().astype(np.float16)
            cache = pre.past_key_values
            del hs, pre

            for t in self.targets:
                full_ids = self._ids(prompts[t][0])
                out["n_tokens"] = max(out["n_tokens"], len(full_ids))
                logits = None
                if (self.use_cache_trick and len(full_ids) > len(prefix_ids)
                        and torch.equal(full_ids[:len(prefix_ids)], prefix_ids)):
                    try:
                        suffix = full_ids[len(prefix_ids):][None].to(self.device)
                        r = self.model(input_ids=suffix, past_key_values=copy.deepcopy(cache), use_cache=True)
                        logits = r.logits[0, -1]
                        out["cache_used"] = True
                    except Exception as e:  # cache API differences across transformers versions
                        print(f"  prefix cache failed ({type(e).__name__}: {e}); using full passes")
                        self.use_cache_trick = False
                if logits is None:
                    logits = self.model(input_ids=full_ids[None].to(self.device), use_cache=False).logits[0, -1]
                lg, mass = self._yes_prob(logits)
                out[f"logit_{t}"], out[f"p_{t}"], out[f"mass_{t}"] = lg, 1 / (1 + math.exp(-lg)), mass
        return out

    @staticmethod
    def check_cache_equivalence(scorer: "Scorer", summary: str, radiology: str, tol: float = 0.05) -> dict:
        """Debug helper: compare cached-prefix logits with full-pass logits on one example."""
        a = scorer.score(summary, radiology)
        scorer.use_cache_trick = False
        b = scorer.score(summary, radiology)
        scorer.use_cache_trick = True
        diff = {t: abs(a[f"logit_{t}"] - b[f"logit_{t}"]) for t in scorer.targets}
        return {"max_abs_logit_diff": max(diff.values()), "per_target": diff,
                "ok": max(diff.values()) < tol, "cache_used": a["cache_used"]}
