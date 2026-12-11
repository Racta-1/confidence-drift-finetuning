"""Model wrappers for fine-tuning and for scoring checkpoints.

Plain-language summary: the same model has to do two jobs here. During
fine-tuning it learns from training questions through small add-on weights
(LoRA adapters), saved at chosen moments as checkpoints. During probing, each
saved checkpoint is plugged back into the original model and asked the fixed
probe questions, exactly the way GroundCheck asks them, so every checkpoint is
measured the same way.

`HFTrainable` wraps a Hugging Face vision-language model (anything GroundCheck's
HFAdapter loads). `ToyTrainable` is a tiny fake model used by the automatic
tests so the whole pipeline can be checked on a CPU in seconds.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re

import numpy as np

from .gc import use_groundcheck

DEFAULT_LORA_TARGET = r".*(language_model|text_model)\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


# ---------------------------------------------------------------------------
# Hugging Face models
# ---------------------------------------------------------------------------
class HFTrainable:
    """A GroundCheck HFAdapter plus what is needed to fine-tune it with LoRA and to
    swap saved LoRA checkpoints in and out for probing."""

    def __init__(self, cfg: dict):
        use_groundcheck(cfg)
        from groundcheck.models import load_adapter
        self.cfg = cfg
        self.adapter = load_adapter(cfg["model"])
        self.torch = self.adapter.torch
        self.base_model = self.adapter.model
        self._active = None
        self._peft = None

    # -- training ----------------------------------------------------------
    def prepare_for_training(self):
        from peft import LoraConfig, get_peft_model
        torch = self.torch
        tc = self.cfg["train"]
        lc = tc.get("lora", {})
        target = lc.get("target_modules", DEFAULT_LORA_TARGET)
        names = [n for n, _ in self.base_model.named_modules()]
        hits = [n for n in names if (re.fullmatch(target, n) if isinstance(target, str) else n.split(".")[-1] in target)]
        if not hits:
            sample = [n for n in names if n.endswith(("q_proj", "qkv", "proj"))][:10]
            raise ValueError(f"LoRA target {target!r} matched no modules. Example module names: {sample}")
        self.lora_modules = hits
        conf = LoraConfig(r=int(lc.get("r", 16)), lora_alpha=int(lc.get("alpha", 32)),
                          lora_dropout=float(lc.get("dropout", 0.05)), target_modules=target,
                          bias="none", init_lora_weights=True)
        self.base_model.train()
        if tc.get("gradient_checkpointing", True):
            self.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.base_model.enable_input_require_grads()
        model = get_peft_model(self.base_model, conf)
        for p in model.parameters():  # train LoRA weights in fp32 for stable optimizer steps
            if p.requires_grad:
                p.data = p.data.float()
        self.model = model
        self.adapter.model = model
        self.autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.cfg["model"].get("dtype"))
        return [p for p in model.parameters() if p.requires_grad]

    def _encode(self, image, prompt, answer):
        """Token ids for prompt + answer, with labels on the answer tokens only."""
        torch = self.torch
        proc = self.adapter.processor
        img = self.adapter._img(image)
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        asst = {"role": "assistant", "content": [{"type": "text", "text": answer}]}
        full = proc.apply_chat_template([user, asst], add_generation_prompt=False)
        head = proc.apply_chat_template([user], add_generation_prompt=True)
        inp = proc(text=[full], images=[[img]], return_tensors="pt")
        ids = inp["input_ids"][0]
        head_ids = proc(text=[head], images=[[img]], return_tensors="pt")["input_ids"][0]
        n_head = len(head_ids)
        labels = ids.clone()
        if len(ids) > n_head and torch.equal(ids[:n_head], head_ids):
            labels[:n_head] = -100
        else:  # template is not prefix-stable: supervise from the last occurrence of the answer tokens
            a = self.adapter.tok(answer, add_special_tokens=False).input_ids
            start = _find_last(ids.tolist(), a)
            if start is None:
                raise ValueError(f"could not locate answer tokens for {answer!r}")
            labels[:start] = -100
        pad = self.adapter.tok.pad_token_id
        if pad is not None:
            labels[ids == pad] = -100
        inp["labels"] = labels.unsqueeze(0)
        return inp

    def loss(self, ex: dict, image):
        torch = self.torch
        inp = self._encode(image, ex["prompt"], ex["target"]).to(self.model.device)
        ctx = (torch.autocast(device_type=self.model.device.type, dtype=self.autocast_dtype)
               if self.autocast_dtype else _null())
        with ctx:
            out = self.model(**inp)
        return out.loss

    def eval_mode(self):
        self.adapter.model.eval()

    def train_mode(self):
        self.adapter.model.train()

    def save_checkpoint(self, path: str):
        self.model.save_pretrained(path)

    # -- probing -----------------------------------------------------------
    def use_checkpoint(self, path: str | None, tag: str):
        """Make the LoRA weights saved at `path` active (None = original model)."""
        from peft import PeftModel
        if path is None:
            self.adapter.model = self.base_model
            self._active = None
            return
        if self._peft is None:
            self._peft = PeftModel.from_pretrained(self.base_model, path, adapter_name=tag).eval()
        else:
            self._peft.load_adapter(path, adapter_name=tag)
        self._peft.set_adapter(tag)
        if self._active and self._active != tag:
            self._peft.delete_adapter(self._active)
        self._active = tag
        self.adapter.model = self._peft

    def generate_scored(self, image, prompt, max_new_tokens=24):
        """Greedy answer plus, for each generated token, its log-probability, the
        entropy of the next-token distribution and the top-2 probability gap."""
        torch = self.torch
        ad = self.adapter
        inp = ad._inputs(image, prompt)
        L = inp["input_ids"].shape[1]
        with torch.no_grad():
            out = ad.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                    output_scores=True, return_dict_in_generate=True)
        seq = out.sequences[0, L:].tolist()
        g = getattr(ad.model.generation_config, "eos_token_id", None)
        eos = {t for t in [ad.tok.eos_token_id, ad.tok.pad_token_id, *(g if isinstance(g, list) else [g])] if t is not None}
        lps, ents, mars, keep = [], [], [], []
        for t, tid in enumerate(seq):
            if tid in eos:
                break
            lsm = out.scores[t][0].float().log_softmax(-1)
            p = lsm.exp()
            lps.append(float(lsm[tid]))
            ents.append(float(-(p * lsm).sum()))
            top = p.topk(2).values
            mars.append(float(top[0] - top[1]))
            keep.append(tid)
        text = ad.tok.decode(keep, skip_special_tokens=True).strip()
        return text, lps, ents, mars


def _find_last(seq, sub):
    if not sub:
        return None
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i
    return None


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------------------
# Tiny fake model for tests
# ---------------------------------------------------------------------------
class ToyTrainable:
    """A small torch model with the same interface as HFTrainable. It reads an
    8x8 grayscale image and a hashed question and scores a fixed answer
    vocabulary. It learns quickly, so confidence visibly changes over a few
    dozen steps. Used only by tests and the --toy smoke run."""

    VOCAB = ["yes", "no", "liver", "lung", "brain", "kidney", "heart", "ct", "mri", "x ray", "A", "B", "C", "D", "E"]

    def __init__(self, cfg: dict):
        import torch
        use_groundcheck(cfg)
        from groundcheck import prompts as PR
        self.PR = PR
        self.torch = torch
        self.cfg = cfg
        torch.manual_seed(int(cfg.get("train", {}).get("seed", 0)))
        self.net = torch.nn.Sequential(torch.nn.Linear(8 * 8 + 64, 64), torch.nn.Tanh(),
                                       torch.nn.Linear(64, len(self.VOCAB)))
        self.name = "toy"
        self.adapter = self  # probing calls go to this object

    # features
    def _x(self, image, prompt):
        torch = self.torch
        a = np.asarray(image.convert("L").resize((8, 8)), dtype=np.float32).ravel() / 255.0 - 0.5
        h = hashlib.sha256(prompt.splitlines()[0].encode()).digest()
        q = np.unpackbits(np.frombuffer(h[:8], dtype=np.uint8)).astype(np.float32)
        return torch.tensor(np.concatenate([a, q]))[None]

    def _logp(self, image, prompt):
        return self.net(self._x(image, prompt)).log_softmax(-1)[0]

    def _idx(self, ans):
        n = self.PR.norm(ans)
        for i, v in enumerate(self.VOCAB):
            if self.PR.norm(v) == n:
                return i
        return None

    # training
    def prepare_for_training(self):
        self.autocast_dtype = None
        return list(self.net.parameters())

    def loss(self, ex, image):
        i = self._idx(ex["target"])
        lp = self._logp(image, ex["prompt"])
        return -lp[i] if i is not None else lp.sum() * 0.0

    def eval_mode(self):
        self.net.eval()

    def train_mode(self):
        self.net.train()

    def save_checkpoint(self, path):
        os.makedirs(path, exist_ok=True)
        self.torch.save(self.net.state_dict(), os.path.join(path, "toy.pt"))

    def use_checkpoint(self, path, tag):
        if path is not None:
            self.net.load_state_dict(self.torch.load(os.path.join(path, "toy.pt")))

    # GroundCheck adapter interface used by probing
    def option_probs(self, image, prompt, options):
        with self.torch.no_grad():
            lp = self._logp(image, prompt).numpy()
        v = np.array([lp[self._idx(o)] if self._idx(o) is not None else -20.0 for o in options])
        p = np.exp(v - v.max())
        p /= p.sum()
        return {o: float(x) for o, x in zip(options, p)}

    def generate_scored(self, image, prompt, max_new_tokens=24):
        from .estimators import step_stats
        with self.torch.no_grad():
            lp = self._logp(image, prompt).numpy()
        i = int(lp.argmax())
        h, m = step_stats(lp)
        return self.VOCAB[i], [float(lp[i])], [h], [m]

    def generate(self, image, prompt, n=1, temperature=0.0, max_new_tokens=24):
        with self.torch.no_grad():
            lp = self._logp(image, prompt).numpy()
        if not temperature:
            i = int(lp.argmax())
            return [(self.VOCAB[i], float(lp[i]))] * n
        rng = np.random.default_rng(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))
        p = np.exp(lp / temperature)
        p /= p.sum()
        return [(self.VOCAB[j], float(lp[j])) for j in rng.choice(len(p), size=n, p=p)]

    def answer_logprob(self, image, prompt, answer):
        with self.torch.no_grad():
            lp = self._logp(image, prompt)
        i = self._idx(answer)
        return (float(lp[i]) if i is not None else -20.0), 1


def load_trainable(cfg: dict):
    if cfg["model"].get("adapter") == "toy":
        return ToyTrainable(cfg)
    return HFTrainable(cfg)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o if not isinstance(o, float) or math.isfinite(o) else None)
