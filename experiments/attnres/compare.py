"""Paired first-token and teacher-forced comparisons on a single GPU."""
import ctypes as C
import json
import argparse
import os
import time
import traceback

import numpy as np
import torch
from open_neon.gguf_residuals import GemmaResiduals

CASES = [
    ("What is the capital of France? Answer with one word.", "Paris"),
    ("What is 37 multiplied by 14? Give the number only.", "518"),
    ("Translate 'hello' to Spanish. One word only.", "Hola"),
    ("What is the chemical symbol for gold? Reply with the symbol only.", "Au"),
    ("Return just the next number: 3, 6, 12, 24,", "48"),
    ("Which is larger, 9.11 or 9.9? Return only the larger number.", "9.9"),
    ("In Python, what does len([1,2,3]) return? Number only.", "3"),
    ("Name the planet known as the Red Planet. One word.", "Mars"),
    ("Write the opposite of cold. One lowercase word.", "hot"),
    ("Reply with exactly the word: blue", "blue"),
    ("What is 17 minus 8? Number only.", "9"),
    ("Name the largest ocean on Earth. One word.", "Pacific"),
]
torch.set_num_threads(1)
lib = C.CDLL(".local/experiment/" + ("answer.so" if os.getenv("NEON_COLLECT") == "answer" else
                                    "teacher.so" if os.getenv("NEON_COLLECT") == "1" else
                                    "sm120.so" if os.getenv("NEON_SM120") == "1" else "bridge.so"))
fp = C.POINTER(C.c_float)
ip = C.POINTER(C.c_int)
callback = C.CFUNCTYPE(C.c_int, C.c_char_p, fp, C.c_int)
lib.forward_ids.restype = fp
lib.configure.restype = C.c_bool
lib.shutdown_model.restype = None
adapter = GemmaResiduals()
errors = []


@callback
def visit(name, ptr, size):
    try:
        x = torch.from_numpy(np.ctypeslib.as_array(ptr, shape=(1, size, 2816)))
        with torch.no_grad():
            return int(adapter(name.decode(), x))
    except Exception:
        errors.append(traceback.format_exc())
        return -1


def encode(text):
    ids = (C.c_int * 128)()
    n = lib.encode(text.encode(), ids, 128)
    if not 0 < n <= 128:
        raise ValueError("prompt requires 1 to 128 tokens including special tokens")
    return ids[:n]


def predict(ids, strength):
    adapter.begin(strength or 0)
    ptr = lib.forward_ids((C.c_int * len(ids))(*ids), len(ids))
    if errors:
        raise RuntimeError(errors[0])
    if not ptr:
        raise RuntimeError("decode failed")
    if strength is not None and adapter.step != 60:
        raise RuntimeError(f"only {adapter.step} residual sites ran")
    logits = torch.from_numpy(np.ctypeslib.as_array(ptr, shape=(len(ids), vocab)))
    if not torch.isfinite(logits).all():
        raise RuntimeError("nonfinite logits")
    return logits


def template(question):
    return f"<|turn>user\n{question}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def generate(question, mode, strength, match_rms):
    adapter.mode = mode
    adapter.match_rms = match_rms
    if not lib.configure(None if mode == "native" else visit):
        raise RuntimeError("context allocation failed")
    ids = encode(template(question))
    text = bytearray()
    for _ in range(min(32, 129 - len(ids))):
        token = predict(ids, None if mode == "native" else strength)[-1].argmax().item()
        buf = C.create_string_buffer(4096)
        n = lib.piece(token, buf, len(buf))
        if n < 0:
            raise RuntimeError("token too long")
        if not n:
            break
        text.extend(buf.raw[:n])
        ids.append(token)
    print(json.dumps(dict(mode=mode, strength=strength, match_rms=match_rms,
                          text=text.decode(errors="replace"))))


def evaluate(cases, settings=None):
    reference = []
    for mode, strength in settings or [("native", None), ("block", 0.)] + [
        (m, s) for m in ("block", "full") for s in (.001, .01, .05, .1, 1.)
    ] + [(m + "_rms", s) for m in ("block", "full") for s in (.01, .1, 1.)]:
        adapter.mode = mode.removesuffix("_rms")
        adapter.match_rms = mode.endswith("_rms")
        if strength in (None, 0.) and not lib.configure(None if strength is None else visit):
            raise RuntimeError("could not allocate context")
        hits, same, nll, divergence, delta = [], [], [], [], []
        start = time.perf_counter()
        for i, (question, answer) in enumerate(cases):
            prompt = template(question)
            prefix, full = encode(prompt), encode(prompt + answer)
            if full[:len(prefix)] != prefix:
                raise ValueError("answer changes prompt tokenization")
            labels = torch.tensor(full[len(prefix):])
            scores = predict(full[:-1], strength)[len(prefix)-1:].clone()
            if strength is None:
                reference.append(scores)
            base = reference[i]
            delta.append((scores-base).abs().max().item())
            hits.append(torch.equal(scores.argmax(-1), labels))
            same.append(scores[0].argmax().item() == base[0].argmax().item())
            nll.extend(torch.nn.functional.cross_entropy(scores, labels, reduction="none").tolist())
            divergence.append(torch.nn.functional.kl_div(
                scores[0].log_softmax(-1), base[0].softmax(-1), reduction="sum").item())
        print(json.dumps(dict(mode=mode, strength=strength, cases=len(hits), exact_prefix=sum(hits),
              first_token_agreement=sum(same), answer_tokens=len(nll), mean_nll=np.mean(nll),
              first_kl=np.mean(divergence), max_logit_diff=max(delta),
              seconds=time.perf_counter()-start, correct=hits)))
        if strength == 0 and (not all(same) or max(delta) != 0):
            raise RuntimeError("disabled adapter diverged from baseline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--mode", choices=["native", "block", "full"], default="block")
    parser.add_argument("--strength", type=float, default=0.0)
    parser.add_argument("--match-rms", action="store_true")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    if args.checkpoint:
        adapter.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    vocab = lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
                           b".local/runtime/llama-b13810")
    if vocab != 262144:
        raise RuntimeError(f"unexpected vocab: {vocab}")
    try:
        if args.prompt:
            generate(args.prompt, args.mode, args.strength, args.match_rms)
        else:
            evaluate(CASES[:1] if args.smoke else CASES)
    finally:
        lib.shutdown_model()
