"""Locked arithmetic and string controls for the scale-aware adapter."""
import json
import random
import torch
import compare as c
from blackwell import run, configure, root, lib
from train import FRESH

def holdout():
    rng = random.Random(2847)
    cases = []
    for i in range(12):
        a,b = rng.randrange(111,992), rng.randrange(13,99)
        cases.append((f"Return only the digits for {a} times {b}, without commas.", str(a*b)))
        cases.append((f"What is {a} modulo {b}? Digits only.", str(a%b)))
        word = ''.join(rng.sample("abcdefghijkmnpqrstuvwxyz", 7))
        cases.append((f"Reverse this string. Return the reversed string only: {word}", word[::-1]))
        nums = rng.sample(range(10,99),4)
        cases.append((f"Return the second smallest number in {nums}. Digits only.", str(sorted(nums)[1])))
    return cases


def evaluate():
    state = torch.load(root/"stage3.pt",weights_only=True)
    prior = torch.load(root/"prior.pt",weights_only=True)
    inputs = []
    for question, answer in c.CASES+FRESH+holdout():
        prefix = c.encode(c.template(question))
        seq = c.encode(c.template(question)+answer)
        if seq[:len(prefix)] != prefix:
            raise ValueError("bad token boundary")
        inputs.append((seq[:-1], torch.tensor(seq[len(prefix):])))
    native = []
    for s, scaled, temp in [(0,False,1.),(.05,False,1.),(.05,False,.1),(.05,True,1.),
                            (.003,True,.1),(.01,True,.1),(.05,True,.1)]:
        c.adapter.load_state_dict(state)
        c.adapter.prior = prior if scaled else None
        with torch.no_grad():
            for r in c.adapter.reads:
                r.query.mul_(temp)
        mode = "gpu" if s else "native"
        configure(mode,s)
        correct, agreement, nll = [], [], []
        for i,(ids, target) in enumerate(inputs):
            logits = run(ids,mode,s)[-len(target):]
            if not torch.isfinite(logits).all():
                raise RuntimeError("invalid score")
            predictions = logits.argmax(-1)
            if not s:
                native.append(predictions)
            correct.append(torch.equal(predictions,target))
            agreement.append(torch.equal(predictions,native[i]))
            nll.append(torch.nn.functional.cross_entropy(logits,target).item())
        print(json.dumps(dict(strength=s, prior=scaled, query_scale=temp,
                              original=sum(correct[:36]), heldout=sum(correct[36:]),
                              heldout_agreed=sum(agreement[36:]), heldout_mean_nll=sum(nll[36:])/48,
                              heldout_by_task=[sum(correct[36+i::4]) for i in range(4)],
                              correct=correct)))


if __name__ == "__main__":
    c.vocab = lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
                             b".local/runtime/llama-b13810")
    if c.vocab != 262144:
        raise RuntimeError("model load failed")
    try:
        evaluate()
    finally:
        lib.shutdown_model()
