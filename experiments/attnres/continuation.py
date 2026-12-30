"""Compare fresh calibrated stages with both baselines and strength-only controls."""
import json
import random
import statistics

import torch
import compare as c
from blackwell import run, generate, configure, root, lib
from controls import holdout
from train import FRESH


def fresh():
    """Greedy, whole-answer scoring. No teacher forcing on these inputs."""
    rng = random.Random(57193)
    cases = []
    for _ in range(10):
        a,b,d = rng.randrange(11,80),rng.randrange(9,47),rng.randrange(2,8)
        cases.append((f"Compute ({a} + {b}) * {d}. Return digits only.", str((a+b)*d)))
        nums = rng.sample(range(10,99),5)
        cases.append((f"What is the median of {nums}? Return digits only.", str(sorted(nums)[2])))
        word = "".join(rng.sample("abcdefgijklmnpqrstuvwxy",9))
        cases.append((f"Evaluate this Python expression: '{word}'[1:7:2]. Reply with the result only, without quotes.",word[1:7:2]))
        h,m,elapsed = rng.randrange(24),rng.randrange(60),rng.randrange(35,210)
        total = (60*h+m+elapsed) % 1440
        cases.append((f"Add {elapsed} minutes to {h:02d}:{m:02d}. Reply only with the time in 24-hour HH:MM format.",f"{total//60:02d}:{total%60:02d}"))
    assert len(set(q for q,_ in cases)) == 40
    return cases


def evaluate():
    new = root.parent/"progress02"
    prior = torch.load(root/"prior.pt",weights_only=True)
    old = torch.load(root/"stage3.pt",weights_only=True)
    inputs = []
    for question, answer in c.CASES + FRESH + holdout():
        prefix = c.encode(c.template(question))
        seq = c.encode(c.template(question)+answer)
        if seq[:len(prefix)] != prefix:
            raise ValueError("tokenization mismatch")
        inputs.append((seq[:-1], torch.tensor(seq[len(prefix):])))
    variants = [("gemma",0,0), ("baseline",.05,0)]
    for i,s in enumerate([.1,.15,.2],1):
        variants.extend([("strength_only",s,0),("trained",s,i)])
    for name,s,i in variants:
        mode = "gpu" if s else "native"
        state = torch.load(new/f"stage{i}.pt",weights_only=True) if i else old
        c.adapter.load_state_dict(state)
        c.adapter.prior = prior
        with torch.no_grad():
            for read in c.adapter.reads:
                read.query.mul_(.1)
        configure(mode,s)
        hits, losses = [], []
        for ids,labels in inputs:
            logits = run(ids,mode,s)[-len(labels):]
            if not torch.isfinite(logits).all():
                raise RuntimeError("nonfinite logits")
            hits.append(torch.equal(logits.argmax(-1),labels))
            losses.extend(torch.nn.functional.cross_entropy(logits,labels,reduction="none").tolist())
        answers = [generate(q,mode,s,limit=16)["text"].strip() for q,_ in fresh()]
        correct = [a==expected for a,(_,expected) in zip(answers,fresh())]
        samples = [generate(q,mode,s,limit=48) for q in (
            "In one short sentence, why does ice float on water?",
            "Explain why the Moon appears to change shape in one sentence.",
            "Describe the path of a drop of rain in two sentences.")]
        print(json.dumps(dict(name=name,strength=s,stage=i,original=sum(hits[:36]),
            additional=sum(hits[36:]),prefix84=sum(hits),token_nll=statistics.mean(losses),
            exact40=sum(correct),by_task=[sum(correct[k::4]) for k in range(4)],
            median_tps=statistics.median(x["tps"] for x in samples),
            prefix_hits=hits,answers=answers,exact_hits=correct,samples=samples)))


if __name__ == "__main__":
    c.vocab = lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
                             b".local/runtime/llama-b13810")
    if c.vocab != 262144:
        raise RuntimeError("unexpected checkpoint")
    try:
        evaluate()
    finally:
        lib.shutdown_model()
