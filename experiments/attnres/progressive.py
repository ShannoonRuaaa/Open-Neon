"""Collect frozen Gemma traces for progressive residual distillation."""
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
import compare as c
from train import TRAIN, VALID, FRESH, Recorder

ROOT = Path(".local/experiment")
OUT = ROOT / "progress01"
DATA = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"


def collect():
    data = (ROOT / "dolly.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA:
        raise RuntimeError("Unexpected Dolly data")
    rows = list(enumerate(map(json.loads, data.splitlines())))
    random.Random(740).shuffle(rows)
    seen = {s.lower().strip() for s in TRAIN + VALID + [q for q, _ in c.CASES + FRESH]}
    examples = []
    for i, row in rows:
        text = row["instruction"].strip()
        if row["context"].strip() or text.lower() in seen or not 16 <= len(text) <= 175:
            continue
        seen.add(text.lower())
        try:
            tokens = c.encode(c.template(text))
        except ValueError:
            continue
        if len(tokens) <= 56:
            examples.append((i, tokens))
        if len(examples) == 1600:
            break
    if len(examples) != 1600:
        raise ValueError("Not enough examples")
    OUT.mkdir(exist_ok=True)
    c.adapter = Recorder("full")
    if not c.lib.configure(c.visit):
        raise RuntimeError("context failed")
    for offset in range(0, len(examples), 32):
        batch = examples[offset:offset+32]
        path = OUT / f"trace{offset:04d}.pt"
        if path.exists():
            continue
        xs, ys = [], []
        for i, ids in batch:
            c.predict(ids, 0.)
            xs.append(torch.stack(c.adapter.history)[:, [2, 5]])
            ys.append(torch.stack(c.adapter.targets)[:, [2, 5]])
        torch.save((torch.cat(xs, 1), torch.cat(ys, 1), [i for i, _ in batch]), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(json.dumps(dict(collected=offset+32)))


def replay(model, x, y, strength, optimizer=None):
    # Recover frozen scalar multipliers from the native teacher traces.
    z = torch.cat([x[:1], y[:-1]]) + x[1:]
    scales = (z*y).sum(-1) / z.square().sum(-1).clamp_min(1e-12)
    if (scales.std(1) > 1e-4).any():
        raise RuntimeError("non-scalar teacher update")
    stream = x[0]
    errors = []
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    for i in range(1, 61):
        native = (stream + x[i]) * scales[i-1].mean()
        layer = model.reads[i]
        values = x[:i+1]
        if model.prior is None:
            read = layer(list(values.unsqueeze(1)))[0]
        else:
            # The 5% preset scales queries on load. Save raw queries for that same loader.
            coeff = model.prior[i,:i+1]
            keys = layer.key_norm(values)
            logits = torch.einsum("d,ntd->nt", layer.query * .1, keys)
            weights = (logits + coeff.log()[:,None]).softmax(0) * coeff.sum()
            read = torch.einsum("nt,ntd->td", weights, values)
        mixed = native.lerp(read, strength)
        loss = ((mixed-y[i-1]).square().sum(-1) /
                y[i-1].square().sum(-1).clamp_min(1e-12)).mean()
        if optimizer:
            (loss / strength**2).backward()
        errors.append(loss.detach())
        stream = mixed.detach()
    if optimizer:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
    return torch.stack(errors).mean().item()


def calibrate():
    # Fit Gemma's scalar applied after each addition using training data alone.
    x,y,_ = torch.load(OUT / "trace0000.pt", weights_only=True)
    z = torch.cat([x[:1],y[:-1]]) + x[1:]
    scales = ((z*y).sum(-1)/z.square().sum(-1)).median(1).values
    if not (scales > 0).all() or ((z*scales[:,None,None]-y).norm(dim=-1) /
                                 y.norm(dim=-1)).max() > 1e-5:
        raise RuntimeError("inconsistent layer scales")
    prior = torch.zeros(61,61)
    prior[0,0] = 1
    for i, scale in enumerate(scales,1):
        prior[i,:i] = prior[i-1,:i]*scale
        prior[i,i] = scale
    torch.save(prior, OUT/"prior.pt")


def fit(calibrated=False, higher=False):
    import copy
    model = c.GemmaResiduals("full").requires_grad_(False)
    output = OUT
    schedule = [(.003,.00012), (.01,.00008), (.05,.00005)]
    if calibrated or higher:
        output = ROOT / ("progress03" if higher else "progress02")
        for name, digest in {
            "stage3.pt": "936373887f82ec41d39f320c1468fb966b4a4b412a4c54d091f922116c908bb6",
            "prior.pt": "7ec401e83a928790626ad14b7382db5f6b71f2df5657145aebfb5a42bd25f0da",
        }.items():
            if hashlib.sha256((OUT/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"baseline mismatch: {name}")
        source = OUT/"stage3.pt"
        schedule = [(.10,.0003),(.15,.0002),(.20,.0001)]
        if higher:
            source = ROOT/"progress02/stage2.pt"
            if hashlib.sha256(source.read_bytes()).hexdigest() != "5ce19d9a94f767efdef0bbce47f65f172c9bade1d793c803a39bab6625edf34d":
                raise RuntimeError("15% baseline mismatch")
            schedule = [(.25,.00012),(.30,.00008),(.40,.00005)]
        output.mkdir()
        model.load_state_dict(torch.load(source, weights_only=True))
        model.prior = torch.load(OUT/"prior.pt", weights_only=True)
    else:
        model.load_state_dict(torch.load(ROOT/"fit01/queries.pt", weights_only=True))
    params = [r.query.requires_grad_(True) for r in list(model.reads)[1:]]
    def batch(offset):
        return torch.load(OUT / f"trace{offset:04d}.pt", weights_only=True)
    if len({i for n in range(0,1600,32) for i in batch(n)[2]}) != 1600:
        raise RuntimeError("duplicate prompts")
    valid = [batch(n)[:2] for n in (1536, 1568)]
    @torch.no_grad()
    def validate(s):
        return sum(replay(model, a, b, s) for a,b in valid)/len(valid)
    for stage, (s, lr) in enumerate(schedule,1):
        optim = torch.optim.Adam(params, lr=lr)
        start = best = validate(s)
        state = copy.deepcopy(model.state_dict())
        for step,n in enumerate(torch.randperm(48).tolist(),1):
            x,y,_ = batch(32*n)
            # Draw one of the two recorded positions from each prompt.
            ids = torch.arange(32)*2 + torch.randint(2,(32,))
            replay(model, x[:,ids], y[:,ids], s, optim)
            if step % 12 == 0:
                score = validate(s)
                if score < best:
                    state, best = copy.deepcopy(model.state_dict()), score
                print(json.dumps(dict(stage=stage, strength=s, step=step,
                                      start=start, validation=score, best=best)))
        model.load_state_dict(state)
        torch.save(state, output / f"stage{stage}.pt")


def test():
    settings = [("native",None),("full",0.),("full",.003),("full",.01),("full",.05)]
    for stage in range(4):
        path = OUT/f"stage{stage}.pt" if stage else ROOT/"fit01/queries.pt"
        c.adapter.load_state_dict(torch.load(path, weights_only=True))
        print(json.dumps(dict(stage=stage)))
        c.evaluate(c.CASES+FRESH,settings)


if __name__ == "__main__":
    torch.manual_seed(740)
    if "calibrate" in sys.argv:
        calibrate()
        sys.exit(0)
    if any(arg in sys.argv for arg in ("fit", "continue-fit", "higher-fit")):
        fit("continue-fit" in sys.argv, "higher-fit" in sys.argv)
        sys.exit(0)
    c.vocab = c.lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
                               b".local/runtime/llama-b13810")
    if c.vocab != 262144:
        raise RuntimeError("unexpected model")
    try:
        if "test" in sys.argv:
            test()
        else:
            collect()
    finally:
        c.lib.shutdown_model()
