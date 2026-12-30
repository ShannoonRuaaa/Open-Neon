"""Cached Gemma decoding with Open-Neon full-history CUDA reads."""
import argparse
import ctypes as C
import json
import time
from pathlib import Path

import torch
import numpy as np
import compare as c
from train import FRESH

root = Path(".local/experiment/progress01")
lib = c.lib
lib.gpu_setup.restype = lib.configure_gpu.restype = C.c_bool
lib.next_id.restype = lib.prefill.restype = c.fp
lib.enable_long_context.restype = None
capacity = 512


def load_adaptive(supervised=False):
    path = "answer15/supervised.pt" if supervised else "adaptive15/adaptive.pt"
    state = torch.load(root.parent/path,map_location="cpu",weights_only=True)
    if supervised and state.get("objective") != "answer_ce":
        raise ValueError("expected supervised answer checkpoint")
    gates = state["strengths"].float().contiguous()
    if (state["trained"] != 20000 or gates.shape != (60,) or not gates.isfinite().all()
            or gates.min() < 0 or gates.max() > 1 or abs(float(gates.mean())-.15) > 1e-6):
        raise ValueError("invalid Adaptive 15% checkpoint")
    c.adapter.load_state_dict(state["reads"])
    c.adapter.site_strengths = gates


def configure(mode, strength, check_only=False):
    if mode == "gpu":
        q = torch.stack([r.query * r.key_norm.weight for r in c.adapter.reads]).detach().contiguous()
        bias, gain = torch.zeros(61,61), torch.ones(61)
        if c.adapter.prior is not None:
            bias = c.adapter.prior.clamp_min(1e-30).log()
            gain = c.adapter.prior.sum(1)
        if not lib.gpu_setup(q.numpy().ctypes.data_as(c.fp), C.c_float(strength),
                             bias.numpy().ctypes.data_as(c.fp), gain.numpy().ctypes.data_as(c.fp)):
            raise RuntimeError("SM120 setup failed")
        if c.adapter.site_strengths is not None:
            gates = c.adapter.site_strengths
            lib.gpu_adaptive.restype = C.c_bool
            if not lib.gpu_adaptive(gates.numpy().ctypes.data_as(c.fp), gates.numel()):
                raise RuntimeError("invalid CUDA strengths")
        if check_only:
            return
        result = lib.configure_gpu()
    else:
        result = lib.configure(c.visit if mode == "cpu" else None)
    if not result:
        raise RuntimeError("context allocation failed")


def run(ids, mode, s, append=False):
    if mode == "cpu":
        c.adapter.begin(s)
    p = lib.next_id(ids[0]) if append else lib.forward_ids((C.c_int*len(ids))(*ids),len(ids))
    if not p or c.errors or (mode == "cpu" and c.adapter.step != 60):
        raise RuntimeError(c.errors or "incomplete forward")
    return torch.from_numpy(np.ctypeslib.as_array(p, shape=(len(ids), c.vocab)))


def generate(prompt, mode, s, limit=None, formatted=False):
    text = prompt if formatted else c.template(prompt)
    ids = (C.c_int * capacity)()
    count = lib.encode(text.encode(), ids, capacity)
    if not 0 < count < capacity:
        raise ValueError("prompt exceeds context")
    start = time.perf_counter()
    if mode == "cpu":
        scores = run(ids[:count], mode, s)
    else:
        ptr = lib.prefill(ids, count)
        if not ptr:
            raise RuntimeError("prefill failed")
        scores = torch.from_numpy(np.ctypeslib.as_array(ptr, shape=(1,c.vocab)))
    prefill = time.perf_counter()-start
    out, pieces = [], bytearray()
    start = time.perf_counter()
    available = capacity-count
    for i in range(available if limit is None else min(limit,available)):
        if i:
            scores = run([out[-1]], mode, s, True)
        token = int(scores[-1].argmax())
        buf = C.create_string_buffer(4096)
        n = lib.piece(token, buf, len(buf))
        if n < 0:
            raise ValueError("piece overflow")
        if not n:
            break
        out.append(token)
        pieces.extend(buf.raw[:n])
    elapsed = time.perf_counter()-start
    return dict(text=pieces.decode(errors="replace"), tokens=len(out), prompt_tokens=count,
                finish_reason="stop" if n == 0 else "length", prefill=round(prefill,5),
                decode_steps=i, seconds=elapsed, tps=i/elapsed)


@torch.no_grad()
def check_reads(s):
    configure("gpu",s,True)
    x,y,_ = torch.load(root/"trace1568.pt", weights_only=True)
    x,y = x.contiguous(),y.contiguous()
    actual = y.clone()
    lib.check_reads.restype = C.c_bool
    if not lib.check_reads(x.numpy().ctypes.data_as(c.fp),actual.numpy().ctypes.data_as(c.fp),x.shape[1]):
        raise RuntimeError("kernel test failed")
    a = c.adapter
    a.begin(s)
    a("inp_scaled",x[0:1])
    for i in range(60):
        a(("ffn_post_norm-" if i%2 else "attn_post_norm-")+str(i//2),x[i+1:i+2])
        a(("l_out-" if i%2 else "attn_out-")+str(i//2),y[i:i+1])
    delta = (actual-y).abs()
    print(json.dumps(dict(elements=delta.numel(),max_abs=delta.max().item(),
                          relative_l2=(delta.norm()/y.norm()).item())))
    torch.testing.assert_close(actual,y,atol=1e-5,rtol=1e-5)


def bench(s):
    inputs = []
    for question, answer in c.CASES + FRESH:
        prefix = c.encode(c.template(question))
        seq = c.encode(c.template(question)+answer)
        if seq[:len(prefix)] != prefix:
            raise ValueError("bad token boundary")
        inputs.append((seq[:-1], torch.tensor(seq[len(prefix):])))
    cpu = []
    for mode in ("native", "cpu", "gpu"):
        configure(mode,s)
        correct = agreed = 0
        worst = 0.
        losses = []
        for j,(ids, target) in enumerate(inputs):
            score = run(ids,mode,s)[-len(target):].clone()
            if not torch.isfinite(score).all():
                raise RuntimeError("nonfinite logits")
            correct += int(torch.equal(score.argmax(-1),target))
            losses.extend(torch.nn.functional.cross_entropy(score,target,reduction="none").tolist())
            if mode == "cpu":
                cpu.append(score)
            if mode == "gpu":
                agreed += int((score.argmax(-1)==cpu[j].argmax(-1)).sum())
                worst = max(worst,float((score-cpu[j]).abs().max()))
        print(json.dumps(dict(mode=mode, strength=s, correct=correct, nll=np.mean(losses),
                              token_count=len(losses), agreed=agreed if mode=="gpu" else None,
                              max_gpu_cpu_delta=worst if mode=="gpu" else None)))
        for prompt in ("In one short sentence, why does ice float on water?",
                       "List the first five square numbers with a brief explanation.",
                       "Describe the path of a drop of rain in two sentences."):
            print(json.dumps(dict(mode=mode, prompt=prompt, **generate(prompt,mode,s,32))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, default=root.parent/"progress02/stage2.pt")
    weights.add_argument("--adaptive", action="store_true")
    weights.add_argument("--supervised", action="store_true")
    parser.add_argument("--strength", type=float, default=.15)
    parser.add_argument("--prompt")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--check-reads", action="store_true")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--prior", type=Path, default=root/"prior.pt")
    calibration.add_argument("--plain", dest="prior", action="store_const", const=None,
                             help="Disable the calibrated layer scales")
    parser.add_argument("--query-scale", type=float)
    parser.add_argument("--limit", type=int, help="optional response cap, default uses remaining context")
    parser.add_argument("--compact-window", type=int, choices=[4096,8192,16384])
    parser.add_argument("--long-context", action="store_true")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.query_scale is None:
        args.query_scale = .1 if args.prior else 1.
    if args.compact_window:
        capacity = args.compact_window
        lib.configure_window.argtypes = [C.c_int, C.c_bool]
        lib.configure_window.restype = C.c_bool
        if not lib.configure_window(capacity,True):
            parser.error("could not configure sliding window")
    elif args.long_context:
        capacity = 4096
        lib.enable_long_context()
    if not 0 <= args.strength <= 1 or (args.limit is not None and not 1 <= args.limit <= capacity) or not 0 <= args.query_scale <= 1:
        parser.error("invalid strength or limit")
    c.adapter.mode = "full"
    if args.adaptive or args.supervised:
        if args.strength != .15 or args.prior != root/"prior.pt" or args.query_scale != .1:
            parser.error("Adaptive 15% requires the original prior and calibrated query scale")
        load_adaptive(args.supervised)
    else:
        c.adapter.load_state_dict(torch.load(args.checkpoint,weights_only=True))
    if args.prior:
        c.adapter.prior = torch.load(args.prior, weights_only=True)
        if c.adapter.prior.shape != (61,61) or c.adapter.prior.dtype != torch.float32:
            raise ValueError("invalid scale prior")
        c.adapter.prior = c.adapter.prior.contiguous()
    with torch.no_grad():
        for read in c.adapter.reads:
            read.query.mul_(args.query_scale)
    if args.check_reads:
        check_reads(args.strength)
        raise SystemExit(0)
    c.vocab = lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
                             b".local/runtime/llama-b13810")
    if c.vocab != 262144:
        raise RuntimeError("wrong model")
    try:
        if args.bench:
            bench(args.strength)
        else:
            configure("gpu",args.strength)
            if args.compact_window and lib.active_window()!=capacity:
                raise RuntimeError("unexpected active context size")
            if args.serve:
                from local_api import serve
                serve(lambda text, limit: generate(text, "gpu", args.strength, limit, True), capacity)
            elif args.prompt:
                print(json.dumps(generate(args.prompt,"gpu",args.strength,args.limit)))
            else:
                while True:
                    try:
                        prompt = input("Ask Gemma (empty to quit)> ")
                    except EOFError:
                        break
                    if not prompt:
                        break
                    print(generate(prompt,"gpu",args.strength,args.limit)["text"])
    finally:
        lib.shutdown_model()
