"""Serve the calibrated 7.5% candidate using the pinned 16K runtime."""
import argparse
import json
from frontier_run import CANDIDATE,PIN,check
from scale_calibration import setup,load
from blackwell import c,lib,torch,generate,configure


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt")
    mode.add_argument("--serve",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    check(CANDIDATE,PIN[CANDIDATE])
    setup(.5)
    state=torch.load(CANDIDATE,weights_only=True)
    assert state["scale"]==.5 and torch.equal(state["strengths"],c.adapter.site_strengths)
    assert len(c.adapter.reads)==61
    for j,layer in enumerate(c.adapter.reads):
        assert torch.equal(layer.query,state["reads"][f"reads.{j}.query"]*.1)
    if args.verify:
        print(json.dumps(dict(checkpoint=PIN[CANDIDATE],mean=float(state["strengths"].mean()))))
        return
    load()
    try:
        configure("gpu",.15)
        if lib.active_window()!=16384:
            raise RuntimeError("unexpected context")
        if args.serve:
            from local_api import serve
            serve(lambda text,limit:generate(text,"gpu",.15,limit,True),16384)
        elif args.prompt is not None:
            print(json.dumps(generate(args.prompt,"gpu",.15,None)))
        else:
            while True:
                try:
                    prompt=input("Ask Open-Neon (empty to quit)> ")
                except EOFError:
                    break
                if not prompt:
                    break
                print(generate(prompt,"gpu",.15,None)["text"])
    finally:
        lib.shutdown_model()


if __name__=="__main__":
    main()
