import argparse
import json
from pathlib import Path

import torch
from llm_cl.workstation.modelsoup.utils import load_state, save_state, copy_meta, check_compatible, DEFAULT_SFT_PATH


def do_soup(models, out):
    ref = load_state(models[0])
    shapes = {k: tuple(v.shape) for k, v in ref.items()}
    dtypes = {k: v.dtype for k, v in ref.items()}
    acc = {k: v.float() for k, v in ref.items()}
    del ref
    print(f"[1/{len(models)}] {models[0]}")

    for i, p in enumerate(models[1:], start=2):
        st = load_state(p)
        check_compatible(shapes, st, str(p))
        for k, v in st.items():
            acc[k] += v.float()
        del st
        print(f"[{i}/{len(models)}] {p}")

    n = len(models)
    merged = {k: (v / n).to(dtypes[k]) for k, v in acc.items()}
    save_state(merged, out, models[0])




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_arch", default="llama1b")
    ap.add_argument("--model_paths", nargs="+", default=None, type=Path, help="checkpoint directories")
    ap.add_argument("--output_dir", type=Path, required=True)
    args = ap.parse_args()
    
    if DEFAULT_SFT_PATH.get(args.model_arch, None) is not None:
        model_paths = []
        for path in DEFAULT_SFT_PATH.get(args.model_arch, None):
            model_paths.append( path / "checkpoint_final" / "model4inference" )
    else:
        model_paths = args.model_paths
    for p in model_paths:
        if not p.is_dir():
            raise SystemExit(f"not a directory: {p}")

    if len(model_paths) < 2:
        raise SystemExit("need at least 2 checkpoints")
    do_soup(model_paths, args.output_dir)

if __name__ == "__main__":
    main()