import json
from pathlib import Path
import shutil
from safetensors.torch import load_file, save_file

META_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
DEFAULT_BASE_PATH = {
    "llama1b": "meta-llama/Llama-3.2-1B",
    "llama3b": "meta-llama/Llama-3.2-3B",
    "qwen1.7b": "Qwen/Qwen3-1.7B-Base",
    "qwen4b": "Qwen/Qwen3-4B-Base",
}

DEFAULT_SFT_PATH = {
    "llama1b": [
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama1b_code_2026-11-08_17-55-05"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama1b_function_call_2026-11-08_17-55-05"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama1b_math_2026-11-08_17-54-30"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama1b_safety_2026-11-10_21-40-31"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama1b_translation_2026-11-08_17-55-00"),
    ],
    "llama3b": [
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama3b_code_2026-11-08_21-55-12"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama3b_function_call_2026-11-08_21-55-13"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama3b_math_2026-11-08_21-54-43"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama3b_safety_2026-11-10_21-41-35"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/llama3b_translation_2026-11-08_21-55-13"),
    ],
    "qwen1.7b": [
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen1.7b_code_2026-11-08_22-07-46"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen1.7b_function_call_2026-11-08_22-07-17"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen1.7b_math_2026-11-08_22-07-17"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen1.7b_safety_2026-11-10_21-39-01"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen1.7b_translation_2026-11-08_22-07-17"),
    ],
    "qwen4b": [
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen4b_code_2026-11-08_22-12-48"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen4b_function_call_2026-11-08_22-12-48"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen4b_math_2026-11-08_22-12-49"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen4b_safety_2026-11-10_21-41-33"),
        Path("/scratch/pawsey1015/pmi/llm_cl/output/sft/qwen4b_translation_2026-11-08_22-12-48"),
    ]
}


def save_state(state: dict, out_dir: Path, ref_dir: Path):
    copy_meta(ref_dir, out_dir)
    state = {k: v.contiguous() for k, v in state.items()}
    save_file(state, str(Path(out_dir) / "model.safetensors"))
    print(f"written {Path(out_dir)/'model.safetensors'} ({len(state)} tensors)")


def load_state(ckpt_dir: Path) -> dict:
    """Load one checkpoint (single-file or sharded) as CPU tensors."""
    ckpt_dir = Path(ckpt_dir)

    idx = ckpt_dir / "model.safetensors.index.json"
    if idx.is_file():
        weight_map = json.loads(idx.read_text())["weight_map"]
        state = {}
        for shard in sorted(set(weight_map.values())):
            state.update(load_file(str(ckpt_dir / shard), device="cpu"))
        return state

    single = ckpt_dir / "model.safetensors"
    if single.is_file():
        return load_file(str(single), device="cpu")

    raise SystemExit(f"{ckpt_dir}: no model.safetensors[.index.json] found")


def copy_meta(src_dir: Path, out_dir: Path):
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in META_FILES:
        f = src_dir / name
        if f.is_file():
            shutil.copy2(f, out_dir / name)


def check_compatible(shapes: dict, state: dict, label: str):
    if set(shapes) != set(state):
        missing = sorted(set(shapes) - set(state))[:5]
        extra = sorted(set(state) - set(shapes))[:5]
        raise SystemExit(f"{label}: key mismatch. missing={missing} extra={extra}")
    for k, v in state.items():
        if tuple(v.shape) != shapes[k]:
            raise SystemExit(f"{label}: shape mismatch at {k}: "
                             f"{shapes[k]} vs {tuple(v.shape)}")
        if not v.is_floating_point():
            raise SystemExit(f"{label}: non-float tensor {k} ({v.dtype})")


