"""Run in Kaggle with %run q1_diagnose.py [--model-dir PATH]."""

import argparse
from collections import Counter
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess

INPUT = Path("/kaggle/input")
INDEX = "model.safetensors.index.json"
PREFIX = "model.language_model."
LAYERS = 24
EOS = 248044


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_model(model_dir):
    if model_dir is None:
        candidates = []
        for path in INPUT.rglob("config.json"):
            config = read_json(path)
            if (config.get("model_type") == "qwen3_5"
                    and config.get("text_config", {}).get("hidden_size") == 4096):
                candidates.append(path.parent)
        require(len(candidates) == 1,
                f"Expected one Qwen3.5-9B input, found {candidates}. Set --model-dir explicitly.")
        model_dir = candidates[0]
    root = Path(model_dir).resolve()
    for name in ("config.json", INDEX, "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        require((root / name).is_file(), f"Missing model file: {root / name}")

    config = read_json(root / "config.json")
    text = config.get("text_config", {})
    require(config.get("model_type") == "qwen3_5"
            and "Qwen3_5ForConditionalGeneration" in config.get("architectures", [])
            and text.get("model_type") == "qwen3_5_text"
            and (text.get("num_hidden_layers"), text.get("hidden_size"), text.get("eos_token_id"))
            == (32, 4096, EOS), "Unexpected Qwen3.5-9B checkpoint configuration.")
    pattern = ["linear_attention"] * 3 + ["full_attention"]
    require(text.get("layer_types") == pattern * 8, "Unexpected hybrid attention layout.")

    weights = read_json(root / INDEX)["weight_map"]
    shards = sorted(set(weights.values()))
    require(len(shards) == 4, f"Expected four sharded weight files, got {shards}.")
    for name in shards:
        require(Path(name).name == name and (root / name).is_file(), f"Missing or invalid shard: {name}")
    require(all(PREFIX + name in weights for name in ("embed_tokens.weight", "norm.weight"))
            and all(any(key.startswith(f"{PREFIX}layers.{i}.") for key in weights)
                    for i in range(32)), "Unexpected text checkpoint key hierarchy.")
    return root, text["layer_types"], weights


def diagnose(model_dir):
    print("Python:", platform.python_version())
    packages = ("torch", "transformers", "accelerate", "bitsandbytes",
                "peft", "safetensors", "tokenizers")
    absent = []
    for name in packages:
        try:
            print(f"{name}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"{name}: MISSING")
            absent.append(name)

    root, types, weights = inspect_model(model_dir)
    print("Model directory:", root)
    print("Config exists:", (root / "config.json").is_file())
    print("Shards:", sorted(set(weights.values())))
    print("Layer types (32 / first 24):", dict(Counter(types)), dict(Counter(types[:LAYERS])))

    import torch

    print("CUDA available:", torch.cuda.is_available(), "PyTorch CUDA:", torch.version.cuda)
    print("GPU count:", torch.cuda.device_count())
    require(torch.cuda.is_available(), "Enable a Kaggle GPU accelerator.")
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i), torch.no_grad():
            props = torch.cuda.get_device_properties(i)
            value = torch.ones((16, 16), device=f"cuda:{i}", dtype=torch.float16)
            fp16 = bool(torch.isfinite(value @ value).all())
            capability = torch.cuda.get_device_capability(i)
            print(f"GPU {i}: {props.name}, {props.total_memory / 2**30:.2f} GiB,"
                  f" CC {capability}, FP16 matmul={fp16},"
                  f" native BF16={torch.cuda.is_bf16_supported(including_emulation=False)}")
            require(fp16 and capability >= (6, 0), f"GPU {i} lacks FP16 or NF4 hardware support.")
    require(not absent, f"Missing packages: {absent}. See q1_compatibility.md.")

    import accelerate
    import bitsandbytes as bnb
    import safetensors
    from peft import LoraConfig, inject_adapter_in_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5TextConfig, Qwen3_5TextModel

    # Exercise the actual CUDA backend, including double quantization.
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i), torch.no_grad():
            probe = bnb.nn.Linear4bit(128, 64, bias=False, compute_dtype=torch.float16,
                                      quant_type="nf4", compress_statistics=True).to(f"cuda:{i}")
            inputs = torch.ones((2, 128), dtype=torch.float16, device=f"cuda:{i}")
            output = probe(inputs)
            require(probe.weight.quant_state.quant_type == "nf4"
                    and output.is_cuda and bool(torch.isfinite(output).all()),
                    f"NF4 CUDA probe failed on GPU {i}.")
            print(f"GPU {i}: NF4 CUDA probe passed")
    require(torch.cuda.device_count() == 2
            and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),
            "The Q1 acceptance run requires Kaggle GPU T4 x2.")
    print("Q1_ENV_PASS")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    try:
        diagnose(parser.parse_args().model_dir)
    except Exception as exc:
        raise RuntimeError(f"Q1_ENV_FAIL: {exc}") from exc

