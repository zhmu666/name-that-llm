"""Run in Kaggle with %run /kaggle/working/q1_acceptance.py."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from importlib import metadata
import json
from pathlib import Path
import platform
import re
from time import perf_counter

INPUT = Path("/kaggle/input")
INDEX = "model.safetensors.index.json"
PREFIX = "model.language_model."
LAYERS = 24
EOS = 248044
READOUT_LAYERS = (8, 16, 24)
FULL_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LINEAR_TARGETS = ("in_proj_qkv", "in_proj_z", "out_proj")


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


def check_gpu():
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

    import torch

    print("CUDA available:", torch.cuda.is_available(), "PyTorch CUDA:", torch.version.cuda)
    print("GPU count:", torch.cuda.device_count())
    require(torch.cuda.is_available(), "Enable a Kaggle GPU accelerator.")
    require(torch.cuda.device_count() == 2
            and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),
            "The Q1 acceptance run requires Kaggle GPU T4 x2.")
    for i in range(2):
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

    import bitsandbytes as bnb

    # Exercise the actual CUDA backend, including double quantization.
    for i in range(2):
        with torch.cuda.device(i), torch.no_grad():
            probe = bnb.nn.Linear4bit(128, 64, bias=False, compute_dtype=torch.float16,
                                      quant_type="nf4", compress_statistics=True).to(f"cuda:{i}")
            inputs = torch.ones((2, 128), dtype=torch.float16, device=f"cuda:{i}")
            output = probe(inputs)
            require(probe.weight.quant_state.quant_type == "nf4"
                    and output.is_cuda and bool(torch.isfinite(output).all()),
                    f"NF4 CUDA probe failed on GPU {i}.")
            print(f"GPU {i}: NF4 CUDA probe passed")


def sample_text(test_csv):
    if test_csv is None:
        candidates = sorted(path for path in INPUT.rglob("test.csv")
                            if "name-that-llm" in path.parts
                            and (path.parent / "train.csv").is_file())
        require(len(candidates) == 1, f"Set --test-csv to the competition test.csv. Found {candidates}.")
        test_csv = candidates[0]
    with Path(test_csv).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        require({"id", "text"}.issubset(rows.fieldnames or []), "Expected id and text columns.")
        row = next((row for row in rows if (row["text"] or "").strip()), None)
    require(row is not None, f"No nonempty text in {test_csv}.")
    return row["id"], row["text"]


def capture_eos(model, inputs, eos_position, torch, label):
    shapes = {}
    executed = []
    handles = []

    def observe(number):
        def hook(module, args, output):
            executed.append(number)
            if number in READOUT_LAYERS:
                hidden = output[0] if isinstance(output, tuple) else output
                require(hidden.shape == (1, eos_position + 1, 4096)
                        and bool(torch.isfinite(hidden).all()),
                        f"Invalid layer {number} hidden state.")
                shapes[number] = tuple(hidden[:, eos_position, :].shape)
        return hook

    try:
        for i, layer in enumerate(model.layers, start=1):
            handles.append(layer.register_forward_hook(observe(i)))
        with torch.inference_mode():
            device = inputs["input_ids"].device
            torch.cuda.synchronize(device)
            started = perf_counter()
            result = model(**inputs, use_cache=False, return_dict=True)
            torch.cuda.synchronize(device)
            print(f"{label} forward (including layer hooks): {perf_counter() - started:.2f} s")
            require(result.last_hidden_state.shape == (1, eos_position + 1, 4096)
                    and bool(torch.isfinite(result.last_hidden_state).all())
                    and result.past_key_values is None, "Invalid final hidden state or cache.")
    finally:
        for handle in handles:
            handle.remove()
    require(executed == list(range(1, LAYERS + 1))
            and tuple(shapes) == READOUT_LAYERS, f"Unexpected layer execution: {executed}")
    print("EOS hidden shapes:", shapes)


@contextmanager
def check(name, fix):
    try:
        yield
    except Exception as exc:
        print(f"{name}: FAIL ({type(exc).__name__}: {exc})")
        print(f"Next step: {fix}")
        raise
    print(f"{name}: PASS")


def run(args):
    with check("GPU",
               "Select GPU T4 x2. For import or NF4 kernel errors, check the installed CUDA wheel and q1_compatibility.md."):
        check_gpu()

    with check("MODEL",
               "Check --model-dir and the four mounted shards. For import errors see q1_compatibility.md. For OOM restart the session or use --gpu 1."):
        root, types, weights = inspect_model(args.model_dir)
        print("Model directory:", root)
        import bitsandbytes as bnb
        import torch
        from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, Qwen3_5TextModel

        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)

        def memory(stage):
            torch.cuda.synchronize(device)
            free, total = torch.cuda.mem_get_info(device)
            gib = 2**30
            print(f"{stage}: allocated={torch.cuda.memory_allocated(device) / gib:.2f} GiB,"
                  f" reserved={torch.cuda.memory_reserved(device) / gib:.2f} GiB,"
                  f" peak allocated={torch.cuda.max_memory_allocated(device) / gib:.2f} GiB,"
                  f" device free/total={free / gib:.2f}/{total / gib:.2f} GiB")

        text_config = AutoConfig.from_pretrained(root, local_files_only=True).text_config
        text_config.num_hidden_layers = LAYERS
        text_config.layer_types = types[:LAYERS]
        text_config.use_cache = False
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        memory("Before load")
        started = perf_counter()
        model, info = Qwen3_5TextModel.from_pretrained(
            root, config=text_config, local_files_only=True, use_safetensors=True,
            key_mapping={r"^model\.language_model\.": ""}, device_map={"": args.gpu},
            dtype=torch.float16, attn_implementation="sdpa", quantization_config=quant,
            output_loading_info=True,
        )
        torch.cuda.synchronize(device)
        print(f"Model load: {perf_counter() - started:.2f} s")
        for field in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
            require(not info.get(field), f"Checkpoint load {field}: {info.get(field)}")
        excluded = re.compile(r"^(?:(?:model\.language_model\.)?layers\.(?:2[4-9]|3[01])\.|model\.visual\.|lm_head\.|mtp\.)")
        unexpected = sorted(key for key in info.get("unexpected_keys", []) if not excluded.match(key))
        require(not unexpected, f"Unexpected checkpoint keys: {unexpected}")
        params = dict(model.named_parameters())
        require(all(PREFIX + name in weights for name in params),
                "At least one live parameter has no corresponding indexed checkpoint key.")
        require(all(p.device == device for p in params.values()), "Model is not fully on the selected GPU.")
        require(len(model.layers) == LAYERS and model.config.layer_types == types[:LAYERS]
                and not hasattr(model, "visual") and not hasattr(model, "lm_head"),
                "Unexpected text backbone structure.")

        targets = []
        counts = Counter()
        for i, kind in enumerate(types[:LAYERS]):
            block, leaves = (("self_attn", FULL_TARGETS) if kind == "full_attention"
                             else ("linear_attn", LINEAR_TARGETS))
            for leaf in leaves:
                name = f"layers.{i}.{block}.{leaf}"
                module = model.get_submodule(name)
                require(isinstance(module, bnb.nn.Linear4bit)
                        and module.weight.quant_state is not None
                        and module.weight.quant_state.quant_type == "nf4"
                        and module.weight.quant_state.nested,
                        f"Expected double-quantized NF4 weights: {name}")
                targets.append(name)
                counts[kind] += 1
        print(f"Loaded layers: {len(model.layers)} on {device}")
        print("NF4 LoRA targets:", dict(counts))
        memory("After NF4 load")
        print(f"Load allocation delta: {(torch.cuda.memory_allocated(device) - baseline) / 2**30:.2f} GiB")

    with check("HIDDEN_STATES",
               "Check the official --test-csv and the tokenizer from the mounted model. For non-finite output verify that the NF4 FP16 run uses the expected checkpoint."):
        row_id, text = sample_text(args.test_csv)
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        tokenizer_eos = read_json(root / "tokenizer_config.json")["eos_token"]
        require(tokenizer.eos_token == tokenizer_eos
                and tokenizer.eos_token_id == tokenizer.convert_tokens_to_ids(tokenizer_eos)
                and tokenizer.eos_token_id in (248044, 248046)
                and tokenizer.convert_tokens_to_ids("<|im_end|>") == 248046
                and tokenizer.convert_tokens_to_ids("<|endoftext|>") == EOS
                and text_config.eos_token_id == EOS,
                f"Unexpected EOS metadata: tokenizer={tokenizer.eos_token_id}, config={text_config.eos_token_id}")
        print(f"Tokenizer EOS: {tokenizer.eos_token!r} ({tokenizer.eos_token_id}), readout EOS: {EOS}")
        ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=127)["input_ids"]
        require(bool(ids) and all(0 <= token < text_config.vocab_size for token in ids),
                "The sample has no usable tokens or contains out-of-range IDs.")
        ids.append(EOS)
        inputs = {"input_ids": torch.tensor([ids], device=device),
                  "attention_mask": torch.ones((1, len(ids)), device=device, dtype=torch.long)}
        print(f"Official preview id={row_id}, tokens={len(ids)}, EOS={EOS} at position {len(ids) - 1}")

        model.eval()
        capture_eos(model, inputs, len(ids) - 1, torch, "base")
        memory("After base forward")

    with check("LORA",
               "Check the reported target module and PEFT compatibility in q1_compatibility.md."):
        from peft import LoraConfig, inject_adapter_in_model

        model = inject_adapter_in_model(
            LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, bias="none"),
            model,
        )
        for name in targets:
            module = model.get_submodule(name)
            require(isinstance(module.get_base_layer(), bnb.nn.Linear4bit)
                    and module.lora_A["default"].out_features == 16
                    and module.lora_alpha["default"] == 32
                    and module.lora_dropout["default"].p == 0.05
                    and module.lora_B["default"].in_features == 16,
                    f"LoRA configuration or 4-bit base mismatch: {name}")
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        expected = {f"{name}.lora_{part}.default.weight" for name in targets for part in ("A", "B")}
        require(trainable == expected, "Trainable parameters differ from the selected LoRA matrices.")
        print(f"LoRA rank 16, alpha 32, dropout 0.05: {len(targets)} modules, {len(trainable)} trainable tensors")
        model.eval()
        capture_eos(model, inputs, len(ids) - 1, torch, "LoRA")
        memory("After LoRA forward")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Directory containing config.json and weight shards")
    parser.add_argument("--test-csv", help="Path to the official competition test.csv")
    parser.add_argument("--gpu", type=int, choices=(0, 1), default=0, help="GPU for model placement")
    args = parser.parse_args()
    try:
        run(args)
    except Exception:
        print("Q1_ACCEPTANCE_FAIL", flush=True)
        return 1
    print("Q1_ACCEPTANCE_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
