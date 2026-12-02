"""After Q1_ENV_PASS, run %run q1_smoke.py [--model-dir PATH] [--test-csv PATH]."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re

from q1_diagnose import EOS, INPUT, LAYERS, PREFIX, diagnose, inspect_model, read_json, require

READOUT_LAYERS = (8, 16, 24)
FULL_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LINEAR_TARGETS = ("in_proj_qkv", "in_proj_z", "out_proj")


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


def capture_eos(model, inputs, eos_position, torch):
    captured = {}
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
                captured[number] = hidden[:, eos_position, :].float().cpu()
        return hook

    try:
        for i, layer in enumerate(model.layers, start=1):
            handles.append(layer.register_forward_hook(observe(i)))
        with torch.inference_mode():
            result = model(**inputs, use_cache=False, return_dict=True)
            require(result.last_hidden_state.shape == (1, eos_position + 1, 4096)
                    and bool(torch.isfinite(result.last_hidden_state).all())
                    and result.past_key_values is None, "Invalid final hidden state or cache.")
    finally:
        for handle in handles:
            handle.remove()
    require(executed == list(range(1, LAYERS + 1))
            and tuple(captured) == READOUT_LAYERS, f"Unexpected layer execution: {executed}")
    print("EOS hidden shapes:", {k: tuple(v.shape) for k, v in captured.items()})
    return captured


def smoke(args):
    root = diagnose(args.model_dir)
    _, types, weights = inspect_model(root)
    row_id, text = sample_text(args.test_csv)

    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, Qwen3_5TextModel

    device = torch.device(f"cuda:{args.gpu}")
    require(0 <= args.gpu < torch.cuda.device_count(), "Invalid --gpu index.")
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

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    memory("Before load")
    model, info = Qwen3_5TextModel.from_pretrained(
        root, config=text_config, local_files_only=True, use_safetensors=True,
        key_mapping={r"^model\.language_model\.": ""}, device_map={"": args.gpu},
        dtype=torch.float16, attn_implementation="sdpa", quantization_config=quant,
        output_loading_info=True,
    )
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
    print("NF4 LoRA targets:", dict(counts))
    memory("After NF4 load")
    print(f"Load allocation delta: {(torch.cuda.memory_allocated(device) - baseline) / 2**30:.2f} GiB")
    model.eval()
    before = capture_eos(model, inputs, len(ids) - 1, torch)
    memory("After base forward")

    model = inject_adapter_in_model(
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=targets, bias="none"),
        model,
    )
    for name in targets:
        module = model.get_submodule(name)
        require(isinstance(module.get_base_layer(), bnb.nn.Linear4bit)
                and module.lora_A["default"].out_features == 16
                and module.lora_B["default"].in_features == 16,
                f"LoRA rank or 4-bit base mismatch: {name}")
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    expected = {f"{name}.lora_{part}.default.weight" for name in targets for part in ("A", "B")}
    require(trainable == expected, "Trainable parameters differ from the selected LoRA matrices.")
    model.eval()
    after = capture_eos(model, inputs, len(ids) - 1, torch)
    for number in READOUT_LAYERS:
        torch.testing.assert_close(after[number], before[number], rtol=1e-3, atol=1e-3)
    print(f"LoRA rank 16: {len(targets)} modules, {len(trainable)} trainable tensors")
    memory("After LoRA forward")
    print("Q1_SMOKE_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--test-csv")
    parser.add_argument("--gpu", type=int, default=0)
    try:
        smoke(parser.parse_args())
    except Exception as exc:
        raise RuntimeError(f"Q1_SMOKE_FAIL: {exc}") from exc

