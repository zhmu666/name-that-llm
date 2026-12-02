"""QWEN-001 text classifier using the Q1-verified checkpoint and adapter mapping."""

import re

import bitsandbytes as bnb
from peft import LoraConfig, inject_adapter_in_model
import torch
from torch import nn
from transformers import AutoConfig, BitsAndBytesConfig, Qwen3_5TextModel

from q1_acceptance import EOS, FULL_TARGETS, LAYERS, LINEAR_TARGETS, PREFIX, inspect_model, require

FEATURE_LAYERS = (2, 4, 6, 8, 12, 16, 20, 24)
HIDDEN_SIZE = 4096
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none")


def load_backbone(model_dir, rank):
    root, types, weights = inspect_model(model_dir)
    device = torch.device("cuda", rank)
    text_config = AutoConfig.from_pretrained(root, local_files_only=True).text_config
    text_config.num_hidden_layers = LAYERS
    text_config.layer_types = types[:LAYERS]
    text_config.use_cache = False
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model, info = Qwen3_5TextModel.from_pretrained(
        root, config=text_config, local_files_only=True, use_safetensors=True,
        key_mapping={r"^model\.language_model\.": ""}, device_map={"": rank},
        dtype=torch.float16, attn_implementation="sdpa", quantization_config=quant,
        output_loading_info=True,
    )
    torch.cuda.synchronize(device)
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
    require(len(targets) == 78, f"Expected 78 LoRA targets, found {len(targets)}.")
    model.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(**LORA, target_modules=targets), model)
    expected = {f"{name}.lora_{side}.default.weight" for name in targets for side in ("A", "B")}
    actual = {name for name, p in model.named_parameters() if p.requires_grad}
    require(actual == expected, "Unexpected trainable backbone parameters.")
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    require(all(layer.gradient_checkpointing for layer in model.layers), "Checkpointing is inactive.")
    return model


class QwenClassifier(nn.Module):
    def __init__(self, backbone, device):
        super().__init__()
        self.backbone = backbone
        self.norms = nn.ModuleList(
            nn.LayerNorm(HIDDEN_SIZE, device=device) for _ in FEATURE_LAYERS
        )
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(len(FEATURE_LAYERS) * HIDDEN_SIZE, 18, device=device)

    def forward(self, input_ids, attention_mask):
        # The collator emits right padding. PAD and EOS share an ID.
        eos_positions = attention_mask.sum(dim=1) - 1
        rows = torch.arange(input_ids.size(0), device=input_ids.device)
        features = []

        def read_eos(module, args, hidden):
            # Decoder output is indexed by physical layer; layer 24 is before final RMSNorm.
            # Index outside the checkpointed layer so recomputation saves the same tensors.
            features.append(hidden)

        handles = [self.backbone.layers[layer - 1].register_forward_hook(read_eos)
                   for layer in FEATURE_LAYERS]
        try:
            self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        require(len(features) == len(FEATURE_LAYERS)
                and all(item.shape == (*input_ids.shape, HIDDEN_SIZE) for item in features),
                "Unexpected decoder feature shape.")
        fused = torch.cat(
            [norm(hidden[rows, eos_positions].float()) for norm, hidden in zip(self.norms, features)],
            dim=-1,
        )
        return self.classifier(self.dropout(fused))

    def trainable_groups(self):
        return {"lora": [p for p in self.backbone.parameters() if p.requires_grad],
                "norms": list(self.norms.parameters()),
                "classifier": list(self.classifier.parameters())}
