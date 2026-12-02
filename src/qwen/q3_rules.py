"""Conservative local evidence rules for QWEN-001 Q3."""

CLAUDE = {
    "claude-fable-5": "anthropic/claude-fable-5",
    "claude-opus-4-6": "anthropic/claude-opus-4.6",
    "claude-opus-4-8": "anthropic/claude-opus-4.8",
    "claude-opus-5": "anthropic/claude-opus-5",
    "claude-sonnet-5": "anthropic/claude-sonnet-5",
}
GEMINI = ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")
GPT = ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra")
GLM = ("glm-5.3", "glm-5.3-flash")
SERVED = {
    **{served: label for label, served in CLAUDE.items()},
    **{f"google/{label}": label for label in GEMINI},
    **{f"openai/{label}": label for label in GPT},
    **{f"z-ai/{label}": label for label in GLM},
    "openai/gpt-5.5-2026-04-23": "gpt-5.5",
    "moonshotai/kimi-k3": "kimi-k3",
    "qwen/qwen3.8-max-0902": "qwen3.8-max",
    "qwen3.8-max-0902": "qwen3.8-max",
}
OPEN_LICENSES = {
    "Attribution 4.0 International (CC BY 4.0)", "CC-BY-SA-4.0", "CC0-1.0",
    "CC BY 4.0 (stated in the dataset README; Kaggle licence field unset)",
}
# Locally documented provider pins / modelVersion checks. No generic suffix matching.
PINNED = {
    "arxitekton/ntl-claude-gen-v1": {
        "anthropic": set(CLAUDE),
        "openai": set(GPT), "openai/flex": set(GPT),
        "z-ai": set(GLM), "moonshotai": {"kimi-k3"},
        "google-vertex": set(GEMINI), "google-vertex/global/flex": set(GEMINI),
        "alibaba": {"qwen3.8-max"},
    },
    "willrice/name-that-llm-openrouter-harvest": {
        "OpenAI": set(GPT), "Z.AI": set(GLM), "Moonshot AI": {"kimi-k3"},
        "Google AI Studio": set(GEMINI), "Alibaba": {"qwen3.8-max"},
    },
    "alperen5252525/ntl-vertex-gemini-proxy-gpt-generations": {"vertex": set(GEMINI)},
    "tadeuhayashida/ntl-claude-fable-5-generations": {"anthropic-messages-api": {"claude-fable-5"}},
    "lxdlxdlxd/ntl-synth-generations-v1": {
        "vertex_gemini": set(GEMINI), "vertex_claude": set(CLAUDE),
        "zhipu": set(GLM), "dashscope": {"qwen3.8-max"},
    },
}
BARE_VERIFIED = {
    ("alperen5252525/ntl-vertex-gemini-proxy-gpt-generations", "vertex"),
    ("tadeuhayashida/ntl-claude-fable-5-generations", "anthropic-messages-api"),
    ("lxdlxdlxd/ntl-synth-generations-v1", "vertex_gemini"),
    ("lxdlxdlxd/ntl-synth-generations-v1", "vertex_claude"),
    ("lxdlxdlxd/ntl-synth-generations-v1", "zhipu"),
}
# The protocol records explicit completed checks, but the aggregate omitted returned IDs.
DOCUMENTED_WITHOUT_SERVED = {
    ("davidpiln/ntl-vertex-gemini-gen", "passages.csv", ""): {"gemini-3.7-flash", "gemini-3.8-flash"},
    ("davidpiln/ntl-vertex-gemini-gen", "passages.csv:armA", ""): {"gemini-3.7-flash", "gemini-3.8-flash"},
    ("davidpiln/ntl-vertex-gemini-gen", "passages.csv:armB", ""): {"gemini-3.7-flash", "gemini-3.8-flash"},
    ("seyitkaangunes/ntl-extra-api-passages", "ntl_extra_passages_claude.csv", ""): set(CLAUDE),
    ("kenandemirci/ntl-glm-gemini-generations", "ntl_generated_glm_gemini.csv",
     "Google AI Studio (free tier)"): {"gemini-3.6-flash", "gemini-3.8-flash"},
}
TRAIN_INFORMED = {
    "elliotthankinson/ntl-exact-gens-v3": "upstream_discriminator_gate",
    "elliotthankinson/ntl-tells-v4": "upstream_discriminator_gate",
    "bingli283/ntl-gen-pilot-v1": "source_contains_reconstructed_official_prompts",
    "prvsiyan/prvsiyans-extended-name-that-llm-dataset": "source_contains_reconstructed_official_prompts",
}


def classify(row, labels, protocols, removed):
    label = row["model"]
    source, route, supplied = row["source_dataset"], row.get("gen_route"), row.get("gen_served_model")
    actual = SERVED.get(supplied)
    if supplied in labels:
        actual = supplied
    if label not in labels:
        return "C", "label_outside_official_set"
    if not (row.get("text") or "").strip() or "\x00" in row["text"]:
        return "C", "blank_or_corrupt_text"
    if row["source"] == "benchmarks-proxy" and row.get("finish_reason") != "stop":
        return "C", "generation_did_not_finish"
    if "served_model_not_the_label" in removed or (actual and actual != label):
        return "C", "confirmed_served_label_mismatch"
    if route == "modal_llamacpp_UD-IQ3_XXS":
        return "C", "local_quantized_derivative"
    if row["source"] == "gemini37-unverified" or row.get("flag_gemini37_routing_risk"):
        return "B", "gemini37_route_unverified"
    if row["source"] == "benchmarks-proxy" or row.get("flag_kb_proxy") or row.get("flag_kb_proxy_after_ruling"):
        return "B", "proxy_route_not_verified"
    if protocols.get(source, {}).get("served_model_check") == "yes":
        if label in PINNED.get(source, {}).get(route, set()):
            if supplied in SERVED or (source, route) in BARE_VERIFIED:
                if actual == label:
                    return "A", "checked_provider_route_and_exact_returned_id"
        documented = DOCUMENTED_WITHOUT_SERVED.get((source, row.get("source_file"), route), set())
        if not supplied and label in documented:
            return "A", "documented_source_level_model_check"
    if supplied and actual is None:
        return "B", "unverified_returned_version_or_alias"
    return "B", "insufficient_independent_served_model_evidence"


def license_for(row, licenses, proxy_license):
    if row["source"] == "benchmarks-proxy":
        if proxy_license in OPEN_LICENSES and row.get("bank") == "sy":
            return "allowed", f"{proxy_license}; prompt-bank README: CC BY 4.0"
        return "unknown", f"export: {proxy_license}; prompt bank {row.get('bank')} not independently resolved"
    declared = row.get("source_license")
    listed = licenses.get(row["source_dataset"])
    if declared == listed and declared in OPEN_LICENSES:
        return "allowed", declared
    if declared == listed and declared in {"All Rights Reserved", "copyright-authors"}:
        return "restricted", declared
    return "unknown", declared or "missing upstream license"
