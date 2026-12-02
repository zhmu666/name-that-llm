"""Deterministic stylometry computed from the original text alone."""

import re
from collections import Counter

import numpy as np

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n+")
PUNCT = {
    "comma": ",", "period": ".", "semicolon": ";", "colon": ":",
    "exclamation": "!", "question": "?", "single_quote": "'", "double_quote": '"',
    "curly_quote": "‘’“”", "parenthesis": "()", "square_bracket": "[]",
    "brace": "{}", "hyphen": "-‐‑", "dash": "‒–—―", "slash": "/",
}
MARKUP = {
    "markdown_headings": r"(?m)^[ \t]{0,3}#{1,6}[ \t]+\S",
    "unordered_list_items": r"(?m)^[ \t]*[-+*][ \t]+\S",
    "ordered_list_items": r"(?m)^[ \t]*\d+[.)][ \t]+\S",
    "fenced_code_blocks": r"(?ms)^[ \t]*([~\x60]{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$",
    "inline_code_spans": r"(?<!\x60)\x60([^\x60\n]+)\x60(?!\x60)",
    "bold_spans": r"\*\*(?=\S)[^\n*]+?(?<=\S)\*\*|__(?=\S)[^\n_]+?(?<=\S)__",
    "italic_spans": r"(?<!\*)\*(?![\s*])[^\n*]+?\*(?!\*)|(?<![\w_])_(?![\s_])[^\n_]+?_(?![\w_])",
    "blockquote_lines": r"(?m)^[ \t]*>",
}
FUNCTION_WORDS = {
    "first_person_ratio": "i me my mine myself we us our ours ourselves i'm i've i'd i'll we're we've we'd we'll",
    "second_person_ratio": "you your yours yourself yourselves you're you've you'd you'll",
    "connector_ratio": "and or because since while when so if as",
    "contrast_ratio": "but however although though yet whereas nevertheless nonetheless despite",
}
TRANSITIONS = (
    "for example", "for instance", "in addition", "as a result", "in contrast",
    "on the other hand", "in other words", "in summary", "in conclusion",
    "therefore", "moreover", "furthermore", "consequently", "thus",
)


def moments(lengths):
    if not lengths:
        return 0.0, 0.0
    return float(np.mean(lengths)), float(np.std(lengths))


def extract_style(text):
    """Return insertion-ordered feature names and unscaled values for one text."""
    layout = text.replace("\r\n", "\n").replace("\r", "\n")
    tokens = WORD.findall(layout)
    folded = [word.casefold().replace("’", "'") for word in tokens]
    counts = Counter(folded)
    chars = Counter(text)
    sentences = [part.strip() for part in SENTENCE_BREAK.split(layout) if WORD.search(part)]
    paragraphs = [part for part in PARAGRAPH_BREAK.split(layout) if WORD.search(part)]
    sentence_lengths = [len(WORD.findall(part)) for part in sentences]
    sentence_mean, sentence_std = moments(sentence_lengths)
    word_mean, word_std = moments([len(word) for word in tokens])
    words = max(1, len(tokens))
    unique = max(1, len(counts))

    features = {
        "characters": len(text),
        "words": len(tokens),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
        "mean_sentence_words": sentence_mean,
        "std_sentence_words": sentence_std,
        "max_sentence_words": max(sentence_lengths, default=0),
        "mean_word_characters": word_mean,
        "std_word_characters": word_std,
        "unique_words": len(counts),
        "type_token_ratio": len(counts) / words,
        "hapax_token_ratio": sum(freq == 1 for freq in counts.values()) / words,
        "mean_type_frequency": len(tokens) / unique,
        "uppercase_initial_word_ratio": sum(word[0].isupper() for word in tokens) / words,
        "all_caps_word_ratio": sum(word.isupper() for word in tokens) / words,
        "digit_character_ratio": sum(char.isdigit() for char in text) / max(1, len(text)),
    }
    for name, symbols in PUNCT.items():
        count = sum(chars[symbol] for symbol in symbols)
        features[f"{name}_count"] = count
        features[f"{name}_per_100_words"] = 100 * count / words
    features.update({name: len(re.findall(pattern, layout)) for name, pattern in MARKUP.items()})
    features.update(
        line_breaks=layout.count("\n"),
        blank_lines=sum(not line.strip() for line in layout.splitlines()),
        mean_paragraph_words=sum(len(WORD.findall(part)) for part in paragraphs) / max(1, len(paragraphs)),
    )
    for name, vocabulary in FUNCTION_WORDS.items():
        features[name] = sum(counts[word] for word in vocabulary.split()) / words
    normalized = " ".join(folded)
    features["transition_ratio"] = sum(
        len(re.findall(r"(?<!\S)" + re.escape(phrase) + r"(?!\S)", normalized))
        for phrase in TRANSITIONS
    ) / words
    endings = [sentence.rstrip("'\"’”)]}") for sentence in sentences]
    features["question_sentence_ratio"] = sum(s.endswith("?") for s in endings) / max(1, len(sentences))
    features["exclamation_sentence_ratio"] = sum(s.endswith("!") for s in endings) / max(1, len(sentences))
    return features


FEATURE_NAMES = tuple(extract_style(""))


def style_matrix(texts):
    matrix = np.asarray([list(extract_style(text).values()) for text in texts], dtype=np.float32)
    matrix = matrix.reshape(-1, len(FEATURE_NAMES))
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite stylometric feature")
    return matrix
