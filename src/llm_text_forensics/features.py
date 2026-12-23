"""Length-invariant AI stylometry features, Empirical Bayes prompt centering, and forensic inspection."""

from collections import Counter
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+")
ALPHA_RE = re.compile(r"[a-z]+")

FUNCTION_WORDS: Tuple[str, ...] = (
    "the", "a", "an", "and", "or", "but", "yet", "so", "of", "to", "in", "on",
    "at", "by", "for", "from", "with", "as", "if", "when", "while", "that", "it",
    "its", "this", "there", "is", "was", "had", "would", "could", "not", "no",
    "just", "like", "then", "even", "i", "you", "we", "he", "she", "they",
)


def fit_corpus_idf(texts: Iterable[str]) -> Tuple[Dict[str, float], float]:
    """Compute smoothed document-frequency IDF weights for lexical surprisal proxies."""
    df: Counter = Counter()
    n = 0
    for text in texts:
        n += 1
        df.update(set(ALPHA_RE.findall((text or "").lower())))
    n = max(1, n)
    idf_map = {w: float(np.log((n + 1.0) / (c + 1.0))) for w, c in df.items()}
    default_idf = float(np.log(n + 1.0))
    return idf_map, default_idf


def empirical_bayes_center(
    X: np.ndarray,
    groups: Sequence[int],
    valid_mask: Optional[np.ndarray] = None,
    kappa: float = 3.0,
) -> np.ndarray:
    """Subtract Empirical Bayes shrunk group means to strip prompt/topic confounds.

    For a group of size m, the estimated group baseline shrinks toward the global mean:
        mu_hat = w * mean(X_group) + (1 - w) * mean(X_global),  where w = m / (m + kappa).
    Singletons (m < 2) or invalid rows receive zero residual adjustment.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    grp = np.asarray(groups)
    n = len(X_arr)
    if grp.shape != (n,):
        raise ValueError("groups length must match X rows")
    if valid_mask is None:
        mask = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != (n,):
            raise ValueError("valid_mask length must match X rows")

    Xc = np.zeros_like(X_arr)
    if not mask.any():
        return Xc

    global_mean = X_arr[mask].mean(axis=0, keepdims=True)
    for g in np.unique(grp[mask]):
        ix = np.flatnonzero(mask & (grp == g))
        m = len(ix)
        if m >= 2:
            w = m / (m + float(kappa))
            mu = w * X_arr[ix].mean(axis=0, keepdims=True) + (1.0 - w) * global_mean
            Xc[ix] = X_arr[ix] - mu
    return Xc


class StylometricFeatureExtractor:
    """Extract interpretable, length-normalized stylometric & typographic fingerprints.

    By default (`include_length=False`), raw character/word counts are omitted so models
    do not overfit passage-length artifacts that shift across prompts or API versions.
    """

    def __init__(self, include_length: bool = False):
        self.include_length = include_length
        self.idf_map_: Dict[str, float] = {}
        self.default_idf_: float = 5.0
        self.feature_names_: List[str] = self._build_feature_names()

    def _build_feature_names(self) -> List[str]:
        names: List[str] = []
        if self.include_length:
            names.extend([
                "log_words", "log_chars", "sentence_count",
                "sentence_len_mean", "sentence_len_std",
            ])
        names.extend([
            # Structural & clause rhythm
            "first_to_mean_sent_ratio", "last_to_mean_sent_ratio", "max_to_mean_sent_ratio",
            "clause_len_mean", "clause_len_std",
            # Lexical richness & surprisal proxies
            "word_len_mean", "word_len_std", "content_word_len_mean", "content_word_ratio",
            "ttr", "guiraud_rttr", "herdan_c", "hapax_ratio",
            "idf_mean", "idf_q75", "idf_q90", "content_idf_mean",
            "rare_word_ratio", "very_rare_word_ratio",
            "syllables_per_word", "polysyllabic_ratio", "char_entropy",
            # Morphological suffix profiles
            "ing_ratio", "ed_ratio", "ly_ratio", "nominalization_ratio", "adj_suffix_ratio",
            "long_word_ge8", "long_word_ge10", "short_word_le3",
            # Punctuation & typography signatures
            "comma_per_word", "comma_per_sentence", "semicolon_rate", "colon_rate",
            "hyphen_compound_rate", "curly_apostrophe_rate", "straight_apostrophe_rate",
            "has_curly_apostrophe", "has_straight_apostrophe", "has_double_quote",
            "has_semicolon", "has_colon", "uppercase_ratio",
            "em_dash_rate", "has_em_dash", "spaced_em_dash_rate", "has_spaced_em_dash",
            "tight_em_dash_rate", "en_dash_rate", "paren_rate", "italic_marker_rate",
            "em_dash_per_sentence",
            # Syntactic openers & rhetorical templates
            "participle_opener_rate", "preposition_opener_rate", "determiner_opener_rate",
            "not_but_contrast_rate", "neg_contraction_rate", "triadic_list_rate",
        ])
        names.extend([f"fw_{w}" for w in FUNCTION_WORDS])
        return names

    def fit(self, texts: Sequence[str]) -> "StylometricFeatureExtractor":
        self.idf_map_, self.default_idf_ = fit_corpus_idf(texts)
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not self.idf_map_:
            idf_map, default_idf = fit_corpus_idf(texts)
        else:
            idf_map, default_idf = self.idf_map_, self.default_idf_

        rows = []
        for raw in texts:
            t = "" if raw is None else str(raw)
            ws = WORD_RE.findall(t)
            low = [w.lower().replace("’", "'") for w in ws]
            alpha = [re.sub(r"[^a-z]", "", w) for w in low]
            alpha = [w for w in alpha if w]

            n = max(1, len(ws))
            na = max(1, len(alpha))
            chars = max(1, len(t))

            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]
            ns = max(1, len(sents))
            slens = np.array([len(WORD_RE.findall(s)) for s in sents] or [0], dtype=np.float64)
            wlens = np.array([len(w) for w in alpha] or [0], dtype=np.float64)
            clauses = [len(WORD_RE.findall(c)) for c in re.split(r"[,;:.!?]+", t) if c.strip()] or [0]

            uniq = len(set(alpha))
            wc = Counter(alpha)
            idfs = np.array([idf_map.get(w, default_idf) for w in alpha] or [default_idf], dtype=np.float64)
            content = [w for w in alpha if w not in ENGLISH_STOP_WORDS]
            c_wlens = np.array([len(w) for w in content] or [0], dtype=np.float64)
            c_idfs = np.array([idf_map.get(w, default_idf) for w in content] or [default_idf], dtype=np.float64)
            syls = np.array([max(1, len(re.findall(r"[aeiouy]+", w))) for w in alpha] or [1], dtype=np.float64)

            cc = Counter(t.lower())
            p_ch = np.array(list(cc.values()), dtype=np.float64) / chars
            ch_ent = float(-np.sum(p_ch * np.log2(p_ch + 1e-12)))

            s_mean = float(slens.mean()) + 1e-6
            row: List[float] = []
            if self.include_length:
                row.extend([np.log(n), np.log(chars), float(ns), float(slens.mean()), float(slens.std())])

            row.extend([
                float(slens[0]) / s_mean,
                float(slens[-1]) / s_mean,
                float(slens.max()) / s_mean,
                float(np.mean(clauses)),
                float(np.std(clauses)),
                float(wlens.mean()),
                float(wlens.std()),
                float(c_wlens.mean()),
                len(content) / na,
                uniq / na,
                uniq / np.sqrt(na),
                np.log(max(1, uniq)) / max(1e-6, np.log(max(2, na))),
                sum(1 for c in wc.values() if c == 1) / max(1, uniq),
                float(idfs.mean()),
                float(np.quantile(idfs, 0.75)),
                float(np.quantile(idfs, 0.90)),
                float(c_idfs.mean()),
                float((idfs > 4.5).mean()),
                float((idfs > 5.5).mean()),
                float(syls.mean()),
                float((syls >= 3).mean()),
                ch_ent,
                sum(w.endswith("ing") for w in alpha) / na,
                sum(w.endswith("ed") for w in alpha) / na,
                sum(w.endswith("ly") for w in alpha) / na,
                sum(w.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence")) for w in alpha) / na,
                sum(w.endswith(("ous", "ive", "ful", "less", "al", "ic", "able", "ible")) for w in alpha) / na,
                float((wlens >= 8).mean()),
                float((wlens >= 10).mean()),
                float((wlens <= 3).mean()),
                t.count(",") / n,
                t.count(",") / ns,
                t.count(";") / n,
                t.count(":") / n,
                len(re.findall(r"[A-Za-z]-[A-Za-z]", t)) / n,
                t.count("’") / n,
                t.count("'") / n,
                float("’" in t),
                float("'" in t),
                float(any(c in t for c in '“”"')),
                float(";" in t),
                float(":" in t),
                sum(c.isupper() for c in t) / chars,
                t.count("—") / na,
                float("—" in t),
                t.count(" — ") / na,
                float(" — " in t),
                len(re.findall(r"\w—\w", t)) / na,
                t.count("–") / na,
                t.count("(") / na,
                len(re.findall(r"(?<!\*)\*(?!\*)", t)) / na,
                t.count("—") / ns,
                float(np.mean([bool(re.match(r"^[A-Z][a-z]+(?:ing|ed)\b", s)) for s in sents])),
                float(np.mean([bool(re.match(r"^(?:In|Within|From|Through|Out|By|Beneath|Beyond|Across|Under|Over|At|On|Upon|Into|Between)\b", s)) for s in sents])),
                float(np.mean([bool(re.match(r"^(?:The|A|An|This|These|That|Those|Each|Every)\b", s)) for s in sents])),
                len(re.findall(r"\b(?:not|no|never)\b[^.]{1,70}\bbut\b", t, re.I)) / ns,
                len(re.findall(r"\b\w+n['’]t\b", t, re.I)) / na,
                len(re.findall(r",\s+[^,.!?]{1,40},\s+and\b", t, re.I)) / ns,
            ])
            row.extend([wc[w] / na for w in FUNCTION_WORDS])
            rows.append(row)

        X = np.asarray(rows, dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError("Non-finite stylometric features encountered")
        return X

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)


def inspect_text(text: str) -> Dict[str, object]:
    """Produce a zero-training forensic profile summarizing AI/human writing fingerprints."""
    t = "" if text is None else str(text)
    words = WORD_RE.findall(t)
    alpha = [re.sub(r"[^a-z]", "", w.lower().replace("’", "'")) for w in words]
    alpha = [w for w in alpha if w]
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]
    slens = [len(WORD_RE.findall(s)) for s in sents] or [0]
    n_words = len(words)
    na = max(1, len(alpha))
    ns = max(1, len(sents))

    em_dash = t.count("—")
    spaced_em_dash = t.count(" — ")
    tight_em_dash = len(re.findall(r"\w—\w", t))
    curly_apos = t.count("’")
    straight_apos = t.count("'")
    curly_quotes = t.count("“") + t.count("”")
    straight_quotes = t.count('"')

    not_but = len(re.findall(r"\b(?:not|no|never)\b[^.]{1,70}\bbut\b", t, re.I))
    triads = len(re.findall(r",\s+[^,.!?]{1,40},\s+and\b", t, re.I))
    part_openers = sum(bool(re.match(r"^[A-Z][a-z]+(?:ing|ed)\b", s)) for s in sents)
    neg_contr = len(re.findall(r"\b\w+n['’]t\b", t, re.I))
    nom_ratio = sum(w.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence")) for w in alpha) / na
    herdan_c = float(np.log(max(1, len(set(alpha)))) / max(1e-6, np.log(max(2, na))))

    signals: List[str] = []
    if em_dash > 0:
        style = "spaced (` — `)" if spaced_em_dash > tight_em_dash else "tight (`word—word`)"
        signals.append(f"Uses em-dashes ({em_dash}x, {style})")
    if curly_apos > 0 or curly_quotes > 0:
        signals.append(f"Uses typographic curly punctuation (’:{curly_apos}, “”:{curly_quotes})")
    elif straight_apos > 0 or straight_quotes > 0:
        signals.append(f"Uses ASCII straight quotes/apostrophes (':{straight_apos}, \":{straight_quotes})")
    if not_but > 0:
        signals.append(f"Contains 'not/never ... but' rhetorical contrast ({not_but}x)")
    if triads > 0:
        signals.append(f"Contains triadic ', ..., and' cadence ({triads}x)")
    if part_openers > 0:
        signals.append(f"Uses participial sentence openers ({part_openers}/{ns} sentences)")
    if neg_contr == 0 and n_words >= 40:
        signals.append("Zero negative contractions (e.g. don't/isn't) — common in formal AI prose")
    if nom_ratio >= 0.06:
        signals.append(f"Elevated nominalization density ({nom_ratio:.1%})")

    return {
        "counts": {
            "characters": len(t),
            "words": n_words,
            "sentences": len(sents),
            "unique_words": len(set(alpha)),
        },
        "rhythm": {
            "mean_sentence_words": round(float(np.mean(slens)), 2),
            "std_sentence_words": round(float(np.std(slens)), 2),
            "herdan_c_lexical_richness": round(herdan_c, 4),
            "nominalization_ratio": round(nom_ratio, 4),
        },
        "typography": {
            "em_dash": em_dash,
            "spaced_em_dash": spaced_em_dash,
            "tight_em_dash": tight_em_dash,
            "curly_apostrophe": curly_apos,
            "straight_apostrophe": straight_apos,
            "curly_double_quotes": curly_quotes,
            "straight_double_quotes": straight_quotes,
            "semicolons": t.count(";"),
            "colons": t.count(":"),
        },
        "rhetorical_markers": {
            "not_but_contrasts": not_but,
            "triadic_lists": triads,
            "participial_openers": part_openers,
            "negative_contractions": neg_contr,
        },
        "forensic_signals": signals,
    }
