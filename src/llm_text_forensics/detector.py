"""Multi-view CPU stylometric classifier for AI text detection and LLM attribution."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from scipy.sparse import hstack
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import StylometricFeatureExtractor, empirical_bayes_center


class StylometricClassifier:
    """Multi-view linear classifier combining length-invariant stylometry, char n-grams, and word n-grams.

    Supports:
      - Binary classification (e.g. `human` vs `ai`)
      - Multi-class LLM authorship attribution (e.g. `claude`, `gemini`, `gpt`, `human`)
      - Optional Empirical Bayes prompt-group centering when multiple texts share prompts/topics
      - Per-passage feature attribution via `explain(text)`
    """

    def __init__(
        self,
        include_length: bool = False,
        use_prompt_centering: bool = True,
        eb_kappa: float = 3.0,
        weights: Tuple[float, float, float] = (0.50, 0.30, 0.20),
        stylo_c: float = 0.05,
        char_c: float = 1.5,
        word_c: float = 1.0,
        char_max_features: int = 35000,
        word_max_features: int = 25000,
        min_df: int = 2,
        random_state: int = 42,
    ):
        self.include_length = include_length
        self.use_prompt_centering = use_prompt_centering
        self.eb_kappa = eb_kappa
        self.weights = weights
        self.stylo_c = stylo_c
        self.char_c = char_c
        self.word_c = word_c
        self.char_max_features = char_max_features
        self.word_max_features = word_max_features
        self.min_df = min_df
        self.random_state = random_state

        self.extractor_: Optional[StylometricFeatureExtractor] = None
        self.scaler_: Optional[StandardScaler] = None
        self.stylo_clf_: Optional[LogisticRegression] = None
        self.char_vec_: Optional[TfidfVectorizer] = None
        self.char_clf_: Optional[LogisticRegression] = None
        self.word_vec_: Optional[TfidfVectorizer] = None
        self.word_clf_: Optional[LogisticRegression] = None
        self.classes_: Optional[np.ndarray] = None
        self.use_centered_block_: bool = False

    def _build_stylo_matrix(
        self,
        texts: Sequence[str],
        groups: Optional[Sequence[int]] = None,
        fit: bool = False,
    ) -> np.ndarray:
        if fit:
            self.extractor_ = StylometricFeatureExtractor(include_length=self.include_length)
            X_raw = self.extractor_.fit_transform(texts)
            self.use_centered_block_ = bool(self.use_prompt_centering and groups is not None)
        else:
            assert self.extractor_ is not None
            X_raw = self.extractor_.transform(texts)

        if not self.use_centered_block_:
            return X_raw

        if groups is None:
            X_rel = np.zeros_like(X_raw)
        else:
            X_rel = empirical_bayes_center(X_raw, groups, kappa=self.eb_kappa)
        return np.hstack([X_raw, X_rel])

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        groups: Optional[Sequence[int]] = None,
    ) -> "StylometricClassifier":
        y_arr = np.asarray(labels)
        classes = np.unique(y_arr)
        if len(classes) < 2:
            raise ValueError("Need at least 2 distinct classes to fit StylometricClassifier")
        if len(texts) != len(y_arr):
            raise ValueError("texts and labels must have equal length")

        self.classes_ = classes
        y_idx = np.searchsorted(classes, y_arr)

        # View 1: Interpretable stylometry (+ optional EB prompt centering)
        X_stylo = self._build_stylo_matrix(texts, groups=groups, fit=True)
        self.scaler_ = StandardScaler().fit(X_stylo)
        self.stylo_clf_ = LogisticRegression(
            C=self.stylo_c,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        ).fit(self.scaler_.transform(X_stylo), y_idx)

        # View 2: Character n-gram TF-IDF (captures subword/punctuation/formatting signatures)
        eff_min_df = min(self.min_df, max(1, len(texts) // 10))
        self.char_vec_ = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            sublinear_tf=True,
            min_df=eff_min_df,
            max_features=self.char_max_features,
            dtype=np.float32,
        )
        X_char = self.char_vec_.fit_transform(texts)
        self.char_clf_ = LogisticRegression(
            C=self.char_c,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        ).fit(X_char, y_idx)

        # View 3: Word n-gram TF-IDF (captures discourse phrases & lexical choices)
        self.word_vec_ = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=eff_min_df,
            max_features=self.word_max_features,
            dtype=np.float32,
        )
        X_word = self.word_vec_.fit_transform(texts)
        self.word_clf_ = LogisticRegression(
            C=self.word_c,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        ).fit(X_word, y_idx)

        return self

    def _check_fitted(self) -> None:
        if self.classes_ is None or self.stylo_clf_ is None:
            raise RuntimeError("StylometricClassifier must be fitted before calling predict")

    def predict_log_proba(
        self,
        texts: Sequence[str],
        groups: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        self._check_fitted()
        assert self.scaler_ is not None and self.stylo_clf_ is not None
        assert self.char_vec_ is not None and self.char_clf_ is not None
        assert self.word_vec_ is not None and self.word_clf_ is not None

        X_stylo = self.scaler_.transform(self._build_stylo_matrix(texts, groups=groups, fit=False))
        X_char = self.char_vec_.transform(texts)
        X_word = self.word_vec_.transform(texts)

        lp_stylo = np.log(np.clip(self.stylo_clf_.predict_proba(X_stylo), 1e-8, 1.0))
        lp_char = np.log(np.clip(self.char_clf_.predict_proba(X_char), 1e-8, 1.0))
        lp_word = np.log(np.clip(self.word_clf_.predict_proba(X_word), 1e-8, 1.0))

        w_s, w_c, w_w = self.weights
        blended = w_s * lp_stylo + w_c * lp_char + w_w * lp_word
        return log_softmax(blended, axis=1)

    def predict_proba(
        self,
        texts: Sequence[str],
        groups: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        return softmax(self.predict_log_proba(texts, groups=groups), axis=1)

    def predict(
        self,
        texts: Sequence[str],
        groups: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        self._check_fitted()
        assert self.classes_ is not None
        lp = self.predict_log_proba(texts, groups=groups)
        return self.classes_[lp.argmax(axis=1)]

    def explain(
        self,
        text: str,
        top_k: int = 8,
    ) -> Dict[str, object]:
        """Return predicted class probabilities and top stylometric features supporting the winner."""
        self._check_fitted()
        assert self.classes_ is not None and self.extractor_ is not None
        assert self.scaler_ is not None and self.stylo_clf_ is not None

        probs = self.predict_proba([text])[0]
        order = np.argsort(-probs)
        top_idx = int(order[0])
        runner_idx = int(order[1])

        X_stylo = self.scaler_.transform(self._build_stylo_matrix([text], groups=None, fit=False))[0]
        names = list(self.extractor_.feature_names_)
        if self.use_centered_block_:
            names = names + [f"prompt_rel:{n}" for n in names]

        coef = self.stylo_clf_.coef_
        if len(self.classes_) == 2:
            # Binary coef_[0] gives log-odds for class 1 vs class 0
            sign = 1.0 if top_idx == 1 else -1.0
            contrib = sign * coef[0] * X_stylo
        else:
            contrib = (coef[top_idx] - coef[runner_idx]) * X_stylo

        ranked = np.argsort(-np.abs(contrib))
        top_features: List[Dict[str, object]] = []
        for fi in ranked[:top_k]:
            val = float(contrib[fi])
            top_features.append({
                "feature": names[fi],
                "contribution": round(val, 4),
                "direction": str(self.classes_[top_idx] if val >= 0 else self.classes_[runner_idx]),
            })

        return {
            "predicted_label": str(self.classes_[top_idx]),
            "runner_up_label": str(self.classes_[runner_idx]),
            "probabilities": {str(c): round(float(p), 4) for c, p in zip(self.classes_, probs)},
            "top_stylometric_drivers": top_features,
        }

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "StylometricClassifier":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected StylometricClassifier, got {type(obj).__name__}")
        return obj
