"""Prompt-group soft-injective factor graph solver with independent lexical confirmation."""

from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .typography import TypographyGuard


def verify_lexical_groups(
    texts: Sequence[str],
    groups: Sequence[int],
    min_sim: float = 0.08,
    min_neighbors: int = 2,
    min_size: int = 2,
    max_size: int = 18,
) -> Tuple[np.ndarray, np.ndarray, Optional[object]]:
    """Confirm inferred prompt/topic groups using an independent TF-IDF cosine graph.

    Rejects isolated passages or poorly merged clusters that lack lexical overlap with
    at least `min_neighbors` peers inside the same putative group.
    """
    n = len(texts)
    grp_arr = np.asarray(groups, dtype=np.int64)
    _, inv, counts = np.unique(grp_arr, return_inverse=True, return_counts=True)
    valid = (counts[inv] >= min_size) & (counts[inv] <= max_size)
    if n < 2 or not valid.any():
        return np.zeros(n, dtype=bool), np.arange(n, dtype=np.int64), None

    n_groups = len(np.unique(grp_arr))
    eff_min_df = 2 if n >= 20 else 1
    eff_max_df = 1.0 if n_groups <= 2 else (0.75 if n < 40 else 0.35)
    enc = TfidfVectorizer(
        strip_accents="unicode",
        stop_words="english",
        sublinear_tf=True,
        min_df=eff_min_df,
        max_df=eff_max_df,
        dtype=np.float32,
    )
    try:
        X = enc.fit_transform(texts)
    except ValueError:
        return np.zeros(n, dtype=bool), np.arange(n, dtype=np.int64), None

    connected = np.zeros(n, dtype=bool)
    for g in np.unique(inv[valid]):
        idx = np.flatnonzero(inv == g)
        req_neighbors = min(min_neighbors, len(idx) - 1)
        if req_neighbors <= 0:
            continue
        chunk = X[idx]
        sim = (chunk @ chunk.T).toarray()
        np.fill_diagonal(sim, 0.0)
        connected[idx] = (sim >= min_sim).sum(axis=1) >= req_neighbors

    _, inv2, counts2 = np.unique(
        np.where(connected, inv, np.arange(n, dtype=np.int64) + n),
        return_inverse=True,
        return_counts=True,
    )
    valid2 = connected & (counts2[inv2] >= min_size)
    return valid2, inv2, X


class PromptGroupFactorGraph:
    """Exact soft-injective factor graph for joint authorship attribution within a prompt group.

    When multiple AI models answer the same prompt or topic, independent per-passage classifiers
    often produce duplicate-author collisions on closely matched outputs. This post-processor:
      1. Confirms group membership via an independent TF-IDF lexical graph.
      2. Scores candidate assignments per group using unary log-probabilities, an optional
         soft uniqueness penalty (`beta_dup`), and optional pairwise contrast scores.
      3. Enforces typographic invariants (`TypographyGuard`).
      4. Ranks proposed group edits by log-score gain and caps edits via `max_edit_frac`.
    """

    def __init__(
        self,
        beta_dup: float = 1.10,
        dup_thresh: float = 0.15,
        swap_thresh: float = 0.70,
        topk: int = 3,
        min_lex_sim: float = 0.08,
        min_neighbors: int = 1,
        min_group_size: int = 2,
        max_group_size: int = 18,
        max_edit_frac: float = 0.25,
        guard: Optional[TypographyGuard] = None,
    ):
        self.beta_dup = beta_dup
        self.dup_thresh = dup_thresh
        self.swap_thresh = swap_thresh
        self.topk = topk
        self.min_lex_sim = min_lex_sim
        self.min_neighbors = min_neighbors
        self.min_group_size = min_group_size
        self.max_group_size = max_group_size
        self.max_edit_frac = max_edit_frac
        self.guard = guard or TypographyGuard()

    def refine(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        groups: Sequence[int],
        log_probs: np.ndarray,
        current: Optional[Sequence[int]] = None,
        locked: Optional[Sequence[bool]] = None,
        target_subset: Optional[Sequence[str]] = None,
        pairwise_fn=None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Jointly refine predictions across verified prompt groups.

        Args:
            texts: Passages in the batch.
            labels: Ordered class names matching `log_probs` columns.
            groups: Putative prompt/topic cluster IDs (one integer per text).
            log_probs: Array of shape `(n_texts, n_classes)`.
            current: Optional current integer class indices (defaults to `argmax(log_probs)`).
            locked: Optional boolean mask of rows that must never be modified.
            target_subset: Optional family/model names to restrict refinement to.
            pairwise_fn: Optional callable `(row_u, row_v, cls_a, cls_b) -> float` where a
                positive score supports `(row_u -> cls_a, row_v -> cls_b)` over the reverse.
        """
        n, k = log_probs.shape
        if len(texts) != n or len(labels) != k:
            raise ValueError("Shape mismatch between texts, labels, and log_probs")

        cur = np.argmax(log_probs, axis=1) if current is None else np.asarray(current, dtype=np.int64).copy()
        lock_mask = np.zeros(n, dtype=bool) if locked is None else np.asarray(locked, dtype=bool)

        if target_subset is not None:
            scope_idx = np.array([labels.index(name) for name in target_subset], dtype=np.int64)
        else:
            scope_idx = np.arange(k, dtype=np.int64)
        scope_set = set(scope_idx.tolist())

        valid, inv, X_tf = verify_lexical_groups(
            texts,
            groups,
            min_sim=self.min_lex_sim,
            min_neighbors=self.min_neighbors,
            min_size=self.min_group_size,
            max_size=self.max_group_size,
        )
        if not valid.any() or X_tf is None:
            return cur, {"status": "insufficient_context", "changed": 0, "groups_checked": 0}

        proposals: List[Tuple[float, List[Tuple[int, int]]]] = []
        groups_checked = 0
        dup_groups = 0

        for g in np.unique(inv[valid]):
            g_rows = np.flatnonzero(valid & (inv == g))
            active_rows = np.array(
                [r for r in g_rows if (cur[r] in scope_set) and (not lock_mask[r])],
                dtype=np.int64,
            )
            m = len(active_rows)
            if m < 2 or m > 6:
                continue
            groups_checked += 1

            sub_X = X_tf[active_rows]
            pair_sim = (sub_X @ sub_X.T).toarray()
            g_X = X_tf[g_rows]
            to_g = (sub_X @ g_X.T).toarray() >= self.min_lex_sim
            lex_ok = np.zeros((m, m), dtype=bool)
            for u in range(m):
                for v in range(u + 1, m):
                    common = int((to_g[u] & to_g[v]).sum()) - 2 * int(pair_sim[u, v] >= self.min_lex_sim)
                    if pair_sim[u, v] >= self.min_lex_sim or common >= 2:
                        lex_ok[u, v] = lex_ok[v, u] = True
            if not lex_ok.any():
                continue

            cur_loc = np.array([int(np.where(scope_idx == cur[r])[0][0]) for r in active_rows], dtype=np.int64)
            has_dup = len(set(cur_loc.tolist())) < m
            if has_dup:
                dup_groups += 1

            # Build per-row candidate class indices inside `scope_idx`
            cands: List[List[int]] = []
            U_scope = log_probs[:, scope_idx]
            for u, r in enumerate(active_rows):
                order = [int(c) for c in np.argsort(-U_scope[r])]
                cs = [int(cur_loc[u])] + [c for c in order if c != int(cur_loc[u])][: max(1, self.topk) - 1]
                cs = [
                    c for c in cs
                    if c == int(cur_loc[u]) or self.guard.allows(labels[int(scope_idx[c])], texts[r])
                ]
                cands.append(cs)

            P_bonus: Dict[Tuple[int, int, int, int], float] = {}
            if pairwise_fn is not None:
                for u in range(m):
                    for v in range(u + 1, m):
                        if not lex_ok[u, v]:
                            continue
                        ru, rv = int(active_rows[u]), int(active_rows[v])
                        pool = sorted(set(cands[u]) | set(cands[v]))
                        for c1 in pool:
                            for c2 in pool:
                                if c1 >= c2:
                                    continue
                                sc = float(pairwise_fn(ru, rv, int(scope_idx[c1]), int(scope_idx[c2])))
                                P_bonus[(u, v, c1, c2)] = +0.5 * sc
                                P_bonus[(u, v, c2, c1)] = -0.5 * sc

            U_g = U_scope[active_rows]
            best_score = -1e18
            best_assign = tuple(cur_loc.tolist())
            cur_score: Optional[float] = None

            for assign in product(*cands):
                sc = sum(float(U_g[u, assign[u]]) for u in range(m))
                for u in range(m):
                    for v in range(u + 1, m):
                        if lex_ok[u, v]:
                            if assign[u] == assign[v]:
                                sc -= self.beta_dup
                            elif P_bonus:
                                sc += P_bonus.get((u, v, assign[u], assign[v]), 0.0)
                if assign == tuple(cur_loc.tolist()):
                    cur_score = sc
                if sc > best_score:
                    best_score = sc
                    best_assign = assign

            if cur_score is None or best_assign == tuple(cur_loc.tolist()):
                continue
            gain = float(best_score - cur_score)
            if (not has_dup and gain < self.swap_thresh) or (has_dup and gain < self.dup_thresh):
                continue

            edits = [
                (int(active_rows[u]), int(scope_idx[best_assign[u]]))
                for u in range(m)
                if best_assign[u] != cur_loc[u]
            ]
            proposals.append((gain, edits))

        out = cur.copy()
        cap = max(1, int(self.max_edit_frac * n))
        proposals.sort(key=lambda item: -item[0])
        applied = 0
        for _, edits in proposals:
            if applied + len(edits) > cap:
                continue
            for row_i, target_cls in edits:
                out[row_i] = target_cls
            applied += len(edits)

        return out, {
            "status": "reviewed",
            "groups_checked": groups_checked,
            "dup_groups": dup_groups,
            "proposed": sum(len(ed) for _, ed in proposals),
            "changed": applied,
        }
