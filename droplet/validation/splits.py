"""Splits by complete transfer cycle and by video -- never by random frame (Section 7)."""
from __future__ import annotations

from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import pandas as pd

TRAIN, VAL, TEST, EXCLUDED = 0, 1, 2, -1


FEW_CYCLES = 5     # below this, validation is carved out of the training cycles (see cycle_split)


def cycle_split(cycle: np.ndarray, fractions=(0.7, 0.15, 0.15), mode: str = "contiguous",
                purge_frames: int = 120, seed: int = 0) -> np.ndarray:
    """Per-frame split label from complete transfer cycles of one video.

    contiguous    - first 70 % of the cycles train, next 15 % val, last 15 % test (no future
                    information can leak into training; default).
    random_cycles - cycles shuffled before assignment (more condition coverage, some leakage
                    through the history window of later training cycles).
    The last `purge_frames` frames before every change of split are excluded so that no
    target y(tau + h) of one split lies inside another.
    Frames before the first transfer (cycle -1) join the first cycle's split.

    Fewer than FEW_CYCLES cycles (contiguous mode): rounding the fractions leaves validation
    (or test) without a single cycle, e.g. 3 cycles -> 2 / 0 / 1. Then
      test  = the last max(1, round(f_test * n)) cycles (all cycles train if there is only one),
      val   = the last f_val / (f_train + f_val) of the frames of the remaining (training)
              cycles that are left after the purge gap before test, with a purge gap before it,
      train = what is left before that gap.
    With FEW_CYCLES or more cycles nothing changes.
    """
    cyc = np.where(cycle < 0, 0, cycle)
    ids = np.unique(cyc)
    n = len(ids)
    if mode == "contiguous" and n < FEW_CYCLES:
        n_te = max(1, int(round(fractions[2] * n))) if n > 1 and fractions[2] > 0 else 0
        split = np.where(np.isin(cyc, ids[n - n_te:]) if n_te else np.zeros(len(cyc), bool), TEST, TRAIN)
        tr = np.where(split == TRAIN)[0]
        f_val = fractions[1] / max(fractions[0] + fractions[1], 1e-12)
        out = split.copy()
        use = tr
        if n_te:                                   # purge gap before test
            out[tr[max(len(tr) - purge_frames, 0):]] = EXCLUDED
            use = tr[:max(len(tr) - purge_frames, 0)]
        n_val = int(round(f_val * len(use)))
        if n_val > 0:
            out[use[len(use) - n_val:]] = VAL
            before = use[:len(use) - n_val]        # purge gap before val
            out[before[max(len(before) - purge_frames, 0):]] = EXCLUDED
        return out
    else:
        n_tr = int(round(fractions[0] * n))
        n_va = int(round(fractions[1] * n))
        order = ids.copy()
        if mode == "random_cycles":
            np.random.default_rng(seed).shuffle(order)
        elif mode != "contiguous":
            raise ValueError(mode)
        lab_of = {c: (TRAIN if k < n_tr else VAL if k < n_tr + n_va else TEST)
                  for k, c in enumerate(order)}
        split = np.array([lab_of[c] for c in cyc])
    change = np.where(np.diff(split) != 0)[0] + 1
    out = split.copy()
    for c in change:
        out[max(0, c - purge_frames):c] = EXCLUDED
    return out


def complete_cycles(transfer: np.ndarray) -> int:
    """Cycles that run from one transfer to the next inside a table."""
    return max(int((np.asarray(transfer) > 0).sum()) - 1, 0)


def one_cycle_per_table(tables: Dict[str, pd.DataFrame]) -> bool:
    """Several tables and none holds more than one complete cycle: such data can only be split
    by TABLE. Cutting inside the single cycle would put its growth in train and its detachment
    in val / test."""
    return len(tables) > 1 and all(complete_cycles(df["transfer"].to_numpy()) <= 1
                                   for df in tables.values())


def table_split(stems: Sequence[str], test: Sequence[str], val: Sequence[str] = ()) -> Dict[str, int]:
    """{stem: TRAIN | VAL | TEST} with every table in exactly one set (whole tables only)."""
    stems, test, val = list(stems), list(test), list(val)
    unknown = [s for s in test + val if s not in stems]
    if unknown:
        raise ValueError(f"not among the descriptor tables: {unknown} (tables: {stems})")
    both = sorted(set(test) & set(val))
    if both or len(set(test)) != len(test) or len(set(val)) != len(val):
        raise ValueError(f"a table can be in one set only; given twice: {both or (test, val)}")
    out = {s: TEST if s in test else VAL if s in val else TRAIN for s in stems}
    if TRAIN not in out.values():
        raise ValueError("no table left for training")
    return out


def video_holdout(conditions: pd.DataFrame, key: Sequence[str], seed: int = 0) -> Dict[str, int]:
    """When a condition has >1 recording, hold out whole videos: one to test, one to val."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, g in conditions.groupby(list(key), dropna=False):
        stems = list(g.index)
        rng.shuffle(stems)
        for i, s in enumerate(stems):
            out[s] = TEST if (len(stems) > 1 and i == 0) else VAL if (len(stems) > 2 and i == 1) else TRAIN
    return out


def leave_one_level_out(conditions: pd.DataFrame, params: Sequence[str]
                        ) -> Iterator[Tuple[str, float, List[str], List[str]]]:
    """Cross-condition protocol: hold out every level of every parameter in turn."""
    for p in params:
        levels = sorted(conditions[p].dropna().unique())
        if len(levels) < 2:
            continue
        for lv in levels:
            test = list(conditions.index[conditions[p] == lv])
            train = list(conditions.index[conditions[p] != lv])
            yield p, lv, train, test
