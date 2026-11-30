"""Outputs added after the frozen primary analysis of November 8, 2026.

Two items of the proposal that the primary analysis did not write out: the
complete table of classified MCQ pairs (proposal section 1, "study output per
question") and the beneficial-flip rate F_b with a scene-bootstrap interval
(proposal section 5.1). Nothing here changes a classification or a number of
the primary analysis: the pairs and their flip classes come from
qflip.flips.pair_records, and scenes are resampled exactly as in
qflip.flips.bootstrap_scenes (same generator, seed, draw order and percentile
rule), so the recorded group-bootstrap settings apply unchanged.
"""

import csv
import random
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

from qflip.flips import Pair, coverage, margin_bin, pair_records

# One row per (question_id, condition); the columns of the pair table, in order.
PAIR_FIELDS = [
    "question_id", "condition", "scene_token", "frame_token", "task", "format", "n_views", "reference",
    "bf16_letter", "int4_letter", "bf16_correct", "int4_correct", "flip",
    "bf16_margin", "int4_margin", "bf16_margin_bin", "bf16_answer", "int4_answer",
]


def _usable_mcq(records: list[dict]) -> dict[str, dict]:
    """The records pair_records pairs: MCQ cells without an error, by question_id."""
    return {r["question_id"]: r for r in records if (r.get("cell") or "").endswith("MCQ") and not r.get("error")}


def pair_rows(ref_records: list[dict], quant_records: list[dict], question_text: dict[str, str] | None = None,
              margin_edges: tuple[float, ...] = (0.25, 0.5)) -> list[dict]:
    """One row per paired MCQ question of one condition. Pairing, validation
    (PairingError) and the flip class are those of pair_records; each side's
    letter, correctness, margin and answer text are read from its own record."""
    ref, qnt = _usable_mcq(ref_records), _usable_mcq(quant_records)
    rows = []
    for p in pair_records(ref_records, quant_records, question_text):
        a, b = ref[p.question_id], qnt[p.question_id]
        task, _, fmt = p.cell.partition("/")
        rows.append({
            "question_id": p.question_id,
            "condition": p.condition,
            "scene_token": p.scene_token,
            "frame_token": a.get("frame_token"),
            "task": task,
            "format": fmt,
            "n_views": p.n_views,
            "reference": a.get("mcq_gt", a.get("gt")),
            "bf16_letter": p.ref_answer,
            "int4_letter": p.quant_answer,
            "bf16_correct": p.ref_correct,
            "int4_correct": p.quant_correct,
            "flip": p.flip,
            "bf16_margin": a.get("margin"),
            "int4_margin": b.get("margin"),
            "bf16_margin_bin": margin_bin(a.get("margin"), margin_edges),
            "bf16_answer": a.get("pred"),
            "int4_answer": b.get("pred"),
        })
    return rows


def write_pair_table(path: str | Path, rows: list[dict]) -> None:
    """The pair table as UTF-8 CSV with the columns of PAIR_FIELDS. Answer texts
    keep their line breaks inside quoted fields, so read it with a CSV reader."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        w.writeheader()
        w.writerows(rows)


def beneficial_rate(pairs: list[Pair]) -> float | None:
    """F_b: beneficial flips divided by the pairs BF16 answered incorrectly
    (the mirror of F_h); None when BF16 was incorrect on no pair."""
    ref_incorrect = sum(not p.ref_correct for p in pairs)
    return sum(p.flip == "beneficial" for p in pairs) / ref_incorrect if ref_incorrect else None


def scene_samples(pairs: list[Pair], n_boot: int = 2000, seed: int = 0) -> Iterator[list[Pair]]:
    """The resamples of bootstrap_scenes: scenes drawn with replacement, every
    pair of a drawn scene kept (all its questions under all its conditions)."""
    by_scene = defaultdict(list)
    for p in pairs:
        by_scene[p.scene_token].append(p)
    scenes = sorted(by_scene)
    rng = random.Random(seed)
    for _ in range(n_boot):
        yield [p for s in rng.choices(scenes, k=len(scenes)) for p in by_scene[s]]


def _defined_draws(pairs: list[Pair], stat: Callable[[list[Pair]], float | None], n_boot: int, seed: int) -> list[float]:
    if len({p.scene_token for p in pairs}) < 2:
        return []
    return sorted(v for v in (stat(s) for s in scene_samples(pairs, n_boot, seed)) if v is not None)


def _percentile_interval(vals: list[float], alpha: float) -> tuple[float, float] | None:
    if not vals:
        return None
    return vals[int((alpha / 2) * len(vals))], vals[min(int((1 - alpha / 2) * len(vals)), len(vals) - 1)]


def bootstrap_stat(pairs: list[Pair], stat: Callable[[list[Pair]], float | None], n_boot: int = 2000, seed: int = 0,
                   alpha: float = 0.05) -> tuple[float, float] | None:
    """Percentile interval of `stat` over scene resamples, by the rule of
    bootstrap_scenes: draws on which the statistic is undefined are left out;
    None with fewer than two scenes or no defined draw."""
    return _percentile_interval(_defined_draws(pairs, stat, n_boot, seed), alpha)


def beneficial_report(label: str, pairs: list[Pair], n_boot: int, seed: int, min_n: int, min_scenes: int) -> dict:
    """Counts, F_b and its 95% scene-bootstrap interval for one group. As in
    05, a group below the coverage minimum (PROTOCOL section 5) is unassessed:
    its counts and point estimate are stated, no interval is computed.
    `assessed` is the coverage rule alone; the rate of an assessed group is
    still None when BF16 was incorrect on none of its pairs."""
    n, scenes = len(pairs), len({p.scene_token for p in pairs})
    out = {
        "label": label,
        "n": n,
        "scenes": scenes,
        "ref_incorrect": sum(not p.ref_correct for p in pairs),
        "beneficial": sum(p.flip == "beneficial" for p in pairs),
        "beneficial_rate": beneficial_rate(pairs),
    }
    if not coverage({"n": n, "scenes": scenes}, min_n, min_scenes):
        return {**out, "ci95": None, "defined_draws": None, "assessed": False,
                "reason": f"coverage: {n} questions from {scenes} scenes, below {min_n} / {min_scenes}"}
    draws = _defined_draws(pairs, beneficial_rate, n_boot, seed)
    ci = _percentile_interval(draws, 0.05)
    return {**out, "ci95": list(ci) if ci else None, "defined_draws": len(draws), "assessed": True}
