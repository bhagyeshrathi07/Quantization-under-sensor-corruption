"""Two outputs added after the frozen primary analysis (proposal sections 1 and
5.1), written beside the frozen outputs, which are read and never rewritten:

    python scripts/20_later_outputs.py                      # -> results/final/
    python scripts/20_later_outputs.py --out-dir DIR

The inputs are always the eight final files of the primary analysis; the script
takes no input files, so its outputs cannot be labelled as that analysis while
holding something else.

  pairs_export.csv        every classified MCQ pair, one row per (question_id,
                          condition): scene and frame, task, views, reference,
                          both letters, both correctness labels, the flip class,
                          both margins, the BF16 margin bin, both answer texts.
                          A later export of the classifications of the primary
                          analysis (qflip.flips.pair_records), not a new analysis.
  pairs_export.info.json  what the table is, its inputs (sha256) and counts.
  beneficial_rates.json   F_b = beneficial flips / BF16-incorrect pairs (null
                          when that count is zero) with 95% scene-bootstrap
                          intervals, overall and by condition, cell, BF16 margin
                          bin and view count. A metric the proposal planned,
                          implemented after the primary analysis; exploratory.
                          A group below the coverage minimum gets no interval.

The input files pass the same validation as 05 (sidecars, population, and for
final-split files the core freeze with the frozen analysis settings). The
bootstrap uses the recorded group settings (analysis.n_boot_group, analysis.seed)
and resamples scenes as the primary analysis does, so all questions and
conditions of a drawn scene stay together.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qflip.config import load_config  # noqa: E402
from qflip.drivebench import load_questions  # noqa: E402
from qflip.flips import FLIP_CLASSES, PairingError, group_by, merge_pairs, pair_records  # noqa: E402
from qflip.guard import validate_analysis_files  # noqa: E402
from qflip.later import PAIR_FIELDS, beneficial_report, pair_rows, write_pair_table  # noqa: E402
from qflip.provenance import git_revision, sha256_file  # noqa: E402
from qflip.records import read_records  # noqa: E402

CONDITIONS = ("clean", "NoImage", "LowLight", "Fog")
FINAL_FILES = [f"results/final/{p}_{c}.jsonl" for c in CONDITIONS for p in ("bf16", "int4")]
PRIMARY = "the primary analysis under the core freeze of November 8, 2026 (results/final/compare.json, not regenerated)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="results/final")
    ap.add_argument("--config", default="config/pilot.yaml")
    ap.add_argument("--split-file", default="manifests/scene_split.json")
    ap.add_argument("--exclusions-file", default="manifests/scene_exclusions.json")
    args = ap.parse_args()
    args.files = FINAL_FILES
    cfg = load_config(args.config)
    an = cfg["analysis"]
    edges = tuple(float(x) for x in an["margin_edges"])
    # the settings of 05, taken from the config and checked against the freeze for final-split files
    effective = {"margin_edges": list(edges), "n_boot_group": an["n_boot_group"], "n_boot_contrast": an["n_boot_contrast"], "seed": an.get("seed", 0),
                 "min_questions": an["min_questions"], "min_scenes": an["min_scenes"],
                 "support_min_ref_correct": an["support_min_ref_correct"], "support_min_ref_scenes": an["support_min_ref_scenes"]}
    provenance = validate_analysis_files(args.files, cfg, split_file=args.split_file, exclusions_file=args.exclusions_file, settings=effective)
    print(f"provenance ok: split={provenance['split']} ({provenance['analysis_class']}), {len(provenance['files'])} files" + (", frozen " + provenance["frozen"]["date"] if "frozen" in provenance else ""))
    question_text = {q.question_id: q.question for q in load_questions(cfg["data"]["annotations"])}

    rows, groups = [], []
    for ref_path, quant_path in zip(args.files[::2], args.files[1::2]):
        ref_recs, quant_recs = read_records(ref_path), read_records(quant_path)
        try:
            groups.append(pair_records(ref_recs, quant_recs, question_text))
            rows.extend(pair_rows(ref_recs, quant_recs, question_text, edges))
        except PairingError as e:
            sys.exit(f"pairing refused for {ref_path} vs {quant_path}: {e}")
    try:
        pairs = merge_pairs(groups)   # refuses a (condition, question_id) that appears twice
    except PairingError as e:
        sys.exit(f"inputs refused: {e}")
    keys = [(r["question_id"], r["condition"]) for r in rows]
    if len(set(keys)) != len(keys) or len(rows) != len(pairs):
        sys.exit("pair table is not one row per (question_id, condition); nothing written")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_revision()
    stamp = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "script": "scripts/20_later_outputs.py", "code_revision": commit, "code_dirty": dirty,
             "primary_analysis": PRIMARY, "inputs": {str(f): sha256_file(f) for f in args.files},
             "input_split": provenance["split"], "frozen": provenance.get("frozen")}

    write_pair_table(out_dir / "pairs_export.csv", rows)
    flips = Counter(r["flip"] for r in rows)
    info = {"label": "complete table of the classified MCQ pairs: a later export of the classifications of the primary analysis, not a new analysis",
            **stamp, "rows": len(rows), "key": ["question_id", "condition"], "fields": PAIR_FIELDS,
            "flip_counts": {k: flips[k] for k in FLIP_CLASSES}, "rows_per_condition": dict(Counter(r["condition"] for r in rows)),
            "margin_edges": list(edges),
            "notes": "UTF-8 CSV; answer texts contain line breaks inside quoted fields, so count records with a CSV reader, not lines. Letters and correctness follow the strict letter-first rule; margins are the first-token probability of the top option letter minus the second, per precision; bf16_margin_bin uses the frozen bin edges"}
    (out_dir / "pairs_export.info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    n_boot, seed, min_n, min_scenes = effective["n_boot_group"], effective["seed"], effective["min_questions"], effective["min_scenes"]
    rates = {"label": "beneficial-flip rate F_b: a metric planned in the proposal (section 5.1), implemented after the primary analysis; exploratory",
             **stamp,
             "definition": "beneficial flips (BF16 incorrect, INT4 correct) divided by the pairs BF16 answered incorrectly; null when that count is zero",
             "settings": {"n_boot": n_boot, "seed": seed, "alpha": 0.05, "margin_edges": list(edges), "min_questions": min_n, "min_scenes": min_scenes,
                          "resampling": "scenes with replacement, all pairs of a drawn scene kept together across questions and conditions (as qflip.flips.bootstrap_scenes); draws with no BF16-incorrect pair are left out and counted in defined_draws"},
             "notes": "With no observed beneficial flips, the empirical bootstrap interval is degenerate at zero. This does not establish a zero population rate or provide an informative upper bound. `assessed` is the coverage rule of the primary analysis alone (questions and scenes); a group below it gets no interval, and the rate of an assessed group is null when BF16 was incorrect on none of its pairs.",
             "overall": beneficial_report("all", pairs, n_boot, seed, 1, 1),
             "groups": {factor: [beneficial_report(name, grp, n_boot, seed, min_n, min_scenes) for name, grp in group_by(pairs, factor, edges).items()]
                        for factor in ("condition", "cell", "margin", "n_views")}}
    (out_dir / "beneficial_rates.json").write_text(json.dumps(rates, indent=2) + "\n", encoding="utf-8")

    def line(r):
        rate = f"{r['beneficial_rate']:.3f}" if r["beneficial_rate"] is not None else "undefined"
        ci = f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" if r["ci95"] else "n/a"
        return f"  {r['label']:16s} n={r['n']:5d} scenes={r['scenes']:4d} beneficial {r['beneficial']:3d} of {r['ref_incorrect']:4d} BF16-incorrect  F_b={rate} {ci}{'' if r['assessed'] else '  UNASSESSED'}"

    print(f"wrote {out_dir / 'pairs_export.csv'}: {len(rows)} rows, " + ", ".join(f"{k} {flips[k]}" for k in FLIP_CLASSES))
    print(f"wrote {out_dir / 'beneficial_rates.json'} ({n_boot} draws, seed {seed}):")
    print(line(rates["overall"]))
    for factor, grp in rates["groups"].items():
        print(f" by {factor}:")
        for r in grp:
            print(line(r))


if __name__ == "__main__":
    main()
