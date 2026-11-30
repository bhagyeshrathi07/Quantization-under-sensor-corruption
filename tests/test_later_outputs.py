"""Outputs added after the frozen primary analysis: the complete table of
classified MCQ pairs and the beneficial-flip rate with scene-bootstrap
intervals (proposal sections 4.5 and 5.1; written by scripts/20_later_outputs.py)."""

import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import qflip.later as later
from qflip.flips import PairingError, bootstrap_scenes, pair_records, summarize
from qflip.later import PAIR_FIELDS, beneficial_rate, beneficial_report, bootstrap_stat, pair_rows, scene_samples

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def rec(qid, scene, correct, letter, *, precision="bf16", condition="clean", cell="behavior/MCQ", n_views=6, margin=0.4, gt="A", pred=None, error=None):
    return {"question_id": qid, "scene_token": scene, "frame_token": "f", "cell": cell, "n_views": n_views, "views": ["CAM_FRONT"] * n_views,
            "condition": condition, "precision": precision, "question": f"Q{qid}", "mcq_gt": gt, "pred": pred if pred is not None else f"{letter}. text",
            "margin": margin, "mcq_correct": correct, "mcq_pred_strict": letter, "error": error}


def q(*a, **k):
    return rec(*a, precision="int4", **k)


def four_classes():
    ref = [rec("1", "s1", True, "A"), rec("2", "s1", False, "B"), rec("3", "s2", False, "B"), rec("4", "s2", True, "A")]
    qnt = [q("1", "s1", False, "C"), q("2", "s1", True, "A"), q("3", "s2", False, "D"), q("4", "s2", True, "A")]
    return ref, qnt


def test_pair_rows_hold_each_paired_question_exactly_once():
    ref = [rec("1", "s1", True, "A"), rec("2", "s1", False, "B"), rec("3", "s2", True, "A", cell="planning/VQA"), rec("4", "s2", True, "A", error="boom"), rec("5", "s2", False, "C")]
    qnt = [q("1", "s1", False, "C"), q("2", "s1", True, "A"), q("3", "s2", True, "A", cell="planning/VQA"), q("4", "s2", True, "A"), q("6", "s2", True, "A")]
    rows = pair_rows(ref, qnt)
    keys = [(r["question_id"], r["condition"]) for r in rows]
    assert len(keys) == len(set(keys))
    # the same pairs the primary analysis forms: MCQ only, no errored record, present on both sides
    assert set(keys) == {(p.question_id, p.condition) for p in pair_records(ref, qnt)} == {("1", "clean"), ("2", "clean")}
    assert all(list(r) == PAIR_FIELDS for r in rows)


def test_pair_rows_take_each_side_from_its_own_record():
    ref = [rec("1", "s1", True, "A", margin=0.11, pred="A. Going ahead.", cell="perception/MCQ", n_views=1)]
    qnt = [q("1", "s1", False, "C", margin=0.77, pred="C\n\nTurn left.", cell="perception/MCQ", n_views=1)]
    (row,) = pair_rows(ref, qnt, margin_edges=(0.25, 0.5))
    assert (row["question_id"], row["condition"], row["scene_token"]) == ("1", "clean", "s1")
    assert (row["task"], row["format"], row["n_views"], row["reference"]) == ("perception", "MCQ", 1, "A")
    assert (row["bf16_letter"], row["bf16_correct"], row["bf16_margin"], row["bf16_answer"]) == ("A", True, 0.11, "A. Going ahead.")
    assert (row["int4_letter"], row["int4_correct"], row["int4_margin"], row["int4_answer"]) == ("C", False, 0.77, "C\n\nTurn left.")
    assert row["flip"] == "harmful"
    assert row["bf16_margin_bin"] == "[0,0.25)"   # the bin of the BF16 margin, as in the primary analysis


def test_pair_rows_join_by_question_id_when_the_files_are_ordered_differently():
    ids = [f"q{i}" for i in range(6)]
    ref = [rec(i, "s1", True, "A", margin=0.1 * k, pred=f"A bf16 {i}") for k, i in enumerate(ids)]
    qnt = [q(i, "s1", False, "B", margin=0.5 + 0.01 * k, pred=f"B int4 {i}") for k, i in enumerate(ids)]
    random.Random(4).shuffle(qnt)
    assert [r["question_id"] for r in qnt] != ids
    rows = {r["question_id"]: r for r in pair_rows(ref, qnt)}
    for k, i in enumerate(ids):
        assert (rows[i]["bf16_answer"], rows[i]["int4_answer"]) == (f"A bf16 {i}", f"B int4 {i}")
        assert rows[i]["bf16_margin"] == pytest.approx(0.1 * k) and rows[i]["int4_margin"] == pytest.approx(0.5 + 0.01 * k)


def test_pair_table_file_round_trips_line_breaks_and_non_ascii_text_in_any_locale(tmp_path):
    ref = [rec("1", "s1", True, "A", pred="A. Going ahead \u2014 \u201cstraight\u201d.\n\nSecond line, 3 \u00b0C.")]
    qnt = [q("1", "s1", False, "C", pred="C\n\nTurn left: na\u00efve caf\u00e9.")]
    rows = pair_rows(ref, qnt)
    path = tmp_path / "pairs.csv"
    later.write_pair_table(path, rows)
    with open(path, newline="", encoding="utf-8") as f:
        back = list(csv.DictReader(f))
    assert len(back) == 1 and list(back[0]) == PAIR_FIELDS
    assert (back[0]["bf16_answer"], back[0]["int4_answer"]) == (rows[0]["bf16_answer"], rows[0]["int4_answer"])
    # the file is UTF-8 even where the locale's encoding is ASCII
    code = ("import sys; from pathlib import Path; from qflip.later import write_pair_table, PAIR_FIELDS; "
            "row = dict.fromkeys(PAIR_FIELDS, ''); row['bf16_answer'] = 'na\\u00efve \\u2014 caf\\u00e9'; write_pair_table(Path(sys.argv[1]), [row])")
    env = {**ENV, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "ascii_locale.csv")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "na\u00efve \u2014 caf\u00e9" in (tmp_path / "ascii_locale.csv").read_bytes().decode("utf-8")


def test_pair_rows_carry_the_classification_of_the_primary_analysis():
    ref, qnt = four_classes()
    rows = pair_rows(ref, qnt)
    assert [r["flip"] for r in rows] == [p.flip for p in pair_records(ref, qnt)] == ["harmful", "beneficial", "neutral_change", "unchanged"]


def test_pair_rows_refuse_reversed_precisions():
    ref, qnt = four_classes()
    with pytest.raises(PairingError):
        pair_rows(qnt, ref)   # a reversed order would swap harmful and beneficial


def test_beneficial_rate_divides_by_the_bf16_incorrect_pairs():
    # BF16 wrong on three pairs, INT4 right on one of them; the two BF16-correct pairs are not in the denominator
    ref = [rec("1", "s1", False, "B"), rec("2", "s1", False, "B"), rec("3", "s2", False, "B"), rec("4", "s2", True, "A"), rec("5", "s2", True, "A")]
    qnt = [q("1", "s1", True, "A"), q("2", "s1", False, "B"), q("3", "s2", False, "C"), q("4", "s2", False, "B"), q("5", "s2", True, "A")]
    assert beneficial_rate(pair_records(ref, qnt)) == pytest.approx(1 / 3)


def test_beneficial_rate_is_undefined_without_bf16_incorrect_pairs():
    ref = [rec("1", "s1", True, "A"), rec("2", "s2", True, "A")]
    qnt = [q("1", "s1", True, "A"), q("2", "s2", False, "B")]
    assert beneficial_rate(pair_records(ref, qnt)) is None
    assert beneficial_rate([]) is None


def two_condition_pairs():
    """Three scenes with different numbers of questions, each under two conditions."""
    pairs = []
    sizes = {"s1": 1, "s2": 2, "s3": 3}
    for cond in ("clean", "Fog"):
        ref, qnt = [], []
        for scene, n in sizes.items():
            for i in range(n):
                qid = f"{scene}-{i}"
                wrong = (i + len(scene) + (cond == "Fog")) % 2 == 0
                ref.append(rec(qid, scene, not wrong, "B" if wrong else "A", condition=cond))
                qnt.append(q(qid, scene, wrong and i % 2 == 0, "A" if wrong and i % 2 == 0 else "C", condition=cond))
        pairs += pair_records(ref, qnt)
    return pairs, sizes


def test_scene_samples_keep_a_scene_whole_across_questions_and_conditions():
    pairs, sizes = two_condition_pairs()
    samples = list(scene_samples(pairs, n_boot=200, seed=3))
    assert len(samples) == 200
    for sample in samples:
        drawn = Counter((p.scene_token, p.condition) for p in sample)
        # as many scenes are drawn as exist, each with every question of both conditions
        assert sum(drawn[(s, "clean")] / n for s, n in sizes.items()) == len(sizes)
        for s, n in sizes.items():
            assert drawn[(s, "clean")] % n == 0 and drawn[(s, "clean")] == drawn[(s, "Fog")]
    # resampling with replacement: not every draw is the original set
    assert any(Counter(p.scene_token for p in s) != Counter(p.scene_token for p in pairs) for s in samples)


def test_bootstrap_stat_reproduces_the_primary_group_bootstrap():
    pairs, _ = two_condition_pairs()
    harmful_rate = lambda ps: summarize(ps).get("harmful_rate")  # noqa: E731
    assert bootstrap_stat(pairs, harmful_rate, n_boot=300, seed=7) == bootstrap_scenes(pairs, n_boot=300, seed=7)["harmful_rate"]


def test_bootstrap_stat_needs_two_scenes():
    ref = [rec("1", "s1", False, "B"), rec("2", "s1", False, "B")]
    qnt = [q("1", "s1", True, "A"), q("2", "s1", False, "B")]
    assert bootstrap_stat(pair_records(ref, qnt), beneficial_rate, n_boot=50, seed=0) is None


def test_beneficial_report_states_counts_rate_and_interval_for_an_assessed_group():
    pairs, _ = two_condition_pairs()
    r = beneficial_report("all", pairs, n_boot=200, seed=0, min_n=1, min_scenes=1)
    wrong = sum(not p.ref_correct for p in pairs)
    ben = sum(p.flip == "beneficial" for p in pairs)
    assert (r["label"], r["n"], r["scenes"], r["ref_incorrect"], r["beneficial"]) == ("all", len(pairs), 3, wrong, ben)
    assert r["beneficial_rate"] == pytest.approx(ben / wrong)
    lo, hi = r["ci95"]
    assert 0.0 <= lo <= r["beneficial_rate"] <= hi <= 1.0
    assert r["assessed"] is True and 0 < r["defined_draws"] <= 200


def test_beneficial_report_gives_no_interval_below_the_coverage_minimum():
    pairs, _ = two_condition_pairs()   # 12 pairs from 3 scenes
    r = beneficial_report("all", pairs, n_boot=200, seed=0, min_n=30, min_scenes=10)
    assert r["assessed"] is False and r["ci95"] is None and r["defined_draws"] is None
    assert "coverage" in r["reason"] and "12 questions from 3 scenes" in r["reason"]
    # the counts and the point estimate are still stated, as 05 does for an unassessed group
    assert r["beneficial_rate"] == pytest.approx(sum(p.flip == "beneficial" for p in pairs) / sum(not p.ref_correct for p in pairs))


def test_bootstrap_leaves_out_the_draws_without_a_bf16_incorrect_pair():
    # scene s1 holds the only BF16-incorrect pair; a draw made of s2 alone has no denominator
    ref = [rec("1", "s1", False, "B"), rec("2", "s2", True, "A"), rec("3", "s2", True, "A")]
    qnt = [q("1", "s1", True, "A"), q("2", "s2", True, "A"), q("3", "s2", False, "B")]
    pairs = pair_records(ref, qnt)
    r = beneficial_report("g", pairs, n_boot=400, seed=1, min_n=1, min_scenes=1)
    with_s1 = sum(any(p.scene_token == "s1" for p in s) for s in scene_samples(pairs, n_boot=400, seed=1))
    assert 0 < with_s1 < 400 and r["defined_draws"] == with_s1
    assert r["beneficial_rate"] == 1.0 and r["ci95"] == [1.0, 1.0]


def test_beneficial_report_is_undefined_when_bf16_is_never_incorrect():
    ref = [rec("1", "s1", True, "A"), rec("2", "s2", True, "A")]
    qnt = [q("1", "s1", True, "A"), q("2", "s2", False, "B")]
    pairs = pair_records(ref, qnt)
    r = beneficial_report("g", pairs, n_boot=100, seed=0, min_n=1, min_scenes=1)
    assert r["assessed"] is True and r["ref_incorrect"] == 0   # assessed is the coverage rule alone
    assert r["beneficial_rate"] is None and r["ci95"] is None and r["defined_draws"] == 0
    assert bootstrap_stat(pairs, beneficial_rate, n_boot=100, seed=0) is None


FINAL = ROOT / "results" / "final"
NEEDS = [ROOT / "data" / "drivebench-test.json", FINAL / "compare.json", FINAL / "bf16_clean.jsonl"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDS), reason="needs the annotations and the tracked final results")
def test_script_exports_the_final_pairs_without_touching_the_frozen_outputs(tmp_path):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in FINAL.iterdir() if p.is_file()}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "20_later_outputs.py"), "--out-dir", str(tmp_path)], cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in FINAL.iterdir() if p.is_file()} == before

    primary = json.loads((FINAL / "compare.json").read_text())["mcq"]
    with open(tmp_path / "pairs_export.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r_["question_id"], r_["condition"]) for r_ in rows]
    assert len(rows) == primary["overall"]["n"] == 1064 and len(set(keys)) == len(keys)
    flips = Counter(r_["flip"] for r_ in rows)
    assert {k: flips[k] for k in ("harmful", "beneficial", "neutral_change", "unchanged")} == {k: primary["overall"][k] for k in ("harmful", "beneficial", "neutral_change", "unchanged")}
    by_cond = Counter(r_["condition"] for r_ in rows)
    assert by_cond == {g["label"]: g["n"] for g in primary["groups"]["condition"]}
    assert all(r_["bf16_margin"] != "" and r_["int4_margin"] != "" and r_["bf16_answer"] and r_["int4_answer"] for r_ in rows)

    # every row against the two raw records it was built from, with the flip class recomputed here
    raw = {}
    for cond in by_cond:
        for prec in ("bf16", "int4"):
            with open(FINAL / f"{prec}_{cond}.jsonl") as f:
                raw[(prec, cond)] = {rec_["question_id"]: rec_ for rec_ in map(json.loads, f)}   # a retried question: the last record wins
    for r_ in rows:
        a, b = raw[("bf16", r_["condition"])][r_["question_id"]], raw[("int4", r_["condition"])][r_["question_id"]]
        assert (r_["bf16_answer"], r_["int4_answer"]) == (a["pred"], b["pred"])
        assert (float(r_["bf16_margin"]), float(r_["int4_margin"])) == (a["margin"], b["margin"])
        assert (r_["bf16_letter"], r_["int4_letter"], r_["reference"]) == (a["mcq_pred_strict"], b["mcq_pred_strict"], a["mcq_gt"])
        assert (r_["bf16_correct"], r_["int4_correct"]) == (str(bool(a["mcq_correct"])), str(bool(b["mcq_correct"])))
        assert r_["scene_token"] == a["scene_token"] == b["scene_token"] and int(r_["n_views"]) == a["n_views"] and f"{r_['task']}/{r_['format']}" == a["cell"]
        ac, bc = bool(a["mcq_correct"]), bool(b["mcq_correct"])
        expected = "harmful" if ac and not bc else "beneficial" if bc and not ac else "neutral_change" if a["mcq_pred_strict"] != b["mcq_pred_strict"] else "unchanged"
        assert r_["flip"] == expected

    rates = json.loads((tmp_path / "beneficial_rates.json").read_text())
    overall = rates["overall"]
    ref_incorrect = round(primary["overall"]["n"] * (1 - primary["overall"]["ref_acc"]))
    assert (overall["beneficial"], overall["ref_incorrect"]) == (primary["overall"]["beneficial"], ref_incorrect)
    assert overall["beneficial_rate"] == pytest.approx(primary["overall"]["beneficial"] / ref_incorrect)
    assert rates["settings"]["n_boot"] == primary_settings()["n_boot_group"] and rates["settings"]["seed"] == primary_settings()["seed"]
    assert sum(g["beneficial"] for g in rates["groups"]["condition"]) == overall["beneficial"]
    info = json.loads((tmp_path / "pairs_export.info.json").read_text())
    assert info["rows"] == 1064 and "later export" in info["label"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDS), reason="needs the annotations and the tracked final results")
def test_script_takes_no_input_files_so_its_final_analysis_label_cannot_be_wrong(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "20_later_outputs.py"), "results/dev/bf16_clean.jsonl", "results/dev/int4_clean.jsonl", "--out-dir", str(tmp_path)],
                       cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert r.returncode != 0
    assert not list(tmp_path.iterdir())


def primary_settings():
    d = json.loads((FINAL / "compare.json").read_text())
    return {"n_boot_group": d["n_boot_group"], "seed": d["seed"]}
