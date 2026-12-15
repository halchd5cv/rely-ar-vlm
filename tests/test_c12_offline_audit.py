import json
from pathlib import Path

import pytest

from research.visual_memory import c12_offline_audit as c12


def test_transition_stats_and_overlap():
    ref = {("v1", "1"): 1, ("v1", "2"): 1, ("v2", "1"): 0, ("v2", "2"): 0}
    a = {("v1", "1"): 0, ("v1", "2"): 1, ("v2", "1"): 1, ("v2", "2"): 0}
    b = {("v1", "1"): 0, ("v1", "2"): 0, ("v2", "1"): 0, ("v2", "2"): 0}
    st = c12.transition_stats(ref, a)
    assert st["broken"] == 1 and st["broken_rate_pct"] == 50.0
    assert st["corrected"] == 1 and st["corrected_rate_pct"] == 50.0
    ov = c12.pairwise_broken_overlap({"a": a, "b": b}, ref, methods=("a", "b"))
    assert ov == [
        {
            "method_a": "a",
            "method_b": "b",
            "broken_a": 1,
            "broken_b": 2,
            "both_broken": 1,
            "union": 2,
            "jaccard": 0.5,
        }
    ]


def test_build_c12_audit_matches_local_archives(tmp_path):
    if not c12.RUN42_DIR.exists():
        pytest.skip("Local Run 42 archives unavailable")
    payload = c12.build_c12_audit(tmp_path)
    assert (tmp_path / "methods.csv").exists()
    assert (tmp_path / "broken_overlap.csv").exists()
    assert (tmp_path / "questions_96q.csv").exists()
    assert (tmp_path / "SHA256SUMS").exists()
    by_m = {r["method"]: r for r in payload["methods"]}
    assert by_m["cand_merge"]["acc_96q_pct"] == 54.17
    assert by_m["cand_merge"]["broken_vs_full_orig"] == 9
    assert by_m["cand_merge"]["corrected_vs_full_orig"] == 16
    assert sum(payload["core4_broken_consensus_full_orig"].values()) == 45
    assert sum(payload["core4_broken_consensus_full_pos58"].values()) == 62
