import json

import numpy as np
import pytest

from research.visual_memory import c5_residual_eval as e


def test_alignment_holds_question_fixed():
    values = np.arange(24).reshape(4, 3, 2)
    neighbors = np.roll(values, -1, axis=0) - 1
    for result in e.alignment_check(np.concatenate([values, neighbors], axis=1)).values():
        assert result == dict(mean_delta=1., wins=12, ties=0, questions=12)


@pytest.mark.skipif(not (e.c4.DATA / "c3_recovery_orig").exists(), reason="Local C3 archive needed")
def test_real_c3_geometry_and_oracle_with_mock_signals(tmp_path):
    gpu = e.gpu
    rng = np.random.default_rng(55)
    meta = dict(stage="c5", scores=gpu.SCORES, manifest_sha256=gpu.c3.a1.DEV32_MANIFEST_SHA256,
                positions="orig", precision="int4")
    (tmp_path / "run.json").write_text(json.dumps(meta))
    d = e.c4.DATA / "c3_recovery_orig"
    for i in range(32):
        name = f"video_{i+1:02}.npz"
        with np.load(d / name) as z, np.load(d / f"video_{(i+1)%32+1:02}.npz") as other:
            b = z["idx_cand_1900"]
            cm, fc = gpu.slots(int(z["grid"].prod())//4, b, str(z["video_id"]))
            x = rng.normal(size=(3, 16, 5))
            x[:, :, 2] = rng.uniform(size=16)
            np.savez_compressed(tmp_path / name, video_id=z["video_id"], question_ids=z["question_ids"],
                                neighbor_id=other["video_id"], neighbor_questions=other["question_ids"],
                                grid=z["grid"], backbone=b, common=cm, focal=fc, scores=x,
                                alignment=rng.normal(size=(6, 2)))
    report = e.analyze(tmp_path)
    for mode in e.c4.MODES:
        s = json.loads((e.c4.DATA / f"c3_recovery_{mode}/summary.json").read_text())
        assert np.isclose(report[mode]["metrics"]["oracle_gt"]["accuracy"], s["accuracy"]["conditional_gt"])
