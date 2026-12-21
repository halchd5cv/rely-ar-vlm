"""Run C48 on the C47 cohort, verifying all twelve historical arms per video."""
import json
import sys
import time
from functools import partial
from pathlib import Path

from research.visual_memory import c45, c46, c48_design as design

REFERENCES = json.loads(Path(__file__).with_name("c48_reference.json").read_bytes())


def probe(question, runtime, encoded, idx, profile):
    # token_relevance returns CPU arrays, synchronizing each prompt before timing ends.
    scores = []
    for name, text in (("question", question), ("generic", "Identify the people and events in this video.")):
        start = time.perf_counter()
        scores.append(c46.ev.pilot.token_relevance(text, runtime, *encoded, idx))
        profile[name+"_seconds"] = time.perf_counter()-start
    profile["tokens_per_pass"] = len(idx)
    return scores


compare = partial(c46.compare, design=design, references=REFERENCES, probe=probe)
audit = partial(c46.audit, design=design, references=REFERENCES)
reviewed = partial(c46.reviewed, design=design, references=REFERENCES)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        for name, value in zip(("summary", "blind_review"), audit(out)):
            if value != json.loads((out/(name+".json")).read_bytes()):
                raise ValueError("Audit mismatch "+name)
        print("C48 verified")
    elif len(sys.argv) == 4 and sys.argv[2] == "--review":
        c46.b.save(out/"reviewed.json", reviewed(out, Path(sys.argv[3])))
    elif len(sys.argv) == 2:
        import torch
        import transformers
        env = (torch.cuda.get_device_name(), str(torch.__version__), transformers.__version__)
        if env != ("NVIDIA RTX 6000D", "2.12.1+cu130", "5.24.1"):
            raise RuntimeError(f"C47 environment mismatch: {env}")
        summary = c45.run(out, compare, audit, "C48_COMMIT")
        print(summary["accuracy"], flush=True)
    else:
        raise ValueError("Unknown arguments")
