import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c60, c60_data as oracle


class OracleInputs(unittest.TestCase):
    def test_reuse_requires_same_frames(self):
        old = dict(logits=dict.fromkeys(c60.ARMS), sampling=dict(cached=[1], uniform=[2]))
        sample = dict(cached=[3], uniform=[2])
        self.assertEqual(set(c60.reusable(old, sample)), set(c60.ARMS)-{"cached","native"})
        self.assertEqual(set(c60.reusable(old, old["sampling"])), set(c60.ARMS)-{"native"})

    def test_unordered_candidates_and_ties(self):
        row = dict(question_id="q", choices=["A. 1. cut -> 2. stir", "B. 1. pour -> 2. cut"],
                   metadata=dict(required_timestamps=["0:01:000","0:02:000"],
                                 options_timestamps=[["0:01:000","0:02:000"],["0:02:000","0:01:000"]]))
        first = oracle.evidence(row)
        row["choices"].reverse()
        row["metadata"]["options_timestamps"].reverse()
        row["answer_index"] = 1
        self.assertEqual(oracle.evidence(row),first)
        self.assertEqual(first["ordered"],["cut","pour / stir"])
        self.assertEqual(len(first["targets"]),8)

    def test_nearest(self):
        self.assertEqual(oracle.nearest([10,20,30], [0,15,16,32]), [0,0,1,2])

    def test_native_decoder(self):
        import av
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            video = folder/"test.mp4"
            with av.open(str(video),"w") as out:
                stream = out.add_stream("mpeg4",rate=25)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for i in range(1024):
                    frame = av.VideoFrame.from_ndarray(np.full((32,32,3),i%255,dtype=np.uint8),format="rgb24")
                    for packet in stream.encode(frame):
                        out.mux(packet)
                for packet in stream.encode():
                    out.mux(packet)
            targets = [0, 40, 85, 41000]
            index = oracle.extract(video,folder,targets)
            self.assertEqual(index["native"], [0,1,2,1023])
            self.assertEqual(index["cached"], [0,0,1,511])
            self.assertTrue(all((folder/f"{i}.jpg").exists() for i in index["native"]))
