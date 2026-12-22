import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
from research.visual_memory import c49 as m, c49_design as d


class TestLearned(unittest.TestCase):
    def test_pilot_uses_frozen_questions_and_disjoint_videos(self):
        split = {f"v{i}": {"frames": str(i), "ids": {f"q{i}": "other"}} for i in range(17)}
        groups = {vid: [{"id":"excluded"}, {"id":next(iter(entry["ids"]))}]
                  for vid, entry in split.items()}
        with patch.object(m, "SPLIT", split), patch.object(m.data, "candidates", return_value=groups):
            train, held = m.pilot_split(b"")
            self.assertEqual((len(train),len(held)), (8,8))
            self.assertEqual(len({entry["video"] for entry in train+held}), 16)
            self.assertTrue(all(entry["items"][0]["id"] != "excluded" for entry in train+held))
            self.assertEqual(m.pilot_split(b""), (train, held))

    def test_resume_tar_across_parts(self):
        import tarfile
        import tempfile
        from pathlib import Path
        from research.visual_memory import c49_stream as stream

        payload = np.random.default_rng(49).bytes(1000000)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as archive:
            for i in range(23):
                info = tarfile.TarInfo(str(i))
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        raw = buf.getvalue()
        chunks = {"a":raw[:17000000], "b":raw[17000000:]}
        parts = [(k,len(v)) for k,v in chunks.items()]

        def fetch(path, size, start, length):
            return chunks[path][start:start+length]

        with tempfile.TemporaryDirectory() as tmp, patch.object(stream,"fetch",side_effect=fetch):
            for attempt in range(2):
                reader = stream.Reader(parts, Path(tmp))
                seen = reader.state.get("seen", {}).get("v", [])
                if attempt:
                    self.assertGreater(reader.initial, 0)
                    self.assertGreater(len(seen), 0)
                try:
                    with tarfile.open(fileobj=reader,mode="r|",bufsize=stream.MIB) as archive:
                        for member in archive:
                            reader.save(member, [], {"v":seen})
                            if not attempt and reader.path.exists():
                                break
                            self.assertEqual(int(member.name),len(seen))
                            self.assertEqual(archive.extractfile(member).read(),payload)
                            seen.append(int(member.name))
                finally:
                    reader.close()
            self.assertEqual(seen,list(range(23)))

    def test_target_alignment(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires the AutoDL PyTorch environment")
        proc = Mock()
        proc.tokenizer.encode.return_value = [1, 2, 0]
        emb = torch.tensor([[[2.], [0.]]])
        coords = torch.arange(2).reshape(1,1,2).expand(3,1,2)

        def forward(inputs_embeds, position_ids, use_cache):
            self.assertEqual(inputs_embeds.flatten().tolist(), [2,0,1,2])
            self.assertEqual(position_ids.tolist(), [[[0,1,2,3]]]*3)
            return Mock(last_hidden_state=inputs_embeds)

        sub = dict(language_model=forward, embed_tokens=lambda ids:ids.unsqueeze(-1).float(),
                   lm_head=lambda x:torch.eye(3)[(x[:,:,0].long()+1)%3])
        with patch.object(m.ev, "answer_inputs", return_value=(emb,coords)):
            value = m.likelihood(dict(question="q",reference="a"), (None,proc,sub,None), None, None)
        self.assertAlmostEqual(value, 1-np.log(np.e+2), places=6)

    def test_split(self):
        rows = [{"id":str(i)} for i in range(4)]
        cohort = [dict(video=v, frames=v, items=rows[i:i+2]) for i,v in [(0,"a"), (2,"b")]]
        with patch.object(m.data, "TARGET", 2), patch.object(m.data, "candidates",
                return_value={"a":rows, "b":rows[2:]}):
            self.assertEqual(m.split(cohort, b""), (cohort[:1], cohort[1:]))
            for other in (dict(cohort[1], frames="a"), dict(cohort[1], video=next(iter(m.SPLIT))),
                          dict(cohort[1], items=rows[:2])):
                with self.assertRaises(ValueError):
                    m.split([cohort[0], other], b"")

    def test_parts(self):
        def get(url, **kwargs):
            self.assertEqual(kwargs["headers"]["Range"], "bytes=0-1")
            return Mock(status_code=206, headers={"Content-Range":"bytes 0-1/2"},
                        raw=io.BytesIO(url[-1:].encode()*2))
        with patch.object(m.data.requests, "get", side_effect=get):
            stream = m.data.Stream([(k,2) for k in "abc"])
            self.assertEqual(b"".join(stream.read(3) for _ in range(4)), b"aabbcc")
            self.assertEqual(stream.offset, 6)

    def test_center_and_ablate(self):
        x = np.random.default_rng(1).normal(size=(60,9,7))
        y = x[:,:,2]-x[:,:,3]
        models = d.fit(list(zip(x,y)))
        shifted = d.fit(list(zip(x,y+np.arange(60)[:,None])))
        np.testing.assert_allclose(models["learned"], shifted["learned"])
        self.assertGreater(models["learned"][2], .8)
        self.assertLess(models["learned"][3], -.8)
        for name, cols in d.COLUMNS.items():
            for j in set(range(7))-set(cols):
                self.assertEqual(models[name][j], 0)
        y[0,0] = np.nan
        with self.assertRaises(ValueError):
            d.fit(list(zip(x,y)))

    def test_replay(self):
        rng = np.random.default_rng(49)
        x = rng.normal(size=(256,60,8)).astype(np.float32)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        mean = x.mean(axis=1)
        q = "lvs0001"
        plan = dict(sim=mean@mean.T, priority=rng.random(15360), core=np.arange(0,13320,6),
                    stc=np.arange(3500),salience={q:rng.random(256),"blind":rng.random(256)})
        options = dict(features=x, probe=lambda idx:rng.normal(0,.1,(2,len(idx))))
        masks, grids, history = d.Selector().masks(plan,q,**options)
        again, _, _ = d.Selector().masks(plan,q,trace=history)
        for k,idx in masks.items():
            np.testing.assert_array_equal(idx, again[k])
            np.testing.assert_array_equal(idx//60, masks["trial0"]//60)
        self.assertEqual(len(masks), 9)
        models = {k:[0.]*7 for k in d.COLUMNS}
        models["learned"][2] = 1.
        sel = d.Selector(models)
        result, _, trace = sel.masks(plan,q,**options)
        replay, _, _ = sel.masks(plan,q,trace=trace)
        self.assertEqual(set(result),set(d.ARMS))
        for k in result:
            np.testing.assert_array_equal(result[k],replay[k])
        single = masks["trial0"]
        np.testing.assert_array_equal(result["without_query"],single)
        self.assertGreater(sum(trace["learned_counts"]),0)
        for k in (d.PRIMARY,d.CONTROL):
            np.testing.assert_array_equal(result[k]//60,single//60)
            added = np.setdiff1d(result[k],single)
            np.testing.assert_array_equal(np.bincount(added//60,minlength=256)[grids],trace["learned_counts"])
        trace["learned_counts"][0] += 1
        with self.assertRaises(ValueError):
            sel.masks(plan,q,trace=trace)
