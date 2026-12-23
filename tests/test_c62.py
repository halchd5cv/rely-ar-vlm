import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research.visual_memory import c62 as m


class OrderLoss(unittest.TestCase):
    def test_paired_positions(self):
        orders = m.orders("q")
        self.assertEqual(orders,m.orders("q"))
        self.assertEqual(len(set(map(tuple,orders))),4)
        # Unequal token counts per block, including empty blocks.
        idx = np.array([0,3,119,120,240,241,15359])
        for order in orders:
            source,dest = m.layout(idx,order)
            np.testing.assert_array_equal(np.sort(source),idx)
            np.testing.assert_array_equal(source%120,dest%120)
            np.testing.assert_array_equal(np.asarray(order)[dest//120],source//120)
            self.assertTrue(np.all(np.diff(dest)>0))
        np.testing.assert_array_equal(m.layout(idx,orders[0])[1],idx)

    def test_packed_embeddings_and_positions(self):
        # CPU stand-in for torch indexing; the LM should see frames in 1,0 order.
        tensor = lambda x,device: np.asarray(x)
        torch = SimpleNamespace(as_tensor=tensor,ones_like=np.ones_like,bool=bool)
        feats = SimpleNamespace(device="cpu",index_select=lambda dim,i:i)
        model = SimpleNamespace(config=SimpleNamespace(video_token_id=9))
        ids = np.array([[1]+[9]*m.N+[2]])
        pos = np.tile(np.arange(m.N+2),(3,1,1))
        texts = [(ids,ids[0]==9,pos)]*5
        order = [1,0]+list(range(2,128))
        with patch.dict("sys.modules",torch=torch), patch.object(
                m.BM.base,"_run_lm_prefill_with_vis_embeds",
                return_value=(dict.fromkeys("ABCDE",1),0)) as run:
            scores = m.score((model,None,None,None),feats,texts,np.array([1,3,129]),order)
            self.assertEqual(np.shape(scores),(5,5))
            k = run.call_args.kwargs
            self.assertEqual(k["vis_embeds"].tolist(),[129,1,3])
            self.assertEqual(k["input_ids"].tolist(),[[1,9,9,9,2]])
            self.assertEqual(k["position_ids"][0,0].tolist(),[0,10,122,124,m.N+1])

    def test_single_masks(self):
        core = np.flatnonzero(np.arange(m.N)%60<9)[:2220]
        blind = np.arange(256)
        idx = m.single(np.arange(0,256,4),np.arange(m.N),core,blind,blind)
        masks = dict.fromkeys(m.ARMS,idx)
        masks["full"] = np.arange(m.N)
        m.check_masks(masks)
        self.assertTrue(np.isin(core,idx).all())
        with self.assertRaises(ValueError):
            m.check_masks(dict(masks,stem=idx[:-1]))

    def test_seed_and_rotation_weight(self):
        win = np.eye(5)
        lose = np.roll(win,1,axis=1)
        ordered,shuffled = m.metrics([win,win,lose,lose],"A")
        np.testing.assert_allclose(ordered,1)
        np.testing.assert_allclose(shuffled,1/3)
        self.assertAlmostEqual(m.metrics(np.ones((4,5,5)),"A")[0][0],.2)
        with self.assertRaises(ValueError):
            m.metrics([win,lose],"A")

    def test_interaction_sign_and_family(self):
        x = np.zeros((5,2,3))
        x[:,0] = .5
        x[0,0] = .75
        video = m.contrasts(x)
        s = m.summarize({str(i):[video] for i in range(9)},{"v":[1]})
        self.assertEqual(len(s["comparisons"]),5)
        diff = s["comparisons"]["full_effect-stc_effect"]
        self.assertEqual(diff["delta"],.25)
        self.assertEqual(diff["holm_p"],10/512)
        self.assertEqual(s["participant_losses"]["0"]["stem"],.25)
