import numpy as np
import pytest

from research.visual_memory import c20_localization as c, c25_deletion as d


def test_equal_deletion():
    seg = c.segments(15360,256)
    anchor = np.linspace(0,len(seg)-1,1900,dtype=int)
    plans = c.make_plans(seg,anchor)
    arms = c.schedule(seg,plans,False,True)
    groups = c.masks(seg,plans)
    for j,a in enumerate(c.ENDPOINTS):
        src,pos,_ = arms[a]
        for i,k in np.ndindex(8,8):
            drop = np.intersect1d(groups["local"][i],groups["spread"][k])
            x,y,s = arms[f"{j}_drop_{i}_{k}"]
            assert s==(1,2,3) and len(x)==len(y)==3475
            np.testing.assert_array_equal(x,np.delete(src,drop))
            np.testing.assert_array_equal(y,np.delete(pos,drop))
            assert np.isin(anchor,x).all()


def test_adaptive_ties():
    calls = []
    def fetch(a):
        calls.append(a)
        return [int(a in ("0_local_1","0_local_2","0_spread_3","1_local_2")),0,0,0]
    assert d.select(fetch)==dict(rows=[2],cols=[3],calls=20)
    assert calls[-3:]==[c.ENDPOINTS[1],"1_local_1","1_local_2"]
    assert d.select(lambda a:[0]*4)==dict(rows=list(range(8)),cols=list(range(8)),calls=34)


def test_gain_sign_and_positions(tmp_path):
    vid = next(v for v in c.REFERENCES if not c.REFERENCES[v][0])
    case = dict(video_id=vid,rows=[],selection={},deletion_seconds=1.)
    for q in "abc":
        case["selection"][q] = dict(rows=[0],cols=[0],calls=17,seconds=1.)
        for j,a in enumerate(c.ENDPOINTS):
            for s in range(4):
                case["rows"].append(dict(question_id=q,shift=s,arm=a,logits=[0]*4,correct=1,margin=1))
                if s==0:
                    for f in c.FAMILIES:
                        for i in range(8):
                            case["rows"].append(dict(question_id=q,shift=s,arm=f"{j}_{f}_{i}",
                                                     logits=[int(i==0),0,0,0]))
                else:
                    for i,k in np.ndindex(8,8):
                        val = int((i,k)!=(0,0))
                        case["rows"].append(dict(question_id=q,shift=s,arm=f"{j}_drop_{i}_{k}",
                                                 position_hash=str((i,k)),correct=val,margin=2*val-1))
    d.validate_deletion(case,"abc")
    stats = d.summarize([case],tmp_path)["dev24"]
    assert stats["correct_gain"]==pytest.approx(100)
    assert stats["margin_gain"]==pytest.approx(2)
    assert stats["correct_drop_random"]==pytest.approx(100*63/64)
    case["rows"][-1]["position_hash"]="wrong"
    with pytest.raises(ValueError,match="position"):
        d.validate_deletion(case,"abc")
