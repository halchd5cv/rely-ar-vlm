import numpy as np
import pytest

from research.visual_memory import c20_localization as c, c27_budget as b


def test_masks_and_coordinates():
    seg = c.segments(15360,256)
    anchor = np.linspace(0,len(seg)-1,1900,dtype=int)
    plans = c.make_plans(seg,anchor)
    arms = c.schedule(seg,plans,False,budget_test=True)
    assert tuple(arms)[:2]==c.ENDPOINTS
    assert sum(len(s) for _,_,s in arms.values())==104
    for j,a in enumerate(c.ENDPOINTS):
        src,pos,_ = arms[a]
        for family in c.FAMILIES:
            seen = np.zeros(3500,int)
            for i in range(8):
                x,y,s = arms[f"{j}_drop_{family}_{i}"]
                assert s==(1,2,3) and len(x)==len(y)==3300
                keep = np.isin(pos,y)
                np.testing.assert_array_equal(src[keep],x)
                np.testing.assert_array_equal(pos[keep],y)
                expected = np.eye(8,dtype=int)[i]*200 if family=="local" else [25]*8
                np.testing.assert_array_equal(np.bincount(seg[pos[~keep]],minlength=8),expected)
                seen += ~keep
            np.testing.assert_array_equal(seen,~np.isin(pos,anchor))


def test_fixed_choice_over_rotations():
    x = np.zeros((2,8,3))
    x[0,:3] = np.eye(3)
    x[1,3:6] = np.eye(3)
    stats = b.metrics(x,np.zeros((2,1,3)))
    assert stats["best"]==pytest.approx(100/3)
    assert stats["shared_best"]==pytest.approx(100/6)
    assert stats["random"]==12.5 and stats["worst"]==0
    assert stats["affected_pct"]==100 and stats["change_pct"]==12.5


def test_reference_uses_eight_candidates():
    v = next(iter(c.REFERENCES))
    rows = []
    for j,a in enumerate(c.ENDPOINTS):
        for s in (1,2,3):
            rows.append(dict(question_id="q",arm=a,shift=s,correct=0))
            for i,k in np.ndindex(8,8):
                rows.append(dict(question_id="q",arm=f"{j}_drop_{i}_{k}",shift=s,correct=int(i==0)))
    local,spread = b.analyze_video(dict(video_id=v,rows=rows),reference25=True)
    assert local["best"]==100 and spread["best"]==12.5
    assert local["random"]==spread["random"]==12.5
