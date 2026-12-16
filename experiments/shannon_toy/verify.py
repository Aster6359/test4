"""Exact toy distributions for one fixed question Q. No training or external packages."""
from collections import Counter
from itertools import product, combinations
from math import log2, isclose
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent

def dist(fn, n):
    counts = Counter(fn(*x) for x in product((0, 1), repeat=n))
    return {row: count / 2**n for row, count in counts.items()}

def marginal(p, keys):
    out = Counter()
    for row, prob in p.items():
        out[tuple(row[i] for i in keys)] += prob
    return out

def entropy(p, *keys):
    return -sum(v*log2(v) for v in marginal(p, keys).values() if v) + 0.0

def conditionally_independent(p):
    # Replace p(t,a,b) with p(t,a)*p(t,b)/p(t), keeping both single channels.
    pt = marginal(p, [0])
    ta, tb = marginal(p, [0,1]), marginal(p, [0,2])
    return {(t,a,b): x*y/pt[t,] for (t,a),x in ta.items()
            for (u,b),y in tb.items() if t == u}

def metrics(p):
    assert isclose(sum(p.values()), 1) and min(p.values()) >= 0
    t,a,b,ta,tb,ab,tab = [entropy(p,*ix) for ix in
        [(0,), (1,), (2,), (0,1), (0,2), (1,2), (0,1,2)]]
    ia, ib, joint = t+a-ta, t+b-tb, t+ab-tab
    cb, ca = ta+ab-a-tab, tb+ab-b-tab
    dep, residual = a+b-ab, ta+tb-t-tab
    assert min(ia,ib,ca,cb,dep,residual) >= -1e-10
    assert isclose(joint, ia+cb, abs_tol=1e-10)
    assert isclose(joint, ib+ca, abs_tol=1e-10)
    assert isclose(cb-ib, residual-dep, abs_tol=1e-10)
    return dict(H_T=t,H_A=a,H_B=b,H_AB=ab,H_TAB=tab,H_T_given_A=ta-a,
                H_T_given_B=tb-b,H_T_given_AB=tab-ab,I_T_A=ia,I_T_B=ib,
                I_T_AB=joint,I_T_B_given_A=cb,I_T_A_given_B=ca,
                I_A_B=dep,I_A_B_given_T=residual,net_synergy=cb-ib)

def save(name, rows):
    with (ROOT/name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run():
    cases = {
        'duplicate': dist(lambda u: (u,u,u),1),
        'complement': dist(lambda u,v: ((u,v),u,v),2),
        'partial': dist(lambda u,v,w: ((u,v,w),(u,v),(v,w)),3),
        'xor': dist(lambda u,v: (u^v,u,v),2),
        'noise': dist(lambda u,v,w: (u,v,w),3)}
    expected = [(1,1,1,0),(1,1,2,1),(2,2,3,1),(0,0,1,1),(0,0,0,0)]
    rows, probs = [], []
    for (case,p), target in zip(cases.items(),expected):
        probs.extend(dict(case=case,T=t,A=a,B=b,probability=v) for (t,a,b),v in p.items())
        m = metrics(p)
        assert tuple(m[k] for k in ('I_T_A','I_T_B','I_T_AB','I_T_B_given_A')) == target
        proj = metrics(conditionally_independent(p))
        assert proj['net_synergy'] <= 1e-10
        assert all(proj[k] == m[k] for k in ('I_T_A','I_T_B'))
        assert proj['I_T_AB'] == (0 if case=='xor' else m['I_T_AB'])
        rows.append(dict(case=case,**m,independent_model_I_T_AB=proj['I_T_AB']))
    save('metrics.csv',rows)
    save('probabilities.csv',probs)
    # Add a weak but informative node C, a 25% error copy of T.
    p = dist(lambda a,b,x,y: (a^b,a,b,a^b^(x&y)),4)
    def score(s):
        return entropy(p,0)+entropy(p,*s)-entropy(p,0,*s)
    options = [(i,) for i in (1,2,3)] + list(combinations((1,2,3),2))
    scores = {''.join(' ABC'[i] for i in s): score(s) for s in options}
    assert scores['A']==scores['B']==0 and scores['AB']==1
    assert 0 < scores['C'] < 1 and all(isclose(scores[k],scores['C']) for k in ('AC','BC'))
    save('budget.csv',[dict(nodes=k,bits=v) for k,v in scores.items()])
    print('All five distributions and budget checks passed.',scores)

if __name__ == '__main__':
    run()
