from model import *
rs=read(D/'channels.json')
models=read(P/'models.json')
pred=read(P/'predictions.json')
checked=0
for r,z in zip(rs,pred):
    if len(r['nodes'])>7:continue
    f=encode(r)
    p,m,pairs,a=distribution(f,*map(np.array,models[z['fold']]))
    n=m.shape[1]
    grid=np.array(list(itertools.product([0,1],repeat=n)))
    joint=np.tile(p,(len(grid),1))
    for i in range(n):
        v=a[:,i,grid[:,f['parent'][i]]].T if i in f['parent'] else a[:,i,0]
        joint*=np.where(grid[:,i,None],v,1-v)
    assert np.allclose(joint.sum(0),p)
    sets=[s for k in range(min(n,5)+1) for s in itertools.combinations(range(n),k)]
    for s,b in information(p,m,pairs,sets).items():
        idx=grid[:,s]@(2**np.arange(len(s)))
        q=np.zeros((2**len(s),len(p)))
        np.add.at(q,idx,joint)
        assert abs((q*np.log2(q/(q.sum(1,keepdims=True)*p))).sum()-b)<1e-9
        checked+=1
print('Verified subsets:',checked)
