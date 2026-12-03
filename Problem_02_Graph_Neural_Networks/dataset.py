import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def generate(seed=42):
    rng=np.random.default_rng(seed)
    n=600; d=8
    y=np.repeat(np.arange(3),200)
    centers=np.zeros((3,d)); centers[:,:3]=np.eye(3)*0.85
    X=centers[y]+rng.normal(0,1,(n,d))
    u,v=np.triu_indices(n,1)
    keep=rng.random(len(u))<np.where(y[u]==y[v],0.06,0.004)
    edges=np.column_stack((u[keep],v[keep]))
    split=np.empty(n,dtype='U5')
    for c in range(3):
        ids=rng.permutation(np.where(y==c)[0]); split[ids[:40]]='train'; split[ids[40:80]]='val'; split[ids[80:]]='test'
    nodes=pd.DataFrame(X,columns=[f'x{i}' for i in range(d)])
    nodes.insert(0,'node_id',np.arange(n)); nodes['label']=y; nodes['split']=split
    return nodes,pd.DataFrame(edges,columns=['source','target'])

if __name__=='__main__':
    nodes,edges=generate(); nodes.to_csv(ROOT/'nodes.csv',index=False); edges.to_csv(ROOT/'edges.csv',index=False)
    print(nodes.head()); print('Nodes:',len(nodes),'Edges:',len(edges)); print(nodes.split.value_counts())
    # Show a deterministic induced subgraph for readability.
    ids=np.concatenate([np.arange(c*200,c*200+35) for c in range(3)])
    rng=np.random.default_rng(7); angles=nodes.label.to_numpy()*2*np.pi/3
    pos=np.column_stack([np.cos(angles),np.sin(angles)])*2+rng.normal(0,.35,(600,2))
    fig,ax=plt.subplots(figsize=(8,6)); subset=set(ids)
    for u,v in edges.itertuples(index=False,name=None):
        if u in subset and v in subset: ax.plot(pos[[u,v],0],pos[[u,v],1],alpha=.25,color='gray',linewidth=.6)
    for c in range(3):
        ix=ids[nodes.label.to_numpy()[ids]==c]; ax.scatter(pos[ix,0],pos[ix,1],label=f'Community {c}',s=35)
    ax.legend(); ax.set_title('Induced subgraph: 105 of 600 nodes'); ax.axis('off'); fig.tight_layout(); fig.savefig(ROOT/'graph.png',dpi=160); plt.close(fig)
