import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)

def adjacency(n,edges):
    a=torch.eye(n)
    if len(edges):
        u,v=edges.T; a[u,v]=1; a[v,u]=1
    d=a.sum(1).rsqrt()
    return d[:,None]*a*d[None,:]

def drop_edges(edges,fraction,seed=123):
    rng=np.random.default_rng(seed)
    ids=rng.permutation(len(edges)); return edges[ids[:round(len(edges)*(1-fraction))]]

class Classifier(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        self.l1=nn.Linear(8,3 if kind=='Logistic' else 16)
        if kind!='Logistic': self.l2=nn.Linear(16,3)
    def forward(self,x,a):
        if self.kind=='Logistic': return self.l1(x)
        if self.kind=='GCN': return self.l2(a@torch.relu(self.l1(a@x)))
        return self.l2(torch.relu(self.l1(x)))

def metrics(y,p):
    pr,re,f1,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
    return dict(accuracy=accuracy_score(y,p),precision=pr,recall=re,f1=f1)

def run(kind,drop,seed,x,y,masks,edges):
    torch.manual_seed(seed)
    a=adjacency(len(x),drop_edges(edges,drop)); model=Classifier(kind)
    opt=torch.optim.Adam(model.parameters(),lr=.02,weight_decay=0.0005)
    loss_fn=nn.CrossEntropyLoss(); train,val,test=masks
    best=float('inf'); best_state=None; history=[]; start=time.perf_counter()
    for epoch in range(120):
        model.train(); opt.zero_grad(); logits=model(x,a); loss=loss_fn(logits[train],y[train]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            logits=model(x,a); vl=loss_fn(logits[val],y[val]).item(); tl=loss_fn(logits[train],y[train]).item(); history.append((tl,vl))
        if vl<best:
            best=vl; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}; best_epoch=epoch+1
    elapsed=time.perf_counter()-start; model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        p=model(x,a)[test].argmax(1).numpy(); shifted=adjacency(len(x),drop_edges(edges,.5,seed=999)); q=model(x,shifted)[test].argmax(1).numpy()
    result=dict(model=kind,edge_drop=drop,seed=seed,edges_retained=len(drop_edges(edges,drop)),parameters=sum(p.numel() for p in model.parameters()),seconds=elapsed,best_epoch=best_epoch,val_loss=best,**metrics(y[test].numpy(),p),shift_accuracy=accuracy_score(y[test].numpy(),q))
    return result,np.array(history),confusion_matrix(y[test].numpy(),p,labels=[0,1,2])

def main():
    nodes=pd.read_csv(ROOT/'nodes.csv'); edges=pd.read_csv(ROOT/'edges.csv').to_numpy(dtype=int)
    x=torch.tensor(nodes[[f'x{i}' for i in range(8)]].to_numpy(),dtype=torch.float32); y=torch.tensor(nodes.label.to_numpy(),dtype=torch.long)
    masks=[torch.tensor((nodes.split==s).to_numpy()) for s in ['train','val','test']]
    mean=x[masks[0]].mean(0); std=x[masks[0]].std(0); x=(x-mean)/std.clamp_min(1e-6)
    configs=[('Logistic',0),('MLP',0)]+[('GCN',d) for d in [0,.25,.5,.75,.9,1]]
    rows=[]; histories={}; matrices={}
    for kind,drop in configs:
        for seed in [42,43,44]:
            r,h,cm=run(kind,drop,seed,x,y,masks,edges); rows.append(r)
            if seed==42: histories[(kind,drop)]=h; matrices[(kind,drop)]=cm
    raw=pd.DataFrame(rows); raw.to_csv(ROOT/'benchmark_results.csv',index=False)
    summary=raw.groupby(['model','edge_drop'],sort=False).agg(accuracy=('accuracy','mean'),accuracy_sd=('accuracy','std'),precision=('precision','mean'),recall=('recall','mean'),f1=('f1','mean'),seconds=('seconds','mean'),shift_accuracy=('shift_accuracy','mean'),edges_retained=('edges_retained','first'),parameters=('parameters','first')).reset_index(); summary.to_csv(ROOT/'summary.csv',index=False); print(summary.round(4).to_string(index=False))
    fig,ax=plt.subplots(figsize=(9,5)); labels=[f'{r.model} {r.edge_drop:.0%}' for r in summary.itertuples()]; ax.bar(labels,summary.accuracy,yerr=summary.accuracy_sd,capsize=4); ax.set_ylim(0,1.08); ax.set_ylabel('Test accuracy'); ax.tick_params(axis='x',rotation=35); fig.tight_layout(); fig.savefig(ROOT/'accuracy.png',dpi=160); plt.close(fig)
    g=summary[summary.model=='GCN']; fig,ax=plt.subplots(); ax.errorbar(g.edge_drop*100,g.accuracy,yerr=g.accuracy_sd,marker='o',capsize=4); ax.set(xlabel='Edges removed (%)',ylabel='Test accuracy',ylim=(0,1.05)); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(ROOT/'edge_ablation.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots();
    for key in [('Logistic',0),('MLP',0),('GCN',0),('GCN',.75)]: ax.plot(np.arange(1,121),histories[key][:,1],label=f'{key[0]} {key[1]:.0%}')
    ax.set(xlabel='Epoch',ylabel='Validation cross-entropy'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'convergence.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(); cm=matrices[('GCN',0)]; im=ax.imshow(cm,cmap='Blues');
    for i in range(3):
        for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xlabel='Predicted label',ylabel='True label',xticks=range(3),yticks=range(3),title='Full GCN, seed 42'); fig.colorbar(im); fig.tight_layout(); fig.savefig(ROOT/'confusion_matrix.png',dpi=160); plt.close(fig)

if __name__=='__main__': main()
