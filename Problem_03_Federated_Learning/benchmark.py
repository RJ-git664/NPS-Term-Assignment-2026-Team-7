import copy,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
df=pd.read_csv(ROOT/'dataset.csv')
X=torch.tensor(df[[f'x{i}' for i in range(10)]].values,dtype=torch.float32)/3
y=torch.tensor(df.label.values,dtype=torch.long)
tr=np.flatnonzero(df.split=='train'); te=np.flatnonzero(df.split=='test')

def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(10,32),nn.ReLU(),nn.Linear(32,3))

def train(m,ids,epochs,seed):
    opt=torch.optim.SGD(m.parameters(),lr=.05)
    rng=np.random.default_rng(seed)
    m.train()
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(ids),int(np.ceil(len(ids)/64))):
            opt.zero_grad(); loss=nn.functional.cross_entropy(m(X[batch]),y[batch]); loss.backward(); opt.step()
    return m

def evaluate(m,noise=False):
    m.eval(); z=X[te]
    if noise: z=z+.15*torch.randn(z.shape,generator=torch.Generator().manual_seed(99))
    with torch.no_grad(): pred=m(z).argmax(1).numpy()
    p,r,f,_=precision_recall_fscore_support(y[te].numpy(),pred,average='macro',zero_division=0)
    return np.array([accuracy_score(y[te],pred),p,r,f])

def run(kind,partition,participants,rounds,local_epochs,seed):
    m=model(seed); clients=[np.flatnonzero(df[partition+'_client']==k) for k in range(5)]
    payload=sum(p.numel()*p.element_size() for p in m.parameters()); comm=0; curve=[]; rng=np.random.default_rng(seed); start=time.perf_counter()
    if kind=='central':
        for r in range(rounds):
            train(m,tr,local_epochs,seed+r); curve.append(evaluate(m)[0])
        scores=evaluate(m); noisy=evaluate(m,True)[0]
    elif kind=='independent':
        models=[copy.deepcopy(m) for _ in clients]
        for r in range(rounds):
            for k,ids in enumerate(clients): train(models[k],ids,local_epochs,seed+100*r+k)
            curve.append(np.mean([evaluate(a)[0] for a in models]))
        scores=np.mean([evaluate(a) for a in models],axis=0); noisy=np.mean([evaluate(a,True)[0] for a in models])
    else:
        for r in range(rounds):
            chosen=rng.choice(5,participants,replace=False); states=[]; sizes=[]
            for k in chosen:
                local=train(copy.deepcopy(m),clients[k],local_epochs,seed+100*r+int(k))
                states.append(local.state_dict()); sizes.append(len(clients[k]))
            m.load_state_dict({key:sum(s[key]*(n/sum(sizes)) for s,n in zip(states,sizes)) for key in states[0]})
            comm+=2*participants*payload; curve.append(evaluate(m)[0])
        scores=evaluate(m); noisy=evaluate(m,True)[0]
    return dict(accuracy=scores[0],precision=scores[1],recall=scores[2],f1=scores[3],noisy_accuracy=noisy,seconds=time.perf_counter()-start,communication_bytes=comm),curve

def main():
    configs=[('Central','central','iid',5,30,2),('Independent IID','independent','iid',5,30,2),('Independent non-IID','independent','non_iid',5,30,2),('FedAvg IID','fed','iid',5,30,2),('FedAvg non-IID','fed','non_iid',5,30,2),('FedAvg 60%','fed','non_iid',3,30,2),('FedAvg 20%','fed','non_iid',1,30,2),('FedAvg 10 rounds','fed','non_iid',5,10,2),('FedAvg 1 local epoch','fed','non_iid',5,30,1)]
    rows=[]; curves=[]
    for name,kind,part,k,r,e in configs:
        for seed in [42,43,44]:
            result,curve=run(kind,part,k,r,e,seed)
            rows.append(dict(configuration=name,seed=seed,**result))
            curves.extend(dict(configuration=name,seed=seed,round=i+1,accuracy=a) for i,a in enumerate(curve))
        print(name,flush=True)
    results=pd.DataFrame(rows); results.to_csv(ROOT/'benchmark_results.csv',index=False)
    summary=results.groupby('configuration',sort=False).agg(accuracy=('accuracy','mean'),accuracy_sd=('accuracy','std'),precision=('precision','mean'),recall=('recall','mean'),f1=('f1','mean'),noisy_accuracy=('noisy_accuracy','mean'),seconds=('seconds','mean'),communication_bytes=('communication_bytes','mean')).reset_index(); summary.to_csv(ROOT/'summary.csv',index=False)
    curves=pd.DataFrame(curves); curves.to_csv(ROOT/'convergence.csv',index=False)
    for col,title in [('accuracy','Test accuracy'),('communication_bytes','Federated model traffic (bytes)'),('noisy_accuracy','Noisy-input accuracy')]:
        plt.figure(figsize=(10,5)); plt.bar(summary.configuration,summary[col]); plt.xticks(rotation=35,ha='right'); plt.ylabel(title); plt.tight_layout(); plt.savefig(ROOT/(col+'.png'),dpi=150); plt.close()
    plt.figure(figsize=(9,5))
    for name,g in curves.groupby('configuration',sort=False):
        avg=g.groupby('round').accuracy.mean(); plt.plot(avg.index,avg,label=name)
    plt.xlabel('Round / baseline training block'); plt.ylabel('Test accuracy'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(ROOT/'convergence.png',dpi=150); plt.close()
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,part in zip(axs,['iid','non_iid']):
        pd.crosstab(df.loc[tr,part+'_client'],df.loc[tr,'label']).plot.bar(stacked=True,ax=ax); ax.set_title(part); ax.set_ylabel('Samples')
    fig.tight_layout(); fig.savefig(ROOT/'client_distribution.png',dpi=150); plt.close(fig)
    print(summary.to_string(index=False))
if __name__=='__main__': main()
