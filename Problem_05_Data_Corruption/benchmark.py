from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def corrupt(X,kind,level,seed=99):
    rng=np.random.default_rng(seed)
    Z=X.copy()
    j=rng.integers(0,X.shape[1],len(X))
    i=np.arange(len(X))
    if kind=='missing': Z[i,j]=np.nan
    elif kind=='outlier': Z[i,j]+=level*rng.choice([-1,1],len(X))
    elif kind=='drift': Z[:,0]+=np.linspace(level/len(X),level,len(X))
    elif kind=='noise': Z+=rng.normal(0,level,Z.shape)
    return Z

def fit(model,X,y=None,epochs=60,seed=42):
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    g=torch.Generator().manual_seed(seed)
    history=[]
    for _ in range(epochs):
        for idx in torch.randperm(len(X),generator=g).split(64):
            out=model(X[idx]); loss=nn.functional.mse_loss(out,X[idx]) if y is None else nn.functional.cross_entropy(out,y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    return history

def main():
    torch.set_num_threads(1); torch.manual_seed(42)
    df=pd.read_csv(ROOT/'dataset.csv'); cols=[f's{i}' for i in range(6)]
    def split(s):
        d=df[df.split==s]; return d[cols].to_numpy(),d.label.to_numpy()
    Xtr,ytr=split('train'); Xv,yv=split('val'); Xt,yt=split('test')
    sc=StandardScaler().fit(Xtr); Xtr,Xv,Xt=map(sc.transform,(Xtr,Xv,Xt))
    def tensor(x): return torch.tensor(x,dtype=torch.float32)
    clf=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,3))
    ae=nn.Sequential(nn.Linear(6,12),nn.ReLU(),nn.Linear(12,2),nn.Linear(2,12),nn.ReLU(),nn.Linear(12,6))
    h1=fit(clf,tensor(Xtr),torch.tensor(ytr,dtype=torch.long)); h2=fit(ae,tensor(Xtr))
    forest=IsolationForest(n_estimators=100,random_state=42,n_jobs=1).fit(Xtr)
    def score(Z,method):
        missing=~np.isfinite(Z).all(axis=1); z=np.nan_to_num(Z,nan=0,posinf=0,neginf=0)
        if method.startswith('AE'):
            with torch.no_grad(): s=((ae(tensor(z))-tensor(z))**2).mean(1).numpy().astype(float)
        elif method=='Z-score': s=np.abs(z).max(1)
        else: s=-forest.score_samples(z)
        if method!='AE only': s[missing]=1e6
        return s
    methods=['AE + missing check','AE only','Z-score','Isolation Forest']
    thresholds={m:np.quantile(score(Xv,m),.95) for m in methods}
    def predict(Z):
        with torch.no_grad(): return clf(tensor(np.nan_to_num(Z,nan=0))).argmax(1).numpy()
    clean_pred=predict(Xt); clean_acc=np.mean(clean_pred==yt)
    configs=[('missing',1),('outlier',3),('outlier',6),('drift',1),('drift',3),('noise',.5),('noise',2)]
    rows=[]; samples=[]
    for kind,level in configs:
        for seed in [99,100,101]:
            Z=corrupt(Xt,kind,level,seed); pred=predict(Z)
            for m in methods:
                start=time.perf_counter(); clean_s=score(Xt,m); bad_s=score(Z,m); elapsed=time.perf_counter()-start
                a=clean_s>thresholds[m]; b=bad_s>thresholds[m]
                truth=np.r_[np.zeros(len(a)),np.ones(len(b))]; flags=np.r_[a,b]; p,r,f,_=precision_recall_fscore_support(truth,flags,average='binary',zero_division=0)
                ok=~flags; correct=np.r_[clean_pred==yt,pred==yt]
                rows.append(dict(corruption=kind,level=level,seed=seed,method=m,clean_accuracy=clean_acc,corrupt_accuracy=np.mean(pred==yt),detection_accuracy=np.mean(flags==truth),precision=p,recall=r,f1=f,false_alarm=a.mean(),auc=roc_auc_score(truth,np.r_[clean_s,bad_s]),coverage=ok.mean(),accepted_accuracy=correct[ok].mean() if ok.any() else np.nan,corrupt_accepted_accuracy=(pred[~b]==yt[~b]).mean() if (~b).any() else np.nan,seconds=elapsed))
            if seed==99:
                d=pd.DataFrame(Z,columns=cols); d['label']=yt; d['corruption']=kind; d['level']=level; samples.append(d)
    results=pd.DataFrame(rows); results.to_csv(ROOT/'benchmark_results.csv',index=False)
    summary=results.groupby(['corruption','level','method'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index(); summary.to_csv(ROOT/'summary.csv',index=False)
    pd.concat(samples).to_csv(ROOT/'corrupted_test.csv',index=False)
    pd.DataFrame({'classifier_loss':h1,'autoencoder_loss':h2}).to_csv(ROOT/'training_history.csv',index=False)
    pd.DataFrame({'method':methods,'threshold':[thresholds[m] for m in methods]}).to_csv(ROOT/'thresholds.csv',index=False)
    torch.save({'classifier':clf.state_dict(),'autoencoder':ae.state_dict(),'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'thresholds':thresholds},ROOT/'models.pt')
    summary['case']=summary.corruption+' '+summary.level.astype(str)
    for metric in ['recall','f1','accepted_accuracy','coverage','auc']:
        ax=summary.pivot(index='case',columns='method',values=metric).plot.bar(figsize=(10,5)); ax.set_ylabel(metric); ax.set_ylim(0,1.05); plt.tight_layout(); plt.savefig(ROOT/f'{metric}.png',dpi=140); plt.close()
    s=summary[summary.method==methods[0]]; ax=s.set_index('case')[['clean_accuracy','corrupt_accuracy']].plot.bar(figsize=(9,5)); ax.set_ylim(0,1.05); plt.tight_layout(); plt.savefig(ROOT/'classification.png',dpi=140); plt.close()
    print(summary[summary.method==methods[0]][['case','clean_accuracy','corrupt_accuracy','recall','false_alarm','accepted_accuracy','coverage']].round(3).to_string(index=False))
    print(summary.groupby('method')[['recall','f1','auc','false_alarm']].mean().round(3))
if __name__=='__main__': main()
