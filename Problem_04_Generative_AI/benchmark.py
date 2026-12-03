from pathlib import Path
import math,time
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset import RULES,PLACES,TIMES
ROOT=Path(__file__).resolve().parent
torch.manual_seed(42); torch.set_num_threads(1)
df=pd.read_csv(ROOT/'corpus.csv'); train=df[df.split=='train'].text.tolist(); test=df[df.split=='test'].text.tolist()
vocab=['<bos>','<eos>']+sorted(set(' '.join(train).split())); ids={w:i for i,w in enumerate(vocab)}
def encode(s): return [0]+[ids[w] for w in s.split()]+[1]
tr=torch.tensor([encode(s) for s in train]); te=torch.tensor([encode(s) for s in test])
class LM(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(len(vocab),24); self.gru=nn.GRU(24,48,batch_first=True); self.out=nn.Linear(48,len(vocab))
    def forward(self,x): return self.out(self.gru(self.emb(x))[0])
model=LM(); opt=torch.optim.Adam(model.parameters(),lr=.01); loss_fn=nn.CrossEntropyLoss()
def loss(data): return loss_fn(model(data[:,:-1]).reshape(-1,len(vocab)),data[:,1:].reshape(-1))
history=[]
for epoch in range(60):
    model.train()
    for batch in tr[torch.randperm(len(tr))].split(32):
        opt.zero_grad(); l=loss(batch); l.backward(); opt.step()
    model.eval()
    with torch.no_grad(): history.append({'epoch':epoch+1,'train_loss':loss(tr).item()})
with torch.no_grad(): test_ppl=math.exp(loss(te).item())
print('Vocabulary',len(vocab),'Parameters',sum(p.numel() for p in model.parameters()),'Test perplexity',test_ppl,flush=True)
pd.DataFrame(history).to_csv(ROOT/'training_history.csv',index=False)
torch.save({'state_dict':model.state_dict(),'vocab':vocab},ROOT/'model.pt')
@torch.no_grad()
def generate(method,T,k,rng):
    seq=[0,ids['the']]; nll=[]; ended=False
    for _ in range(12):
        logits=model(torch.tensor([seq]))[0,-1].clone(); base=logits.log_softmax(0); logits[0]=-torch.inf
        if method=='greedy': token=int(logits.argmax())
        else:
            logits=logits/T
            if k:
                values,index=logits.topk(k); masked=torch.full_like(logits,-torch.inf); masked[index]=values; logits=masked
            token=int(torch.multinomial(logits.softmax(0),1,generator=rng))
        nll.append(-float(base[token])); seq.append(token)
        if token==1: ended=True; break
    return [vocab[i] for i in seq[1:] if i!=1],ended,nll
def quality(w,ended):
    verbs={r[0] for r in RULES.values()}; objects={o for r in RULES.values() for o in r[1:]}
    syntax=bool(ended and len(w)==9 and w[0]=='the' and w[1] in RULES and w[2] in verbs and w[3]=='the' and w[4] in objects and w[5:7]==['in','the'] and w[7] in PLACES and w[8] in TIMES)
    semantic=bool(syntax and w[2]==RULES[w[1]][0] and w[4] in RULES[w[1]][1:])
    return syntax,semantic
configs=[('Greedy','greedy',1,0),('T=0.2','sample',.2,0),('T=0.5','sample',.5,0),('T=1.0','sample',1,0),('T=1.5','sample',1.5,0),('T=2.0','sample',2,0),('Top-k=2','sample',1,2),('Top-k=5','sample',1,5),('Top-k=5 T=1.5','sample',1.5,5)]
rows=[]; outputs=[]
for name,method,T,k in configs:
    for seed in [42,43,44]:
        rng=torch.Generator().manual_seed(seed); texts=[]; all1=[]; all2=[]; rep=[]; synt=[]; sem=[]; nll=[]; unseen=[]; ends=[]; start=time.perf_counter()
        for i in range(100):
            w,end,ls=generate(method,T,k,rng); s=' '.join(w); b=list(zip(w,w[1:])); a,c=quality(w,end)
            texts.append(s); all1.extend(w); all2.extend(b); rep.append(1-len(set(b))/len(b) if b else 0); synt.append(a); sem.append(c); nll.extend(ls); unseen.append(c and s not in train); ends.append(end)
            outputs.append(dict(configuration=name,seed=seed,sample=i,text=s,syntax_valid=a,semantic_valid=c,ended=end))
        rows.append(dict(configuration=name,seed=seed,unique=len(set(texts))/100,distinct1=len(set(all1))/len(all1),distinct2=len(set(all2))/max(1,len(all2)),repetition=np.mean(rep),syntax=np.mean(synt),semantic=np.mean(sem),novel_valid=np.mean(unseen),ended=np.mean(ends),base_nll=np.mean(nll),seconds=time.perf_counter()-start))
results=pd.DataFrame(rows); summary=results.groupby('configuration',sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
results.to_csv(ROOT/'benchmark_results.csv',index=False); summary.to_csv(ROOT/'summary.csv',index=False); pd.DataFrame(outputs).to_csv(ROOT/'generated_text.csv',index=False)
pd.DataFrame([{'test_perplexity':test_ppl,'vocab_size':len(vocab),'parameters':sum(p.numel() for p in model.parameters())}]).to_csv(ROOT/'model_metrics.csv',index=False)
for name,cols in [('diversity',['unique','distinct2']),('quality',['syntax','semantic','novel_valid']),('repetition',['repetition']),('likelihood',['base_nll'])]:
    ax=summary.set_index('configuration')[cols].plot.bar(figsize=(10,5)); ax.set_ylabel('Mean metric'); ax.set_title(name.title()); plt.xticks(rotation=35,ha='right'); plt.tight_layout(); plt.savefig(ROOT/f'{name}.png',dpi=150); plt.close()
plt.plot([h['epoch'] for h in history],[h['train_loss'] for h in history]); plt.xlabel('Epoch'); plt.ylabel('Cross-entropy'); plt.tight_layout(); plt.savefig(ROOT/'training.png',dpi=150); plt.close()
print(summary.round(4).to_string(index=False))
