import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

torch.set_num_threads(1)
torch.manual_seed(42)
df = pd.read_csv('optimization_dataset.csv')
X = df[['x1','x2']].to_numpy(dtype=np.float32)
y = df[['y']].to_numpy(dtype=np.float32)
Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=0.2,random_state=42)
Xtr, Xte, ytr, yte = map(torch.from_numpy,(Xtr,Xte,ytr,yte))
loss_fn = nn.MSELoss()

def make_model(width):
    torch.manual_seed(42)
    return nn.Sequential(nn.Linear(2,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))

def curvature(model):
    params = tuple(model.parameters())
    g = torch.autograd.grad(loss_fn(model(Xtr),ytr),params,create_graph=True)
    rng = torch.Generator().manual_seed(123)
    v = [torch.randn(p.shape,generator=rng) for p in params]
    dot = sum((a*b).sum() for a,b in zip(g,v))
    hv = torch.autograd.grad(dot,params)
    return (sum((a*b).sum() for a,b in zip(hv,v))/sum((b*b).sum() for b in v)).item()

def state_bytes(obj):
    if torch.is_tensor(obj):
        return obj.numel()*obj.element_size()
    if isinstance(obj,dict):
        return sum(state_bytes(v) for v in obj.values())
    if isinstance(obj,(list,tuple)):
        return sum(state_bytes(v) for v in obj)
    return 0

def run(width, method, history=10):
    model=make_model(width)
    if method=='GD':
        opt=torch.optim.SGD(model.parameters(),lr=0.05)
    elif method=='Adam':
        opt=torch.optim.Adam(model.parameters(),lr=0.01)
    else:
        opt=torch.optim.LBFGS(model.parameters(),lr=1.0,max_iter=5,history_size=history,line_search_fn='strong_wolfe')
    calls=0
    def closure():
        nonlocal calls
        opt.zero_grad()
        loss=loss_fn(model(Xtr),ytr)
        loss.backward()
        calls+=1
        return loss
    losses=[]; evaluations=[]; times=[]
    initial=curvature(model)
    start=time.perf_counter()
    for step in range(200):
        opt.step(closure)
        with torch.no_grad():
            losses.append(loss_fn(model(Xtr),ytr).item())
        evaluations.append(calls)
        times.append(time.perf_counter()-start)
    elapsed=time.perf_counter()-start
    with torch.no_grad():
        pred=model(Xte).numpy()
        mse=loss_fn(model(Xte),yte).item()
        rng=torch.Generator().manual_seed(99)
        noisy=Xte+0.2*torch.randn(Xte.shape,generator=rng)
        noisy_mse=loss_fn(model(noisy),yte).item()
    name=f'{width}-{method}'+(f'-h{history}' if method=='LBFGS' else '')
    reached=next((i+1 for i,l in enumerate(losses) if l<=0.03),None)
    result={'Model':name,'Parameters':sum(p.numel() for p in model.parameters()),'Train MSE':losses[-1],'Test MSE':mse,'MAE':mean_absolute_error(yte.numpy(),pred),'R2':r2_score(yte.numpy(),pred),'Seconds':elapsed,'Gradient calls':calls,'State KiB':state_bytes(opt.state)/1024,'Initial curvature':initial,'Final curvature':curvature(model),'Step to MSE 0.03':reached,'Noisy test MSE':noisy_mse}
    return result,(losses,evaluations,times)

results=[]; curves={}
for width,method,history in [(8,'GD',10),(8,'Adam',10),(8,'LBFGS',10),(32,'GD',10),(32,'Adam',10),(32,'LBFGS',10),(32,'LBFGS',1)]:
    result,curve=run(width,method,history)
    results.append(result); curves[result['Model']]=curve
results=pd.DataFrame(results)
results.to_csv('benchmark_results.csv',index=False)
print(results.round(5).to_string(index=False))
for index,label in [(0,'Outer step'),(1,'Gradient evaluations'),(2,'Elapsed seconds')]:
    plt.figure(figsize=(9,5))
    for name,(losses,evaluations,times) in curves.items():
        x=[range(1,len(losses)+1),evaluations,times][index]
        plt.plot(x,losses,label=name)
    plt.yscale('log'); plt.xlabel(label); plt.ylabel('Training MSE'); plt.legend(); plt.tight_layout(); plt.savefig(f'convergence_{index}.png'); plt.show()
