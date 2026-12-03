from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LinearRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
WINDOW=12
CAPACITY=60
MIN_GREEN=0.15

def windows(a,h):
    features=np.column_stack([a/40,np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24)])
    return np.stack([features[i-WINDOW:i] for i in range(WINDOW,len(a))]),a[WINDOW:]

class LSTM(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn=nn.LSTM(4,32,batch_first=True); self.out=nn.Linear(32,2)
    def forward(self,x): return self.out(self.rnn(x)[0][:,-1])

def simulate(a,p,method):
    q=np.zeros(2); departed=0.; delay=0.; trace=[]
    for arrivals, forecast in zip(a,p):
        if method=='Fixed': g=0.5
        else:
            demand=q+(forecast if method=='LSTM adaptive' else 0)
            g=np.clip(demand[0]/max(demand.sum(),1e-9),MIN_GREEN,1-MIN_GREEN) if demand.sum()>0 else .5
        q+=arrivals
        served=np.minimum(q,CAPACITY*np.array([g,1-g])); q-=served
        departed+=served.sum(); delay+=q.sum()*5; trace.append(q.sum())
    return {'arrivals':a.sum(),'departures':departed,'throughput_pct':100*departed/a.sum(),'mean_queue':np.mean(trace),'max_queue':max(trace),'delay_vehicle_min':delay,'delay_per_arrival_min':delay/a.sum(),'final_queue':q.sum()},trace

def main():
    torch.manual_seed(42); torch.set_num_threads(1)
    df=pd.read_csv(ROOT/'dataset.csv'); a=df[['NS','EW']].to_numpy(); h=df.hour.to_numpy(); cut=int(.8*len(a))
    X,Y=windows(a,h); n=cut-WINDOW; tr=torch.tensor(X[:n],dtype=torch.float32); y=torch.tensor(Y[:n]/40,dtype=torch.float32)
    m=LSTM(); opt=torch.optim.Adam(m.parameters(),lr=.003); history=[]
    for epoch in range(20):
        for idx in torch.randperm(n).split(128):
            loss=((m(tr[idx])-y[idx])**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): history.append(float(((m(tr)-y)**2).mean()))
    pd.DataFrame({'epoch':np.arange(1,21),'loss':history}).to_csv(ROOT/'training_history.csv',index=False)
    lr=LinearRegression().fit(X[:n].reshape(n,-1),Y[:n]); rows=[]; controls=[]; traces={}
    for scenario,factor in [('Normal',1),('Light',.7),('Heavy',1.3),('NS surge',1),('EW surge',1)]:
        b=a.copy().astype(float); b[cut:]=np.round(b[cut:]*factor)
        if scenario=='NS surge': b[cut:,0]=np.round(b[cut:,0]*1.5)
        if scenario=='EW surge': b[cut:,1]=np.round(b[cut:,1]*1.5)
        xx,yy=windows(b,h); xx=xx[n:]; yy=yy[n:]
        with torch.no_grad(): pred=np.maximum(0,m(torch.tensor(xx,dtype=torch.float32)).numpy()*40)
        for name,p in [('Persistence',b[cut-1:-1]),('Linear regression',np.maximum(0,lr.predict(xx.reshape(len(xx),-1)))),('LSTM',pred)]:
            rows.append({'scenario':scenario,'model':name,'MAE':np.abs(p-yy).mean(),'RMSE':np.sqrt(((p-yy)**2).mean())})
        for method in ['Fixed','Queue only','LSTM adaptive']:
            result,trace=simulate(yy,pred,method); controls.append({'scenario':scenario,'controller':method,**result}); traces[(scenario,method)]=trace
        if scenario=='Normal':
            pd.DataFrame({'actual_NS':yy[:,0],'actual_EW':yy[:,1],'pred_NS':pred[:,0],'pred_EW':pred[:,1]}).to_csv(ROOT/'predictions.csv',index=False)
            plt.figure(figsize=(10,4)); plt.plot(yy[:288,0],label='Actual NS'); plt.plot(pred[:288,0],label='LSTM NS'); plt.legend(); plt.xlabel('5-minute interval'); plt.ylabel('Arrivals'); plt.tight_layout(); plt.savefig(ROOT/'forecast.png'); plt.close()
    f=pd.DataFrame(rows); c=pd.DataFrame(controls); f.to_csv(ROOT/'forecast_results.csv',index=False); c.to_csv(ROOT/'control_results.csv',index=False)
    for metric in ['mean_queue','delay_per_arrival_min','throughput_pct']:
        c.pivot(index='scenario',columns='controller',values=metric).plot.bar(figsize=(9,5)); plt.ylabel(metric); plt.tight_layout(); plt.savefig(ROOT/(metric+'.png')); plt.close()
    plt.plot(history); plt.xlabel('Epoch'); plt.ylabel('Scaled training MSE'); plt.tight_layout(); plt.savefig(ROOT/'training.png'); plt.close()
    torch.save(m.state_dict(),ROOT/'model.pt'); print(f.round(3).to_string(index=False)); print(c.round(3).to_string(index=False))
if __name__=='__main__': main()
