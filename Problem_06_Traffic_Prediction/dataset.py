from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def generate(days=30, seed=42):
    rng=np.random.default_rng(seed)
    t=np.arange(days*288)
    h=(t%288)/12
    peak=lambda c: np.exp(-0.5*((h-c)/1.7)**2)
    ns=(5+32*peak(8)+13*peak(18))*(1+0.12*np.sin(t/288*2*np.pi/7))
    ew=(5+12*peak(8)+32*peak(18))*(1+0.12*np.sin(t/288*2*np.pi/7))
    df=pd.DataFrame({'step':t,'hour':h,'NS':rng.poisson(ns),'EW':rng.poisson(ew)})
    df.to_csv(ROOT/'dataset.csv',index=False)
    return df
if __name__=='__main__': print(generate().head())
