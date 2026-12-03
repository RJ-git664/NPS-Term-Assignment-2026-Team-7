from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT = Path(__file__).resolve().parent

def generate(n=3000, seed=42, noise=0.18):
    rng = np.random.default_rng(seed)
    y = rng.integers(0,3,n)
    z = rng.normal(0,0.45,(n,2)) + np.array([[-1.5,0],[1.5,0],[0,1.8]])[y]
    W = np.array([[1,.2],[.3,1],[.8,-.6],[-.5,.9],[1,1],[-.7,-.4]])
    X = z @ W.T + rng.normal(0,noise,(n,6))
    train, rest = train_test_split(np.arange(n),test_size=.4,stratify=y,random_state=seed)
    val,test = train_test_split(rest,test_size=.5,stratify=y[rest],random_state=seed)
    df = pd.DataFrame(X,columns=[f's{i}' for i in range(6)])
    df['label']=y
    df['split']='train'
    df.loc[val,'split']='val'
    df.loc[test,'split']='test'
    df.to_csv(ROOT/'dataset.csv',index=False)
    print(df.groupby('split').size())
if __name__=='__main__': generate()
