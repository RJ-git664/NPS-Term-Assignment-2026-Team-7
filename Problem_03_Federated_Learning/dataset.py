import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from pathlib import Path

def generate():
    X,y=make_classification(n_samples=3000,n_features=10,n_informative=7,n_redundant=0,n_classes=3,n_clusters_per_class=1,class_sep=1.2,random_state=42)
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    rng=np.random.default_rng(42)
    iid=np.full(len(y),-1); non=np.full(len(y),-1)
    for c in range(3):
        ids=rng.permutation(tr[y[tr]==c])
        for k,group in enumerate(np.array_split(ids,5)): iid[group]=k
        weights=np.array([8 if k%3==c else 1 for k in range(5)],float)
        counts=rng.multinomial(len(ids),weights/weights.sum())
        for k,group in enumerate(np.split(ids,np.cumsum(counts)[:-1])): non[group]=k
    df=pd.DataFrame(X,columns=[f'x{i}' for i in range(10)])
    df['label']=y; df['split']='train'; df.loc[te,'split']='test'
    df['iid_client']=iid; df['non_iid_client']=non
    df.to_csv(Path(__file__).with_name('dataset.csv'),index=False)
    print(pd.crosstab(df.loc[tr,'non_iid_client'],df.loc[tr,'label']))
if __name__=='__main__': generate()
