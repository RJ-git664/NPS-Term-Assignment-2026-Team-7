import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng=np.random.default_rng(42)
N=1000
x1=rng.uniform(-3,3,N)
x2=rng.uniform(-3,3,N)
noise=rng.normal(0,0.1,N)
y=np.sin(x1)+np.cos(x2)+noise
dataset=pd.DataFrame({'x1':x1,'x2':x2,'y':y})
dataset.to_csv('optimization_dataset.csv',index=False)
print(dataset.head())
fig=plt.figure(figsize=(8,6)); ax=fig.add_subplot(111,projection='3d')
s=ax.scatter(x1,x2,y,c=y,cmap='viridis',s=10)
ax.set(xlabel='Input x1',ylabel='Input x2',zlabel='Target y',title='Synthetic Nonlinear Regression Dataset')
fig.colorbar(s,ax=ax); fig.tight_layout(); fig.savefig('dataset.png'); plt.show()
