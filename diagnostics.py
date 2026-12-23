from pathlib import Path
import pandas as pd,numpy as np,json
import os
df=pd.read_csv('measures_v2.csv')
assert (df.profile_id.ne(df.profile_id.shift())).sum()==df.profile_id.nunique()
ids=df.profile_id.to_numpy()
profiles=np.random.default_rng(42).permutation(np.unique(ids))
train,valid,test=[np.isin(ids,group) for group in np.split(profiles,[48,58])]
y=df.stator_winding.to_numpy()
signals=pd.DataFrame(dict(coolant=df.coolant, speed=df.motor_speed.abs()/1000,load=(df.i_d**2+df.i_q**2)/10000))
def history(seconds):return signals.groupby(ids,sort=False).ewm(halflife=2*seconds,adjust=False).mean().droplevel(0).sort_index()
def pred(inputs):
 X=np.column_stack([np.ones(len(df)),inputs])
 coef=np.linalg.lstsq(X[train],y[train],rcond=None)[0]
 print('coefficients',coef.round(5))
 return X@coef
def metrics(p,mask):
 e=p[mask]-y[mask]
 return np.round([np.abs(e).mean(),np.sqrt(np.mean(e*e)),np.mean(e),*np.percentile(abs(e),[50,90,95,99,100]),np.mean(abs(e)<=5),np.mean(abs(e)<=10),1-e@e/np.sum((y[mask]-y[mask].mean())**2)],5)
avg=history(120)
base=pred(signals)
model=pred(pd.concat([signals,avg],axis=1))
pr=pd.read_csv('test_predictions.csv')
assert np.allclose(pr.history,model[test],atol=1e-6) and np.allclose(pr.baseline,base[test],atol=1e-6)
print('desc',pd.concat([signals,df.stator_winding],axis=1).loc[train].describe().round(2))
print('corr',pd.concat([signals,avg.add_prefix("avg_"),df.stator_winding],axis=1).loc[train].corr().round(3))
sizes=df.groupby('profile_id').size()
print(sizes.describe(),sizes.sum()/7200,df.isna().sum().sum())
for k in [train,valid,test]:
 print(k.sum(),np.percentile(y[k],[0,25,50,75,100]),np.mean(y[k]),np.mean(y[k]>=100))
 for p in [base,model]:print(metrics(p,k))
print('remove one filter validation:')
for j in range(3):
 p=pred(pd.concat([signals,avg.drop(columns=signals.columns[j])],axis=1))
 print(metrics(p,valid))
for i in [10,15]:
 mask=ids==i
 print('run',i,metrics(base,mask),metrics(model,mask))
 if i==15:
  J=np.where(mask)[0][20*120:80*120]
  print(len(J),np.mean(y[J]),np.mean(model[J]),np.mean(base[J]),np.mean(signals.load.to_numpy()[J]),np.mean(model[J]-y[J]),np.mean(model[J]<y[J]))
print('equal run',pd.read_csv('by_run.csv').mean())
for m in [test&(y>=100),test&(y<100),test&(ids!=15)]:
 print(m.sum(),metrics(base,m),metrics(model,m))
for j in [54,55,56]:
 i=np.where(ids==10)[0][120*j]
 print(j,signals.iloc[i].to_numpy(),avg.iloc[i].to_numpy(),base[i],model[i],y[i])
print('valid 120',metrics(model,valid))
print('length bins',np.histogram(sizes/120,[0,60,120,180,240,300,360,420])[0])

