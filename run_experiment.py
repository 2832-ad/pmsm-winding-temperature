"""Run with Python, NumPy and pandas. Pass measures_v2.csv as argument.
Public data: https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

path=Path(sys.argv[1]) if len(sys.argv)>1 else Path("measures_v2.csv")
df=pd.read_csv(path)
assert not df.isna().any().any()
ids=df.profile_id.to_numpy()
profiles=np.random.default_rng(42).permutation(np.unique(ids))
train,valid,test=[np.isin(ids,group) for group in np.split(profiles,[48,58])]
for split in (train,valid,test):
    print(split.sum(),np.unique(ids[split]))
y=df.stator_winding.to_numpy()
signals=pd.DataFrame(dict(coolant=df.coolant, speed=df.motor_speed.abs()/1000,
                           load=(df.i_d**2+df.i_q**2)/10000))
def history(seconds):
    # Sample interval 0.5 s. Start each run with the first reading.
    return signals.groupby(ids,sort=False).ewm(halflife=2*seconds,adjust=False).mean().droplevel(0).sort_index()
def predict(inputs):
    X=np.column_stack([np.ones(len(df)),inputs])
    coef=np.linalg.lstsq(X[train],y[train],rcond=None)[0]
    return X@coef
def metrics(pred,idx):
    e=pred[idx]-y[idx]
    return [float(np.abs(e).mean()),float(np.sqrt(np.mean(e*e)))]
base=predict(signals)
scores={}
for seconds in (30,120,600):
    pred=predict(pd.concat([signals,history(seconds)],axis=1))
    scores[seconds]=metrics(pred,valid)[0]
best=min(scores,key=scores.get)
print("Validation MAE",scores)
avg=history(best)
model=predict(pd.concat([signals,avg],axis=1))
print("Test metrics (MAE, RMSE)",metrics(base,test),metrics(model,test))
summary=[]
for i in np.unique(ids[test]):
    idx=ids==i
    summary.append([i,idx.sum(),*metrics(base,idx),*metrics(model,idx)])
print(pd.DataFrame(summary,columns=['run','rows','mae_base','rmse_base','mae_history','rmse_history']).round(3))
results=pd.DataFrame(dict(profile_id=ids,measured=y,baseline=base,history=model,load=signals.load,smoothed=avg.load))
results[test].to_csv('test_predictions.csv',index=False,float_format='%.6f')
pd.DataFrame(summary,columns=['run','rows','mae_base','rmse_base','mae_history','rmse_history']).to_csv('by_run.csv',index=False)
json.dump(dict(validation_mae=scores,half_life_s=best,train_ids=profiles[:48].tolist(),validation_ids=profiles[48:58].tolist(),test_ids=profiles[58:].tolist(),baseline=metrics(base,test),history=metrics(model,test)),open('metrics.json','w'),indent=2)

