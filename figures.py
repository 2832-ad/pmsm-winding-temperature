import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, json
from pathlib import Path
plt.rcParams.update({'font.family':'Times New Roman','font.size':8.7,'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':2,'ytick.major.size':2,'axes.labelpad':1,'legend.fontsize':8,'legend.frameon':False,'lines.linewidth':1.1,'xtick.major.pad':2,'ytick.major.pad':2})
B='#2266a4';O='#cd560e';G='#138571';K='#181c2c'
def fig(h=140):
 global f,a
 f,a=plt.subplots(figsize=(232/72,h/72));f.subplots_adjust(left=.165,right=.974,top=.86,bottom=25/h)
 a.grid(axis='y',color='#d7dbe0',lw=.4);a.set_axisbelow(True)
def save(i):
 f.savefig(f'plot{i}.png',dpi=400);plt.close(f)
def leg(n=2):
 a.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=n,handlelength=1.5,columnspacing=.95,handletextpad=.4,borderaxespad=0)
def bars(labels,values,yl,col,prec=2):
 x=np.arange(len(labels));a.bar(x,values,color=col,width=.63);a.set_xticks(x,labels);a.set_ylabel(yl);a.set_ylim(0,max(values)*1.21)
 for i,v in enumerate(values):a.text(i,v+max(values)*.025,f'{v:.{prec}f}',ha='center',size=8.5)
def pair(labels,x1,x2,yl,n1='Baseline',n2='With history',value=True):
 x=np.arange(len(labels));m=max(max(x1),max(x2));a.set_ylim(0,1.22*m)
 for z,col,label,off in [(x1,O,n1,-.18),(x2,B,n2,.18)]:
  a.bar(x+off,z,width=.36,color=col,label=label)
  if value:
   for i,v in enumerate(z):a.text(i+off,v+.02*m,f'{v:.2f}',ha='center',size=7.5)
 a.set_xticks(x,labels);a.set_ylabel(yl);leg()
def series(x,spec,yl,xl='Time (min)'):
 for vals,name,c,ls in spec:a.plot(x,vals,label=name,c=c,ls=ls)
 a.set(xlabel=xl,ylabel=yl,xlim=(x[0],x[-1]));leg(len(spec))
df=pd.read_csv('measures_v2.csv')
pr=pd.read_csv('test_predictions.csv')
ids=df.profile_id.to_numpy()
m=json.load(open('metrics.json'))
train=np.isin(ids,m['train_ids']);sizes=df.groupby('profile_id').size()
x=df.loc[train].copy();x['L']=(x.i_d**2+x.i_q**2)/1e4
x['speed']=x.motor_speed.abs()/1000
s=x[['coolant','speed','L']]; sm=s.groupby(x.profile_id,sort=False).ewm(halflife=240,adjust=False).mean().droplevel(0).sort_index()
r=x[x.profile_id==20].iloc[:120*120:12]; t=np.arange(len(r))*.1
fig(146);bars(['Training','Validation','Test'],[48,10,11],'Number of runs',[B,G,O],0);save(1)
fig(148);a.hist(sizes/120,bins=np.arange(0,421,60),color=B,ec='white');a.set(xlabel='Run duration (min)',ylabel='Number of runs',xticks=np.arange(0,421,60),xlim=(0,420));save(2)
fig(141);a.hist(x.stator_winding,bins=np.arange(10,151,5),color=G,ec='white',lw=.35,weights=np.ones(len(x))*100/len(x));a.set(xlabel='Winding temperature (°C)',ylabel='Training samples (%)',xlim=(10,150));save(3)
fig(144);series(t,[(r.stator_winding,'Winding',B,'-'),(r.coolant,'Coolant',O,'--')],'Temperature (°C)');save(4)
fig(146);a.plot(t,r.L,c=O);a.set(xlim=(0,120),xlabel='Time (min)',ylabel='Squared current (10⁴ A²)');save(5)
fig(144);a.scatter(x.L.iloc[::100],x.stator_winding.iloc[::100],s=1.1,alpha=.22,c=B,lw=0);a.set(xlabel='Squared current (10⁴ A²)',ylabel='Winding (°C)');save(6)
low=x[x.L<.1];print('low',len(low),low.stator_winding.quantile([.1,.5,.9]))
fig(139);a.hist(low.stator_winding,bins=np.arange(10,151,5),color=G,ec='white',lw=.4,weights=np.ones(len(low))*100/len(low));a.set(xlabel='Winding temperature (°C)',ylabel='Low-current samples (%)',xlim=(10,150));save(7)
fig(143);pair(['Coolant','Speed','Load'],s.corrwith(x.stator_winding).values,sm.corrwith(x.stator_winding).values,'Pearson correlation','Latest','Smoothed');save(8)
fig(145);series(t,[(r.L,'Latest',O,'-'),(sm.loc[r.index,'L'],'Smoothed',B,'-')],'Squared current (10⁴ A²)');save(9)
fig(171);z=np.arange(601)/60;series(z,[(2**(-z*60/h),lab,c,ls)for h,lab,c,ls in [(30,'30 s',O,':'),(120,'2 min',B,'-'),(600,'10 min',G,'--')]],'Relative weight','Age of reading (min)');save(10)
fig(150);bars(['30 s','2 min','10 min'],list(m['validation_mae'].values()),'Validation MAE (°C)',[B,G,B]);save(11)
fig(149);bars(['All','No coolant','No speed','No load'],[3.80192,4.80557,5.05842,11.41329],'Validation MAE (°C)',[G,B,B,O]);save(12)
fig(136);pair(['MAE','RMSE'],m['baseline'],m['history'],'Test error (°C)');save(13)
fig(137)
for name,col,label in [('baseline',O,'Baseline'),('history',B,'With history')]:
 v=np.sort(abs(pr[name]-pr.measured));a.plot(v,np.arange(1,len(v)+1)*100/len(v),c=col,label=label)
a.set(xlim=(0,35),ylim=(0,103),xlabel='Absolute error threshold (°C)',ylabel='Samples within limit (%)');leg();save(14)
per=pd.read_csv('by_run.csv')
fig(140);pair(per.run.tolist(),per.mae_base,per.mae_history,'MAE (°C)',value=False);a.set_xlabel('Test run identifier');a.tick_params(axis='x',labelsize=7.4);save(15)
for i,idx,start,end,inc,h in [(16,10,48,62,5,139),(17,15,0,110,15,144)]:
 r=pr[pr.profile_id==idx].iloc[start*120:end*120+1:inc];t=start+np.arange(len(r))*inc/120
 fig(h);series(t,[(r.measured,'Sensor',K,'-'),(r.baseline,'Baseline',O,'--'),(r.history,'With history',B,'-')],'Winding (°C)')
 if idx==10:a.axvline(55,color='grey',ls=':',lw=.8)
 else:a.axvspan(20,80,color=B,alpha=.08)
 save(i)

