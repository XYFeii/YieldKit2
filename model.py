import json,sys,joblib
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GroupKFold,KFold
from sklearn.metrics import mean_absolute_error,r2_score
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from functools import lru_cache
S,B='scaffold smiles','BB smiles'
gen=GetMorganGenerator(radius=2,fpSize=1024)
@lru_cache(None)
def canonical(s):
    mol=Chem.MolFromSmiles(s.strip())
    if not mol or not mol.GetNumAtoms(): raise ValueError(s)
    return Chem.MolToSmiles(mol)
@lru_cache(None)
def fp(s):
    return gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))
def prepare(k):
    if k=='SM':
        a=pd.read_excel('aap9112_Data_File_S1.xlsx')
        m=json.load(open('map.json'))
        d=a.iloc[:,[1,5,9,11,13,14]].copy()
        d.columns=[S,B,'Ligand','Base','Solvent','target_pct']
        for c in [S,B]: d[c]=d[c].map(m)
        d=d.fillna('NONE')
    else:
        d=pd.read_excel('Dreher_and_Doyle_input_data.xlsx',sheet_name='FullCV_01').rename(columns={'Aryl halide':S,'Output':'target_pct'})
        d[B]='Cc1ccc(N)cc1'
    return d[[S,B]+[c for c in d if c not in (S,B,'target_pct')]+['target_pct']]
def clean(d):
    d=d.copy()
    for c in d:
        if d[c].isna().any(): raise ValueError('missing '+c)
        d[c]=d[c].astype(str).str.strip()
        if c in [S,B]: d[c]=d[c].map(canonical)
    return d
def features(d,state=None):
    cat=d.iloc[:,2:]
    raw=np.hstack([np.stack(d[c].map(fp)) for c in [S,B]])
    if state is None:
        state=(OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(cat),np.ptp(raw,axis=0)>0)
    enc,mask=state
    return np.column_stack([raw[:,mask],enc.transform(cat)]),state
def fit(d,y):
    x,state=features(d)
    return RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=4).fit(x,y),state
def train(k,d):
    y=pd.to_numeric(d.pop('target_pct')).values
    if not ((0<=y)&(y<=100)).all():raise ValueError('target_pct outside 0–100')
    d=clean(d)
    out=d.assign(target_pct=y)
    out.to_csv(k+'_data.csv',index=False)
    d.head(5).to_csv(k+'_example.csv',index=False)
    rows=[]
    for name,g in [('random',None),('held_scaffold',d[S]),('held_BB',d[B]),('held_pair',d[S]+'|'+d[B])]:
        if g is not None and (g.nunique()<2 or (name=='held_pair' and d[B].nunique()==1)):continue
        folds=KFold(5,shuffle=True,random_state=42).split(d) if g is None else GroupKFold(min(5,g.nunique())).split(d,y,g)
        pred=np.zeros(len(d));base=pred.copy()
        for i,(t,v) in enumerate(folds):
            rf,state=fit(d.iloc[t],y[t])
            pred[v]=rf.predict(features(d.iloc[v],state)[0])
            base[v]=y[t].mean()
            out.loc[v,name+'_fold']=i
        out[name]=pred
        rows.append([name,mean_absolute_error(y,pred),r2_score(y,pred),mean_absolute_error(y,base)])
    scores=pd.DataFrame(rows,columns=['split','MAE_pp','R2','mean_baseline_MAE_pp'])
    print(k,scores,flush=True)
    scores.to_csv(k+'_metrics.csv',index=False)
    out.to_csv(k+'_oof.csv',index=False)
    joblib.dump((*fit(d,y),d.drop_duplicates()),k+'.joblib',compress=3)
def predict(k,path,dest):
    rf,state,ref=joblib.load(k+'.joblib')
    a=pd.read_csv(path)
    d=clean(a[ref.columns])
    for c in ref.columns[2:]:
        if not d[c].isin(ref[c]).all():raise ValueError('unknown '+c+' allowed '+str(ref[c].unique()))
    a['seen_pair']=pd.MultiIndex.from_frame(d[[S,B]]).isin(pd.MultiIndex.from_frame(ref[[S,B]]))
    a['seen_recipe']=pd.MultiIndex.from_frame(d).isin(pd.MultiIndex.from_frame(ref))
    a['prediction_pct']=rf.predict(features(d,state)[0])
    a.to_csv(dest,index=False)
if __name__=='__main__':
    if sys.argv[1]=='train':
        for k in ['SM','BH']:train(k,prepare(k))
    elif sys.argv[1]=='local':train('local',pd.read_csv(sys.argv[2]))
    elif sys.argv[1]=='predict':predict(*sys.argv[2:])
