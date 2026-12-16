import sys,joblib
import numpy as np,pandas as pd
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import Descriptors as D,rdPartialCharges
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.preprocessing import OneHotEncoder
from model import S,B,clean,fp,canonical
T='target_pct'
nums=['temperature_C','time_h','concentration_M','catalyst_eq']
cats=['Ligand','Base','Additive','Solvent','Catalyst','reagent1','reagent2']
@lru_cache(None)
def site(s,role):
    m=Chem.MolFromSmiles(s)
    pattern={'E':'[c]-[Cl,Br,I,$(OS(=O)(=O)C(F)(F)F)]','N':'[NH2]-[c]','B':'[c]-[#5]'}[role]
    hits=m.GetSubstructMatches(Chem.MolFromSmarts(pattern))
    if len(hits)!=1:return None
    i,j=hits[0]
    rdPartialCharges.ComputeGasteigerCharges(m)
    at=m.GetAtomWithIdx(i)
    x=[D.MolWt(m),D.MolLogP(m),D.TPSA(m),D.NumHAcceptors(m),D.NumHDonors(m),D.NumRotatableBonds(m),
       at.GetDoubleProp('_GasteigerCharge'),sum(n.GetAtomicNum()!=6 for n in at.GetNeighbors()),
       m.GetAtomWithIdx(j).GetAtomicNum()]
    if role=='B':x.extend([int(m.GetAtomWithIdx(j).IsInRing()),m.GetAtomWithIdx(j).GetFormalCharge()])
    return m,i,j,np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
@lru_cache(None)
def pair(a,b,k):
    r='B' if k=='SM' else 'N'
    options=[(site(u,'E'),site(v,r),u,v) for u,v in [(a,b),(b,a)] if site(u,'E') and site(v,r)]
    if len(options)!=1:raise ValueError('Cannot assign unique aromatic coupling sites: '+a+' '+b)
    (m,i,j,x),(n,l,h,y),u,v=options[0]
    p=Chem.RWMol(Chem.CombineMols(m,n))
    p.RemoveBond(i,j)
    if r=='B':p.RemoveBond(l+m.GetNumAtoms(),h+m.GetNumAtoms())
    p.AddBond(i,l+m.GetNumAtoms(),Chem.BondType.SINGLE)
    frag=next(f for f in Chem.GetMolFrags(p) if i in f)
    prod=canonical(Chem.MolFragmentToSmiles(p,atomsToUse=list(frag)))
    delta=fp(prod).astype(float)-fp(u)-fp(v)
    return prod,np.r_[x,y,fp(u),fp(v),delta]
def encode(d,k,state=None):
    raw=np.stack([pair(a,b,k)[1] for a,b in zip(d[S],d[B])])
    cat=d[[c for c in d if c in cats]]
    num=d[[c for c in d if c in nums]].astype(float).values
    if not np.isfinite(num).all():raise ValueError('invalid numeric input')
    if state is None:state=(np.ptp(raw,axis=0)>0,OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(cat))
    mask,enc=state
    return np.column_stack([raw[:,mask],enc.transform(cat),num]),state
def fit(d,y,k):
    x,state=encode(d,k)
    rf=ExtraTreesRegressor(n_estimators=80,random_state=42,n_jobs=4,max_features=0.65)
    return rf.fit(x,y),state
def train(k,local=None):
    name=k if local is None else 'local_'+k
    if local is None:
        z=pd.read_csv(k+'_oof.csv')
        cols=list(z.columns[:z.columns.get_loc(T)])
    else:
        z=pd.read_csv(local)
        cols=[c for c in z if c!=T]
        if set(cols)-set([S,B]+cats+nums) or not set(cols)&set(cats):raise ValueError('Check allowed columns')
    d=clean(z[cols])
    y=z[T].to_numpy(float)
    if not ((0<=y)&(y<=100)).all():raise ValueError(T)
    z['expected_product']=[pair(a,b,k)[0] for a,b in zip(d[S],d[B])]
    if local:
        from sklearn.model_selection import GroupKFold
        for key,g in [('held_scaffold',d[S]),('held_BB',d[B]),('held_pair',d[S]+'|'+d[B]),('held_product',z.expected_product)]:
            if g.nunique()<2:continue
            for i,(_,v) in enumerate(GroupKFold(min(5,g.nunique())).split(d,y,g)):z.loc[v,key+'_fold']=i
    elif k=='BH':
        z['held_product_fold']=pd.factorize(z.expected_product)[0]
    rows=[]
    for f in [c for c in z if c.endswith('_fold')]:
        key=f[:-5]
        for fold in z[f].unique():
            v=z[f]==fold
            rf,state=fit(d[~v],y[~v],k)
            z.loc[v,key+'_v2']=rf.predict(encode(d[v],k,state)[0])
            z.loc[v,key+'_mean']=y[~v].mean()
        for col in [key,key+'_v2',key+'_mean']:
            if col in z:rows.append([key,col,mean_absolute_error(y,z[col]),r2_score(y,z[col])])
        print(name,rows[-2:],flush=True)
    pd.DataFrame(rows,columns=['split','model','MAE_pp','R2']).to_csv(name+'_v2_metrics.csv',index=False)
    z.to_csv(name+'_v2_oof.csv',index=False)
    joblib.dump((*fit(d,y,k),d.drop_duplicates(),k),name+'_v2.joblib',compress=3)
def predict(name,path,dest):
    rf,state,ref,k=joblib.load(name+'_v2.joblib')
    a=pd.read_csv(path)
    d=clean(a[ref.columns])
    for c in d:
        if c in cats and not d[c].isin(ref[c]).all():raise ValueError('unknown '+c)
        if c in nums and not d[c].astype(float).between(ref[c].astype(float).min(),ref[c].astype(float).max()).all():raise ValueError('outside range '+c)
    a['expected_product']=[pair(u,v,k)[0] for u,v in zip(d[S],d[B])]
    a['seen_pair']=pd.MultiIndex.from_frame(d[[S,B]]).isin(pd.MultiIndex.from_frame(ref[[S,B]]))
    a['seen_recipe']=pd.MultiIndex.from_frame(d).isin(pd.MultiIndex.from_frame(ref))
    a['predicted_pct']=rf.predict(encode(d,k,state)[0])
    a.to_csv(dest,index=False)
if __name__=='__main__':
    if sys.argv[1]=='train':
        for k in ['SM','BH']:train(k)
    elif sys.argv[1]=='local':
        assert sys.argv[2] in ['SM','BH']
        train(*sys.argv[2:])
    elif sys.argv[1]=='predict':predict(*sys.argv[2:])
