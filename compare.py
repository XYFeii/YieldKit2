from v2 import *
d=pd.read_csv('SM_v2_oof.csv')
keys=['Ligand','Base','Solvent']
rows=[]
for (s,b),a in d.groupby([S,B]):
    tr=d[d.held_pair_fold!=a.held_pair_fold.iloc[0]]
    a=a.join(tr.groupby(keys)[T].mean().rename('historical'),on=keys)
    a=a.dropna(subset=['historical'])
    rows.append([s,b,len(a),a[T].mean()]+[a.nlargest(10,c)[T].mean() for c in ['held_pair','held_pair_v2','historical']])
r=pd.DataFrame(rows,columns=[S,B,'candidates','all','V1','V2','history'])
r.to_csv('ranking_v2.csv',index=False)
print(r.mean(numeric_only=True),(r.V2>r.history).sum())
