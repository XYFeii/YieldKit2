import pandas as pd
d=pd.read_csv('SM_oof.csv')
rows=[]
for (s,b),a in d.groupby(['scaffold smiles','BB smiles']):
    top=a.nlargest(10,'held_pair')
    rows.append([s,b,len(a),a.target_pct.mean(),top.target_pct.mean(),top.target_pct.max(),a.target_pct.max()])
r=pd.DataFrame(rows,columns=['scaffold','BB','n','all_mean','top10_mean','top10_best','actual_best'])
r.to_csv('SM_ranking.csv',index=False)
print(r.mean(numeric_only=True),len(r),(r.top10_mean>r.all_mean).sum())
keys=['Ligand','Base','Solvent']
simple=[]
for _,a in d.groupby(['scaffold smiles','BB smiles']):
    train=d[d.held_pair_fold!=a.held_pair_fold.iloc[0]]
    means=train.groupby(keys).target_pct.mean().rename('score')
    simple.append(a.join(means,on=keys).nlargest(10,'score').target_pct.mean())
r['condition_mean_top10']=simple
r.to_csv('SM_ranking.csv',index=False)
print(r.condition_mean_top10.mean(),(r.top10_mean>r.condition_mean_top10).sum())
