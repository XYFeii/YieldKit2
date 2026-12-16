import pandas as pd
from model import S,B
K=['Ligand','Base','Solvent']
T='target_pct'
def score(tr,a):
    for col,group in [('history',K),('first',[S]+K),('second',[B]+K)]:
        a=a.join(tr.groupby(group)[T].mean().rename(col),on=group)
    a=a.dropna(subset=["history"]).copy()
    a['matched']=a[['first','second']].mean(axis=1).fillna(a.history)
    return a
if __name__=='__main__':
    d=pd.read_csv('SM_oof.csv')
    rows=[]
    for (s,b),a in d.groupby([S,B]):
        tr=d[d.held_pair_fold!=a.held_pair_fold.iloc[0]]
        a=score(tr,a)
        rows.append([s,b]+[a.nlargest(10,c)[T].mean() for c in ['history','matched']])
    r=pd.DataFrame(rows,columns=[S,B,'history','matched'])
    print(r.mean(numeric_only=True),(r.matched>r.history).sum())
    r.to_csv('matched_test.csv',index=False)
    from model import canonical
    import sys
    if len(sys.argv)>1:
        source=pd.read_csv(sys.argv[1])
        pairs=pd.read_csv(sys.argv[2])
        for table in [source,pairs]:
            for c in [S,B]:table[c]=table[c].map(canonical)
        source=source.groupby([S,B]+K,as_index=False)[T].mean()
        out=[]
        for s,b in pairs[[S,B]].drop_duplicates().values:
            tr=source[(source[S]!=s)|(source[B]!=b)]
            if tr.empty:raise ValueError('no other pair')
            a=tr[K].drop_duplicates().copy()
            a[S]=s;a[B]=b
            a=score(tr,a)
            a=a.join(tr.groupby(K).size().rename('support'),on=K)
            a=a[a.support>=2].copy()
            a['matched_roles']=a[['first','second']].notna().sum(axis=1)
            out.append(a.nlargest(10,'matched'))
        pd.concat(out).to_csv(sys.argv[3],index=False)
