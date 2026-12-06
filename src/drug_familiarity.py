"""Does the GNN-over-RF edge grow with how often a test pair's drugs appear in training?
Uses cached predictions in results/logits/ (run rf_per_class.py and adjust.py first).
    python src/drug_familiarity.py
"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0,'src')
from scipy.stats import spearmanr
from splits import load_data, make_split
from sklearn.metrics import f1_score
df=load_data()
GN={'S1':[0,1,2,3,4],'S2':[0,1,2,3,4],'transductive':[0]}
def gpath(s,k): return glob.glob(f'results/logits/{s}_seed{k}_coattn_L4_cwsqrt*_fp.npz')[0]
rows=[]; cover={}
for s,seeds in GN.items():
    for k in seeds:
        tr,va,te=make_split(s,df,k)
        cnt=pd.concat([tr.ID1,tr.ID2]).value_counts()
        c1=te.ID1.map(cnt).fillna(0).values; c2=te.ID2.map(cnt).fillna(0).values
        y=te.Y.values-1
        g=np.load(gpath(s,k),allow_pickle=True); r=np.load(f'results/logits/RF_{s}_seed{k}.npz',allow_pickle=True)
        assert (g['test_y']==y).all() and (r['test_y']==y).all()
        pg=g['test_logits'].argmax(1); pr=r['test_logits'].argmax(1)
        cover[(s,k)]=(len(set(tr.ID1)|set(tr.ID2)),df[['ID1','ID2']].stack().nunique())
        # Familiarity of the test pair's *seen* drug, in training pairs.
        #   S2: exactly one drug is unseen, so its count is 0 and max() picks the seen one.
        #   transductive: both drugs are seen, so min() takes the less familiar of the two,
        #     which is the conservative choice -- a pair is only as familiar as its
        #     weaker drug.
        #   S1: both drugs are unseen, so min() is identically 0 (see the note below).
        fam = np.maximum(c1,c2) if s=='S2' else np.minimum(c1,c2)
        rows.append(pd.DataFrame(dict(split=s,seed=k,fam=fam,y=y,cg=(pg==y),cr=(pr==y),pg=pg,pr=pr)))
D=pd.concat(rows)
print('drugs in training / total:',{f'{a}{b}':v for (a,b),v in cover.items() if a=='transductive'}, {f'{a}{b}':v[0] for (a,b),v in cover.items() if a!='transductive'})
# per-pair correctness edge, binned by quartile of familiarity (pooled across seeds), plus class-level edge per bin
# S1 is deliberately excluded here. Both of its drugs are unseen by construction, so fam
# is identically 0 and the quartiles are undefined: ranking a constant with
# method='first' makes qcut split on row order, which on pooled data means it splits by
# seed. The resulting 'quartiles' are the five S1 seeds wearing a disguise, not a
# familiarity gradient. The drug-coverage counts printed above still include S1.
QUARTILE_SPLITS = [s for s in GN if s != 'S1']
for s in QUARTILE_SPLITS:
    d=D[D.split==s].copy()
    q=pd.qcut(d.fam.rank(method='first'),4,labels=False)
    d['bin']=q
    out=[]
    for b,x in d.groupby('bin'):
        # macro F1 over occurring classes per seed then mean
        fg=[];fr=[]
        for k,z in x.groupby('seed'):
            labs=np.unique(z.y)
            if len(z)<50: continue
            fg.append(f1_score(z.y,z.pg,average='macro',labels=labs,zero_division=0)); fr.append(f1_score(z.y,z.pr,average='macro',labels=labs,zero_division=0))
        out.append((b,int(x.fam.min()),int(x.fam.max()),len(x),x.cg.mean(),x.cr.mean(),x.cg.mean()-x.cr.mean(),np.mean(fg)-np.mean(fr)))
    print(f'\n{s}: familiarity quartiles (training pair count of seen drug)')
    print(pd.DataFrame(out,columns=['bin','fam_min','fam_max','n_pairs','acc_GNN','acc_RF','acc_edge','macroF1_edge']).round(4).to_string(index=False))
    rho,p=spearmanr(d.fam,(d.cg.astype(int)-d.cr.astype(int)))
    print(f'  pair-level Spearman(fam, GNN-correct minus RF-correct) = {rho:+.4f} p={p:.3g}')
