"""Report abstentions separately from insufficient stored nodes in E3.
No imputation, GPU evaluation or modification of original outcomes.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def run(root,out):
    a=root/'analysis';d=pd.read_csv(a/'e2_e3_e6/data/positional/E3_11.csv',float_precision='round_trip');n=pd.read_csv(a/'presentation/data/E3_11_nodes.csv.gz',float_precision='round_trip');g=d.merge(n,on=['model','image_index','calibration'],validate='one_to_one');g=g[g.resolved].copy();pending=np.ones(len(g),bool);prev=g.Q2.to_numpy();chosen=np.full(len(g),np.nan)
    for k in (4,8,16,32,64):
        val=g[f'Q{k}'].to_numpy();qual=pending&np.isfinite(val)&np.isfinite(prev)&(abs(val-prev)<.5*abs(val));chosen[qual]=val[qual];pending[qual]=False;prev=val
    q=g.loc[pending,['model','image_index','calibration','P','Q2','Q4','Q8','Q16','Q32','Q64','source_member','source_sha256']].copy();q['reason']=np.where(q[['Q32','Q64']].isna().any(axis=1),'insufficient_stored_nodes','no_qualifying_grid');q.to_csv(out,index=False)
    print('resolved',len(g),'accepted',int((~pending).sum()),'wrong',int(((chosen*g.P.to_numpy()<=0)&~pending).sum()),'complete_grid_abstentions',int((q.reason=='no_qualifying_grid').sum()),'insufficient_nodes',int((q.reason=='insufficient_stored_nodes').sum()))
    return q

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
