"""Recompute predictive intervals, selector ablations and complete risk-coverage plots.
Independent shared-image resampling; historical RNG sequence is not assumed.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.stats import norm
from generate import H,A,load,wrong,pct
from extended import matrix,fit,aurc

SEED=20261227
N_BOOT=1000

def forecast(ds):
    d=pd.concat([ds['E2_11'],ds['E3_11'].assign(image_index=lambda x:x.image_index+512)],ignore_index=True)
    obs=ds['E4_11']; N=1024
    def measures(z):
        k=abs(z.c)<abs(z.m1); e=wrong(z.m1,z.d); b=z.model.str.startswith('beit_base_patch'); one=np.ones(len(z),bool)
        return {'P0':(wrong(z.P0,z.d),one),'m1':(e,one),'m2':(wrong(z.m2,z.d),one),'coverage':(k,one),'risk':(k&e,k),'BEiT coverage':(k&b,b)}
    result=[]
    for name,(w,n) in measures(d).items():
        a=np.bincount(d.image_index,weights=w,minlength=N); b=np.bincount(d.image_index,weights=n,minlength=N); q=a.sum()/b.sum()
        # Independent new sample and estimation sample, both N images: ratio delta method.
        influence=(a-q*b)/b.mean(); se=np.std(influence,ddof=1)*np.sqrt(2/N); half=norm.ppf(.975)*se
        ow,on=measures(obs)[name]; actual=ow.sum()/on.sum()
        result.append(dict(quantity=name,estimate=100*q,low=100*(q-half),high=100*(q+half),observed=100*actual,within=bool(q-half<=actual<=q+half),images=N,method='normal predictive interval; shared-image ratio delta method'))
    return pd.DataFrame(result)

def ablation(ds):
    cand=json.loads((A.parent/'experiments/experiments/DECOUPLING_E4_Progressive_v1/output/candidate.json').read_text()); train_images=set(cand['train_images']);
    panels=['E4_6','E3_11','E4_11','E2_6']; D={}; X={}; E={}; S={}
    for p in ['E2_11',*panels]:
        d=ds[p].sort_values(['model','image_index','calibration']).reset_index(drop=True); d['panel']=p; D[p]=d; X[p]=matrix(d); E[p]=wrong(d.P0,d.d); S[p]=~d.image_path.isin(train_images).to_numpy() if p.startswith('E2') else np.ones(len(d),bool)
    train=~S['E2_11']&D['E2_11'].resolved.to_numpy(); assert train.sum()==5615
    sl=[6,7,11,12,16,17]; gg=[8,13,18]; rr=[9,10,14,15,19,20]; clean=list(range(6)); all_=list(range(21)); variants={'clean':clean,'clean + slopes':clean+sl,'clean + GGN':clean+gg,'clean + residuals':clean+rr,'clean + midpoint':clean+list(range(16,21)),'all':all_,'without slopes':[j for j in all_ if j not in sl],'without GGN':[j for j in all_ if j not in gg],'without residuals':[j for j in all_ if j not in rr],'without midpoint':list(range(16)),'margin and slope-change (independent interpretation)':[0,2,16]}
    models={}
    for name,ix in variants.items():
        st,q=fit(X['E2_11'][train][:,ix],E['E2_11'][train]); cut=np.quantile(q.predict_proba(st.transform(X['E2_11'][train][:,ix]))[:,1],.8); models[name]=(ix,st,q,cut)
    rows=[]
    for p in panels:
        d=D[p][S[p]]; e=E[p][S[p]]; x=X[p][S[p]]; _,ids=np.unique(d.image_index,return_inverse=True); N=ids.max()+1; W=np.random.default_rng(SEED).multinomial(N,np.full(N,1/N),size=N_BOOT); scores={}; boot={}
        # Paired E-AURC differences cancel the oracle AURC exactly, including under resampling.
        for name,(ix,st,q,cut) in models.items():
            s=q.predict_proba(st.transform(x[:,ix]))[:,1]; k=s<=cut; order=np.argsort(s,kind='stable'); n80=int(.8*len(e)); j=order[:n80]; scores[name]=dict(panel=p,variant=name,features=len(ix),n=len(e),kept=int(k.sum()),risk_pct=pct(e[k]),errors_at_80=int(e[j].sum()),excess_aurc_x1000=aurc(e,s),reversal_error_pct=pct(np.where(s>.5,~e,e)))
            eo=e[order]; io=ids[order]; vals=[]
            for w in W:
                z=np.repeat(eo,w[io]); vals.append(1000*np.mean(np.cumsum(z)/np.arange(1,len(z)+1)))
            boot[name]=np.array(vals)
        for name,row in scores.items():
            lo,hi=np.quantile(boot[name]-boot['all'],[.025,.975]); rows.append(dict(**row,difference=row['excess_aurc_x1000']-scores['all']['excess_aurc_x1000'],low=lo,high=hi,bootstrap_draws=N_BOOT,seed=SEED))
        print('ABLATION',p,len(d),flush=True)
    return pd.DataFrame(rows)

def curves(ds,out):
    rows=[]; marks=[]
    for p in ('E4_6','E4_11','E5'):
        d=ds[p].sort_values(['model','image_index','calibration']).reset_index(drop=True); e=wrong(d.P0,d.d); mid=wrong(d.m1,d.d); check=np.divide(abs(d.c),abs(d.m1),out=np.full(len(d),np.inf),where=d.m1!=0)
        rules={'Slope check':(mid,check),'Slope margin':(mid,-abs(d.m1))}
        if p=='E4_6':
            for k,label in zip(('P0_D0','P0_D1','P0_D2','P0_D3'),('Sel-0','Sel-1/8','Sel-1/4','Sel-1/2')):rules[label]=(e,d[k+'_risk'])
        if p=='E4_11':rules['Clean slope curvature score']=(wrong(d.L0,d.d),np.divide(abs(d.H0/2),abs(d.L0),out=np.full(len(d),np.inf),where=d.L0!=0))
        if p=='E5':
            s=d.model.str.startswith('deit_P').to_numpy(); rules['Own DeiT-B check']=(mid[s],check[s])
        for name,(w,score) in rules.items():
            w=np.asarray(w); order=np.argsort(score,kind='stable'); cs=np.cumsum(w[order]); N=len(w)
            for c in np.linspace(.5,1,101):
                n=round(N*c);rows.append(dict(panel=p,mode='pooled',rule=name,coverage=100*n/N,risk=100*cs[n-1]/n))
            if name in ('Slope check','Own DeiT-B check'):
                k=np.asarray(score)<1;marks.append(dict(panel=p,rule=name,coverage=pct(k),risk=pct(w[k]),full_risk=pct(w)))
        if p=='E4_6':
            for c in np.linspace(.5,1,101):
                n=round(len(d)*c);rows.append(dict(panel=p,mode='pooled',rule='Reject-only lower bound',coverage=100*n/len(d),risk=100*max(0,int(e.sum())-(len(d)-n))/n))
                ns=0; lower=0; errs={k:0 for k in rules}
                for _,g in d.groupby('model'):
                    ix=g.index.to_numpy(); n=round(c*len(g));ns+=n;lower+=max(0,int(e[ix].sum())-(len(ix)-n))
                    for name,(w,s) in rules.items():
                        j=ix[np.argsort(np.asarray(s)[ix],kind='stable')[:n]];errs[name]+=np.asarray(w)[j].sum()
                for name,v in {**errs,'Reject-only lower bound':lower}.items():rows.append(dict(panel=p,mode='equal_checkpoint',rule=name,coverage=100*ns/len(d),risk=100*v/ns))
    frame=pd.DataFrame(rows); mark=pd.DataFrame(marks);frame.to_csv(out/'complete_risk_coverage.csv',index=False);mark.to_csv(out/'check_operating_points.csv',index=False)
    colors={'Sel-0':'#9ecae1','Sel-1/8':'#6baed6','Sel-1/4':'#3182bd','Sel-1/2':'#08519c','Slope check':'#238b45','Slope margin':'#777777','Own DeiT-B check':'#238b45','Clean slope curvature score':'#8c510a','Reject-only lower bound':'#333333'}
    def plot(ax,p,mode,names):
        for name in names:
            g=frame[(frame.panel==p)&(frame['mode']==mode)&(frame.rule==name)];ax.plot(g.coverage,g.risk,label=name,color=colors[name],ls='--' if name in ('Reject-only lower bound','Own DeiT-B check') else '-',lw=1.5)
        if mode=='pooled':
            for _,m in mark[mark.panel==p].iterrows():
                if m.rule in names:ax.scatter(m.coverage,m.risk,color=colors[m.rule],s=22,zorder=4);ax.scatter(100,m.full_risk,color=colors[m.rule],marker='*',s=45,zorder=4)
        ax.set(xlim=(50,100),ylim=(0,16),xlabel='Coverage (%)',ylabel='Wrong among kept (%)');ax.grid(alpha=.18);ax.legend(fontsize=7,loc='upper left')
    sels=['Sel-0','Sel-1/8','Sel-1/4','Sel-1/2','Slope check','Reject-only lower bound']
    fig,axs=plt.subplots(1,3,figsize=(12,3.9));plot(axs[0],'E4_6','pooled',sels);plot(axs[1],'E4_11','pooled',['Slope check','Slope margin','Clean slope curvature score']);plot(axs[2],'E5','pooled',['Slope check','Slope margin','Own DeiT-B check'])
    for ax,title in zip(axs,['(a) E4 · six checkpoints','(b) E4 · eleven checkpoints','(c) E5 · eighteen checkpoints']):ax.set_title(title)
    for ax in axs[1:]:ax.fill_between([100*2/3,100],0,2,color='#b5e0c0',alpha=.35,zorder=0);ax.text(68,.35,'Nominal criterion region',fontsize=7)
    fig.tight_layout();fig.savefig(out/'figure_5.png',dpi=220);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.8));plot(axs[0],'E4_6','pooled',sels);plot(axs[1],'E4_6','equal_checkpoint',sels);axs[0].set_title('(a) Pooled cutoff');axs[1].set_title('(b) Equal checkpoint coverage');fig.tight_layout();fig.savefig(out/'figure_S2.png',dpi=220);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);ds=load();forecast(ds).to_csv(a.out/'forecast_predictive.csv',index=False);ablation(ds).to_csv(a.out/'ablation_paired_bootstrap.csv',index=False);curves(ds,a.out)
