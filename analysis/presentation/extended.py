"""Additional selectors, reliability and endpoint diagnostics from archived results.
Frozen coefficients are applied without refitting. New ablation fits are explicitly independent.
"""
import argparse,json,sys,math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from generate import H,A,load,pct,wrong,csv

def matrix(d):
    def mag(x):return np.log10(np.maximum(abs(x),1e-15))
    p=d.P0; L=d.L0;G=d.G0;h=d.PH
    cols=[mag(p),mag(d.clean_ce),mag(L),mag(G),mag(h-p)-mag(p),(p*h<0).astype(float)]
    if d.panel.iloc[0].startswith('E4'):
        keys=[(d.L1,d.G1,d.H1),(d.L4,d.G2,d.H2),(d.L8,d.G3,d.H3)]
    else:keys=[(d[f'L{i}'],d[f'G{i}'],d[f'H{i}']) for i in (2,4,8)]
    for l,g,h in keys:cols.extend([mag(l-L)-mag(p),(l*p<0).astype(float),mag(g-G)-mag(p),mag(h-g)-mag(p),((h-g)*p<0).astype(float)])
    x=np.column_stack(cols);assert np.isfinite(x).all();return x

def aurc(e,s):
    i=np.argsort(s,kind='stable');w=np.asarray(e)[i];n=len(w);k=np.arange(1,n+1);best=np.sort(w);return float(1000*np.mean((np.cumsum(w)-np.cumsum(best))/k))

def fit(x,y):
    st=StandardScaler().fit(x);q=LogisticRegression(C=1,max_iter=1000).fit(st.transform(x),y);return st,q

def run(out):
    ds=load();out.mkdir(exist_ok=True,parents=True);cand=json.loads((A.parent/'experiments/experiments/DECOUPLING_E4_Progressive_v1/output/candidate.json').read_text());train_images=set(cand['train_images']);assert len(train_images)==256
    X={}; E={}; testing={}; params=[]; op=[]; by=[]; compare=[]; ranking=[]; second=[]; margins=[]; ablations=[]; fitcheck=[]; coverage=[]; forecast=[]; multi=[]; sub5=[]; quad=[]; diag=[]
    for p,d in ds.items():
        d=d.sort_values(['model','image_index','calibration']).reset_index(drop=True);d['panel']=p;ds[p]=d;E[p]=wrong(d.P0,d.d)
        testing[p]=~d.image_path.isin(train_images).to_numpy() if p.startswith('E2') else np.ones(len(d),bool)
        if p!='E5':X[p]=matrix(d)
    train=ds['E2_11'].image_path.isin(train_images).to_numpy() & ds['E2_11'].resolved.to_numpy();assert train.sum()==5615
    for n in ('P0_D0','P0_D1','P0_D2','P0_D3'):
        z=cand['p6'][n]
        for i,(w,m,sd) in enumerate(zip(z['w'],z['mu'],z['sd'])):params.append(dict(selector=n,feature=i,weight=w,mean=m,sd=sd,intercept=z['a'],cutoff=z['cut']))
        for p in X:
            d=ds[p];e=E[p];sel=testing[p];x=X[p][:,:len(z['w'])];score=expit(z['a']+((x-np.array(z['mu']))/np.array(z['sd']))@np.array(z['w']));keep=score<=z['cut'];d[n+'_replay']=score
            if p.startswith('E4'):
                delta=float(np.max(abs(score-d[n+'_risk']))); assert delta<1e-12,(p,n,delta);assert np.array_equal(keep,d[n+'_retain']);compare.append(dict(panel=p,selector=n,max_risk_difference=delta,n=len(d)))
            a=e[sel];s=score[sel];k=keep[sel];n80=int(.8*len(a));idx=np.argsort(s,kind='stable')[:n80];rev=np.where(s>.5,~a,a)
            op.append(dict(panel=p,selector=n,n=len(a),kept=int(k.sum()),kept_pct=pct(k),wrong=int((k&a).sum()),risk_pct=pct(a[k]),errors_at_80=int(a[idx].sum()),excess_aurc_x1000=aurc(a,s),reversal_error_pct=pct(rev)))
            if p=='E4_6':
                for m,g in d.groupby('model'):
                    ii=g.index;a1=e[ii];s1=score[ii];k1=keep[ii];n1=round(.8*len(g));j=np.argsort(s1,kind='stable')[:n1];by.append(dict(model=m,selector=n,local_errors=int(a1.sum()),kept=int(k1.sum()),wrong=int((a1&k1).sum()),risk_pct=pct(a1[k1]),mean_score_pct=100*s1[k1].mean(),errors_at_80=int(a1[j].sum()),limit=max(0,int(a1.sum())-(len(g)-n1))))
                for c in np.arange(.5,1.001,.01):
                    a1=round(len(d)*c);j=np.argsort(score,kind='stable')[:a1];ws=ns=0
                    for _,g in d.groupby('model'):
                        ix=g.index;rr=round(c*len(ix));ix=ix[np.argsort(score[ix],kind='stable')[:rr]];ws+=e[ix].sum();ns+=len(ix)
                    coverage.append(dict(panel=p,selector=n,coverage=100*c,pooled=pct(e[j]),equal_checkpoint=100*ws/ns))
    # Frozen-selector and simple-score comparisons, including the held-out E2 half only.
    for p,x in X.items():
        d=ds[p];sel=testing[p];g=d[sel];e=E[p][sel];n80=int(.8*len(g));scores={'clean loss':g.clean_ce,'local margin':-abs(g.P0),'mid loss':-g.d_half/g.P0,'mid slope':-g.m1/g.P0,**{n:g[n+'_replay'] for n in ('P0_D0','P0_D1','P0_D2','P0_D3')}}
        for n,s in scores.items():ranking.append(dict(panel=p,score=n,kept=n80,wrong=int(e[np.argsort(s,kind='stable')[:n80]].sum())))
        ranking.append(dict(panel=p,score='random expectation',kept=n80,wrong=e.mean()*n80))
        # Independent ablation fits, same frozen training split; no held-out targets enter fitting.
    sl=[6,7,11,12,16,17];gg=[8,13,18];rr=[9,10,14,15,19,20];clean=list(range(6));all_=list(range(21));variants={'clean':clean,'clean + slopes':clean+sl,'clean + GGN':clean+gg,'clean + residuals':clean+rr,'clean + midpoint':clean+list(range(16,21)),'all':all_,'without slopes':[j for j in all_ if j not in sl],'without GGN':[j for j in all_ if j not in gg],'without residuals':[j for j in all_ if j not in rr],'without midpoint':list(range(16)),'margin and slopes':[0,2,16]}
    for n,idx in variants.items():
        st,q=fit(X['E2_11'][train][:,idx],E['E2_11'][train]);score=q.predict_proba(st.transform(X['E2_11'][train][:,idx]))[:,1];cut=np.quantile(score,.8)
        for p,x in X.items():
            sel=testing[p];e=E[p][sel];s=q.predict_proba(st.transform(x[sel][:,idx]))[:,1];k=s<=cut;n80=int(.8*len(e));j=np.argsort(s,kind='stable')[:n80];ablations.append(dict(panel=p,variant=n,features=len(idx),n=len(e),kept=int(k.sum()),risk_pct=pct(e[k]),errors_at_80=int(e[j].sum()),excess_aurc_x1000=aurc(e,s),reversal_error_pct=pct(np.where(s>.5,~e,e))))
    # Slope check competitors (trained on the same E2 images, target is midpoint error).
    def midfeatures(d):
        mag=lambda v:np.log10(np.maximum(abs(v),1e-15));m=d.m1;return np.column_stack([mag(m),mag(d.clean_ce),mag(d.c),mag(d.L4-m)-mag(m),mag(d.L12-m)-mag(m),(d.L4*m<0).astype(float),(d.L12*m<0).astype(float)])
    for n,xx in [('21 features',X),('three slopes', {p:midfeatures(d) for p,d in ds.items()})]:
        st,q=fit(xx['E2_11'][train],wrong(ds['E2_11'].m1,ds['E2_11'].d)[train]);
        for p,x in xx.items():
            d=ds[p];sel=testing[p];g=d[sel];w=wrong(g.m1,g.d);k=abs(g.c)<abs(g.m1);s=q.predict_proba(st.transform(x[sel]))[:,1];j=np.argsort(s,kind='stable')[:int(k.sum())];fitcheck.append(dict(panel=p,score=n,kept=int(k.sum()),wrong=int(w[j].sum())))
    for p,d in ds.items():
        g=d[testing[p]];e=wrong(g.m1,g.d);k=abs(g.c)<abs(g.m1);j=np.argsort(-abs(g.m1),kind='stable')[:int(k.sum())]
        for name,count in [('random expectation',e.mean()*k.sum()),('margin',e[j].sum()),('check',(k&e).sum())]:margins.append(dict(panel=p,score=name,kept=int(k.sum()),wrong=float(count)))
        ids=d.image_index.to_numpy(int);N=d.image_index.nunique();W=np.random.default_rng(20261227).multinomial(N,np.full(N,1/N),size=10000).astype(float)
        def sums(v):return W@np.bincount(ids,weights=np.asarray(v,float),minlength=N)
        def summary(w,n):
            ww=sums(w);nn=sums(n);v=100*ww/nn;q=np.quantile(v,[.025,.975,.95]);return dict(percent=100*np.sum(w)/np.sum(n),low=q[0],high=q[1],upper95=q[2])
        for name in ('m1','m2','m3'):
            if name not in d:continue
            v=d[name];w=wrong(v,d.d);k=(abs(d.c)<abs(v)) if name=='m1' else abs(v-d.m1)<abs(v);a=summary(w,np.ones(len(d)));b=summary(k,np.ones(len(d)));c=summary(k&w,k);score=np.divide(abs(d.c if name=='m1' else v-d.m1),abs(v),out=np.full(len(d),np.inf),where=v!=0)
            macro_draws=[]
            for _,z in d.groupby('model'):
                ix=z.index;kk=k.to_numpy()[ix] if hasattr(k,'to_numpy') else k[ix];ww=w[ix];ii=ids[ix];den=W@np.bincount(ii,weights=kk,minlength=N);num=W@np.bincount(ii,weights=kk&ww,minlength=N);macro_draws.append(np.divide(100*num,den,out=np.full(len(den),np.nan),where=den>0))
            multi.append(dict(panel=p,rule=name,macro_upper95=float(np.quantile(np.nanmean(macro_draws,axis=0),.95)),**{'error_'+x:y for x,y in a.items()},**{'coverage_'+x:y for x,y in b.items()},**{'risk_'+x:y for x,y in c.items()},macro=np.mean([pct(w[z.index][k[z.index]]) for _,z in d.groupby('model') if k[z.index].any()]),eaurc=aurc(w,score)))
        if p!='E5':
            for K in (1,2,4):
                if p.startswith('E4') and K==4:continue
                v=sum(d[f'L{i*16//K}']/K+d[f'H{i*16//K}']/(2*K*K) for i in range(K));w=wrong(v,d.d);second.append(dict(panel=p,rule=f'{K} steps',median_abs_error=np.median(abs(v-d.d)),**summary(w,np.ones(len(d)))))
                if K in (2,4):
                    diff=w.astype(int)-wrong(d['m1' if K==2 else 'm2'],d.d).astype(int);second.append(dict(panel=p,rule=f'{K} steps minus '+('m1' if K==2 else 'm2'),**summary(diff,np.ones(len(d)))))
            for name in ('m1','m2'):
                v=d[name];second.append(dict(panel=p,rule=name,median_abs_error=np.median(abs(v-d.d)),**summary(wrong(v,d.d),np.ones(len(d)))))
            for thr in (.3,1.):
                k=abs(d.H0/2)<thr*abs(d.L0);second.append(dict(panel=p,rule=f'clean check {thr}',coverage=pct(k),**summary(k&wrong(d.L0,d.d),k)))
        if p=='E5':
            own=d.model.str.match('(deit|swin)_P');print('E5 models',sorted(d.model.unique()),flush=True)
            subsets={'all':np.ones(len(d),bool),'without2':~d.model.isin(['swin_base_patch4_window7_224','swin_P6']),'public':~own,'own_deit':d.model.str.startswith('deit_P'),'own_swin':d.model.str.startswith('swin_P')}
            # Exact names of the public Swin and DeiT-L are determined from the archive.
            pub_swin=[m for m in d.model.unique() if m.startswith('swin') and not m.startswith('swin_P')];pub_deit=[m for m in d.model.unique() if m=='deit_large_patch16_LS'];assert len(pub_swin)==len(pub_deit)==1
            subsets['without2']=~d.model.isin([pub_swin[0],'swin_P6']);subsets['without3']=subsets['without2']&~d.model.isin(pub_deit)
            for name,k in subsets.items():
                k=np.asarray(k,bool);assert k.any();
                sub5.append(dict(subset=name,rule='always Full',**summary(k&(d.d<0),k)))
                for rule in ('P0','P','L0','L4','m1','L12','m2','corrected','d_half'):
                    sub5.append(dict(subset=name,rule=rule,**summary(k&wrong(d[rule],d.d),k)))
                for rule,v in [('P0 minus m1',wrong(d.P0,d.d).astype(int)-wrong(d.m1,d.d).astype(int)),('m1 minus m2',wrong(d.m1,d.d).astype(int)-wrong(d.m2,d.d).astype(int))]:sub5.append(dict(subset=name,rule=rule,**summary(k*v,k)))
                keep=(abs(d.c)<abs(d.m1)).to_numpy();ok=d.assign(k=keep).groupby('model').k.mean();guard=d.model.map(ok>=.5).to_numpy();w=wrong(d.m1,d.d)
                for label,s in [('check',k&keep),('guard',k&keep&guard)]:sub5.append(dict(subset=name,rule=label+' coverage',**summary(s,k)));sub5.append(dict(subset=name,rule=label+' risk',**summary(s&w,s)))
    # S15: independently resample pooled E2/E3 images, same checkpoints and calibrations.
    d=pd.concat([ds['E2_11'],ds['E3_11'].assign(image_index=lambda x:x.image_index+512)],ignore_index=True);N=1024;W=np.random.default_rng(20261227).multinomial(N,np.full(N,1/N),size=10000).astype(float)
    obs=ds['E4_11'];
    def metrics(d):
        keep=abs(d.c)<abs(d.m1);e=wrong(d.m1,d.d);b=d.model.str.startswith('beit_base_patch');return {'P0':(wrong(d.P0,d.d),np.ones(len(d))),'m1':(e,np.ones(len(d))),'m2':(wrong(d.m2,d.d),np.ones(len(d))),'coverage':(keep,np.ones(len(d))),'risk':(keep&e,keep),'BEiT coverage':(keep&b,b)}
    for key,(w,n) in metrics(d).items():
        v=100*(W@np.bincount(d.image_index,weights=w,minlength=N))/(W@np.bincount(d.image_index,weights=n,minlength=N));a,b=np.quantile(v,[.025,.975]);wo,no=metrics(obs)[key];forecast.append(dict(quantity=key,estimate=100*np.sum(w)/np.sum(n),low=a,high=b,observed=100*np.sum(wo)/np.sum(no),within=bool(a<=100*np.sum(wo)/np.sum(no)<=b)))
    # S34 fixed quadratures and adaptive grid (only actually stored nodes are used).
    for p in ('E2_11','E2_6','E3_11'):
        g=ds[p][ds[p].resolved].copy();truth=g.P.to_numpy();e=wrong(g.P,g.d);prev=g.Q2.to_numpy();q=np.full(len(g),np.nan);cost=np.zeros(len(g),int);pending=np.ones(len(g),bool)
        for K in (4,8,16,32,64):
            val=g[f'Q{K}'].to_numpy();qual=pending & np.isfinite(val)&np.isfinite(prev)&(abs(val-prev)<.5*abs(val));q[qual]=val[qual];cost[pending&np.isfinite(val)]=K;pending[qual]=False;prev=val
        upgrade=int(round((cost.mean()-4)*len(g)/4));priority=np.argsort(-abs(g.Q4-g.Q2)/abs(g.Q4),kind='stable')[:upgrade];hybrid=g.Q4.to_numpy().copy();hybrid[priority]=g.Q8.to_numpy()[priority]
        for name,v in [('never reversal',g.d),('local GGN',g.P0),*[(f'Q{K}',g[f'Q{K}']) for K in (2,4,8,16)],('Q4 then Q8',hybrid),('adaptive',q)]:
            use=np.isfinite(v);w=wrong(v,truth)&use;quad.append(dict(panel=p,rule=name,accepted=int(use.sum()),wrong=int(w.sum()),wrong_pct=pct(w[use]),wrong_common=int((w&~pending).sum()),mean_jvps=float(cost.mean()) if name=='adaptive' else (0 if name=='never reversal' else 1 if name=='local GGN' else 4+4*upgrade/len(g) if name=='Q4 then Q8' else int(name[1:]))))
        for name,v,score in [('P0 margin',g.P0,-abs(g.P0)),('Q4 margin',g.Q4,-abs(g.Q4)),('Q4 change',g.Q4,abs(g.Q4-g.Q2)/abs(g.Q4)),('Q8 change',g.Q8,abs(g.Q8-g.Q4)/abs(g.Q8))]:
            ix=np.argsort(score,kind='stable');w=wrong(v,truth)[ix]
            for c in np.arange(.8,1.001,.005):n=round(len(g)*c);diag.append(dict(panel=p,rule=name,coverage=100*n/len(g),wrong_pct=pct(w[:n])))
    tables={'selector_coefficients':params,'selector_frozen_operating_points':op,'selector_frozen_checkpoints':by,'selector_archived_risk_comparison':compare,'selector_score_comparison':ranking,'selector_ablation_refit':ablations,'selector_coverage':coverage,'check_alternative_refits':fitcheck,'check_margin':margins,'second_order_steps':second,'multi_slope_checks':multi,'E5_subsets':sub5,'E4_forecast_independent':forecast,'quadrature_diagnosis':quad,'quadrature_risk_coverage':diag}
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    e5=ds['E5'];e5.groupby(['model','calibration'])[['S1_D','Full_D']].mean().reset_index().to_csv(out/'E5_endpoint_damage.csv',index=False)
    # S22 positional comparator: the same model names are explicitly mapped to their source panels.
    names={'beit_base':('E3_11','beit_base_patch16_224.in22k_ft_in22k_in1k'),'beitv2_base':('E3_11','beitv2_base_patch16_224.in1k_ft_in1k'),'swinv2_tiny':('E3_11','swinv2_tiny_window8_256.ms_in1k'),'medium_reg1':('E3_11','vit_medium_patch16_reg1_gap_256.sbb_in1k'),'deit_base':('E2_6','deit'),'moco_v3_base':('E2_6','moco_base'),'dinov2_small_reg4':('E2_6','dino_ape'),'augreg_vit_small':('E4_6','vit_small_patch16_224.augreg_in1k'),'relpos_small':('E4_6','vit_relpos_small_patch16_224.sw_in1k'),'swin_tiny':('E4_6','swin_tiny_patch4_window7_224.ms_in1k'),'rope_mixed_deit_base':('E4_6','rope_mixed_deit_base_patch16_LS'),'own_deit_P1':('E5','deit_P1')}
    rows=[]
    for model,(p,m) in names.items():
        d=ds[p];g=d[d.model==m];assert len(g)>0
        for f in (.25,1.):
            end=g.d if f==1 else g.CE4-g.CE0;pred=f*g.L0+f*f*g.G0/2;mid=f*g[f'L{int(f*8)}'] if f'L{int(f*8)}' in g else None
            rows.append(dict(model=model,panel=p,source_model=m,factor=f,n=len(g),GGN=pct(wrong(pred,end)),slope=pct(wrong(mid,end)) if mid is not None else np.nan))
    pd.DataFrame(rows).to_csv(out/'weight_positional_comparators.csv',index=False)
    # Fig S2 and S3 (reconstructed geometry; exact typography is not a target).
    c=pd.DataFrame(coverage);fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    for ax,key in zip(axs,('pooled','equal_checkpoint')):
        for n,g in c.groupby('selector'):ax.plot(g.coverage,g[key],label=n)
        ax.set(xlabel='Coverage (%)',ylabel='Wrong among kept (%)',title=key);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'figure_S2_selectors.png',dpi=180);plt.close(fig)
    c=pd.DataFrame(diag);fig,axs=plt.subplots(1,2,figsize=(9,3.5));q=pd.DataFrame(quad)
    for ax,p in zip(axs,('E2_11','E2_6')):
        for n,g in c[c.panel==p].groupby('rule'):ax.plot(g.coverage,g.wrong_pct,label=n)
        a=q[(q.panel==p)&(q.rule=='adaptive')].iloc[0];ax.scatter(100*a.accepted/len(ds[p][ds[p].resolved]),a.wrong_pct,marker='*',s=80,label='Adaptive stored grid');ax.set(xlabel='Coverage (%)',ylabel='Wrong diagnosis (%)',title=p);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'figure_S3.png',dpi=180);plt.close(fig)
    print('EXTENDED TABLES',len(tables)+2,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);run(a.parse_args().out)
