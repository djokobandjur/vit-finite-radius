"""Generate numerical tables and plots from preserved case records (CPU only).
No PDF, document, network or model inputs. Bootstrap is an independent replay:
shared image clusters across checkpoints/calibrations, 10,000 draws, seed 20261227.
"""
import argparse, json, hashlib, math, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
H=Path(__file__).resolve().parent; A=H.parent
PANELS=['E4_6','E2_11','E2_6','E3_11','E4_11','E5']
KEY=['model','image_index','calibration']

def csv(p,**kw): return pd.read_csv(p,float_precision='round_trip',**kw)
def pct(x): return float(np.mean(x)*100)
def wrong(p,d): return np.asarray(p)*np.asarray(d)<=0

def load():
    ds={}
    for p in PANELS[:-1]:
        d=csv(A/('e4/data/'+p+'.csv.gz' if p.startswith('E4') else 'e2_e3_e6/data/positional/'+p+'.csv'))
        n=csv(H/'data'/f'{p}_nodes.csv.gz')
        assert len(n)==len(d)
        d=d.merge(n,on=KEY,validate='one_to_one',suffixes=('','_node'))
        # All L/G/CE node columns use index t*16. E4 early columns L1..L3 use a different convention.
        if p.startswith('E4'):
            for k in ['L2','G0','L0','H0']:
                if k+'_node' in d:d[k]=d[k+'_node']
            d['L8']=d.m1; d['L12']=d.L75
        d['d_half']=d.CE8-d.CE0
        d['quadratic_half']=d.d_half+.5*d.L8+.125*d.H8
        d['c']=4*(d.m2-d.m1)/3
        d['corrected']=d.m1+d.c; ds[p]=d
    rows=[]
    root=A/'e5/DECOUPLING_E5A_Production_v1.0_results/cases'
    for p in sorted(root.glob('*/*.json')):
        a=json.loads(p.read_text()); assert a['status']=='PASS'
        for cal,r in a['modes'].items():
            s,f=r['rays']; n0,n1=s['nodes'],f['nodes']; assert [n['t'] for n in n0]==[0,.25,.5,.75]
            row=dict(model=a['model'],image_index=a['index'],calibration=cal,d=(f['endpoint']-n1[0]['CE'])-(s['endpoint']-n0[0]['CE']),clean_ce=n0[0]['CE'],resolved=True,S1_D=s['endpoint']-n0[0]['CE'],Full_D=f['endpoint']-n1[0]['CE'])
            for i,x,y in zip((0,4,8,12),n0,n1):
                for k in ('CE','L','G'):row[f'{k}{i}']=y[k]-x[k]
            row['P0']=row['L0']+row['G0']/2;row['m1']=row['L8'];row['m2']=(row['L4']+row['L12'])/2;row['c']=4*(row['m2']-row['m1'])/3
            row['P']=row['L0']+sum(row[f'G{i}']*w for i,w in zip((0,4,8,12),(1/12,1/4,1/12,1/12)))
            row['d_half']=row['CE8']-row['CE0']; assert all(math.isclose(row[k],r[v],abs_tol=1e-14,rel_tol=1e-12) for k,v in [('d','D'),('P0','P0'),('m1','mid'),('m2','m2')])
            rows.append(row)
    ds['E5']=pd.DataFrame(rows);ds['E5']['corrected']=ds['E5'].m1+ds['E5'].c;assert [len(ds[p]) for p in PANELS]==[12288,11264,6144,11264,22528,36864]
    return ds

RULES={'Always Full':None,'Clean slope':'L0','Local GGN':'P0','Local Hessian':'PH','Integrated GGN':'P','Loss at 1/2':'d_half','Slope at 1/2':'m1','Quadratic at 1/2':'quadratic_half','Two slopes':'m2','Outer slopes':'m3','Slope at 1/4':'L4','Slope at 3/4':'L12','Corrected midpoint':'corrected'}
def event(d,col):
    v=np.ones(len(d)) if col is None else d[col].to_numpy();use=np.isfinite(v)
    if col=='P':use&=d.resolved.to_numpy()
    return wrong(v,d.d)&use,use

def ci(w,n,W):
    v=100*(W@w)/(W@n);return np.quantile(v,[.025,.975,.95]),v

def main(out):
    out.mkdir(parents=True,exist_ok=True); ds=load(); tables={}; order=[]; checks=[]; models=[]; loo=[]; magnitude=[]; slope=[]; shrink=[]; residual=[]; multi=[]; margin=[]; fig1_example=None
    for panel,d in ds.items():
        print('PANEL',panel,len(d),flush=True)
        d=d.sort_values(KEY).reset_index(drop=True); ids=d.image_index.to_numpy(int);N=len(np.unique(ids));assert set(ids)==set(range(N))
        W=np.random.default_rng(20261227).multinomial(N,np.full(N,1/N),size=10000).astype(float)
        def bins(v):return np.bincount(ids,weights=np.asarray(v,float),minlength=N)
        def summarize(w,n):
            q,_=ci(bins(w),bins(n),W);return dict(n=int(np.sum(n)),wrong=int(np.sum(w)),percent=100*np.sum(w)/np.sum(n),ci_low=q[0],ci_high=q[1],upper95=q[2])
        ev={name:event(d,col) for name,col in RULES.items() if col is None or col in d}
        for name,(w,n) in ev.items():order.append(dict(panel=panel,rule=name,**summarize(w,n)))
        for name in ('Local GGN','Integrated GGN','Local Hessian'):
            if name not in ev:continue
            w,n=ev[name];e=ev['Slope at 1/2'][0];q,v=ci(bins((e.astype(int)-w.astype(int))*n),bins(n),W);order.append(dict(panel=panel,rule='Slope minus '+name,n=int(n.sum()),wrong=np.nan,percent=100*((e.astype(int)-w.astype(int))*n).sum()/n.sum(),ci_low=q[0],ci_high=q[1],upper95=q[2]))
        e=wrong(d.m1,d.d); keep=abs(d.c)<abs(d.m1); cv=summarize(keep,np.ones(len(d),bool)); risk=summarize(keep&e,keep)
        checks.append(dict(panel=panel,subset='all',m1=pct(e),m2=pct(wrong(d.m2,d.d)),coverage=cv['percent'],coverage_low=cv['ci_low'],coverage_high=cv['ci_high'],kept=int(keep.sum()),wrong=int((keep&e).sum()),risk=risk['percent'],risk_low=risk['ci_low'],risk_high=risk['ci_high'],upper95=risk['upper95'],macro=np.mean([pct(e[g.index][keep[g.index]]) for _,g in d.groupby('model') if keep[g.index].any()])))
        for m,g in d.groupby('model'):
            a=dict(panel=panel,model=m,n=len(g),unresolved=int((~g.resolved).sum()),constant=min(pct(g.d<0),pct(g.d>0)),grid=float(g.grid.median()) if 'grid' in g else np.nan)
            for name,col in RULES.items():
                if col is not None and col in g:
                    w,n=event(g,col);a[name]=100*w.sum()/n.sum()
            models.append(a)
            for rule in ('m1','m2','m3'):
                if rule not in g:continue
                v=g[rule];k=abs(g.c)<abs(v) if rule=='m1' else abs(v-g.m1)<abs(v);w=wrong(v,g.d)
                multi.append(dict(panel=panel,model=m,rule=rule,n=len(g),misordered=pct(w),kept_pct=pct(k),kept=int(k.sum()),wrong_kept=int((k&w).sum()),risk=100*(k&w).sum()/k.sum() if k.any() else np.nan))
            for col in ['P0','PH']:
                if col not in d:continue
                z=d[d.model!=m];loo.append(dict(panel=panel,excluded=m,rule=col,difference_pp=pct(wrong(z.m1,z.d))-pct(wrong(z[col],z.d))))
        for sub,sel in [('all',abs(d.d)>0),('1e-4',abs(d.d)>1e-4),('1e-3',abs(d.d)>1e-3),('1e-2',abs(d.d)>1e-2),('raw',d.calibration=='raw'),('centered',d.calibration=='centered')]:
            magnitude.append(dict(panel=panel,subset=sub,n=int(sel.sum()),P0=pct(wrong(d.P0[sel],d.d[sel])),m1=pct(wrong(d.m1[sel],d.d[sel]))))
        if panel=='E5':
            for sub,sel in [('public',~d.model.str.match(r'(deit|swin)_P')),('own_deit',d.model.str.startswith('deit_P')),('own_swin',d.model.str.startswith('swin_P'))]:
                g=d[sel];k=keep[sel];w=e[sel];checks.append(dict(panel=panel,subset=sub,m1=pct(w),m2=pct(wrong(g.m2,g.d)),coverage=pct(k),kept=int(k.sum()),wrong=int((k&w).sum()),risk=100*(k&w).sum()/k.sum(),macro=np.mean([pct(wrong(q.m1,q.d)[abs(q.c)<abs(q.m1)]) for _,q in g.groupby('model')])))
        else:
            z=d[d.resolved];B=z.d-z.P;V=z.P-z.P0;w=wrong(z.P0,z.d);q=wrong(z.P,z.d)
            correlations=[(spearmanr(g.clean_ce,abs(g.d-g.P)).statistic,spearmanr(g.clean_ce,g.d-g.P).statistic) for _,g in z.groupby('model')];a,b=np.array(correlations).T
            residual.append(dict(panel=panel,n=len(z),corrected=int((w&~q).sum()),introduced=int((~w&q).sum()),remain=100*(w&q).sum()/w.sum(),median_abs_B_over_median_abs_V=np.median(abs(B))/np.median(abs(V)),R0_diff=pct(wrong(z.R0,B)),Rmid_diff=pct(wrong(z.R8,B)),abs_corr_median=np.median(a),abs_corr_min=min(a),abs_corr_max=max(a),signed_corr_min=min(b),signed_corr_max=max(b)))
        positions=range(17) if panel.startswith(('E2','E3')) else ([0,2,4,8,12] if panel.startswith('E4') else [0,4,8,12])
        for i in positions:
            s=summarize(wrong(d[f'L{i}'],d.d),np.ones(len(d),bool));slope.append(dict(panel=panel,t=i/16,**s))
        for lam in ([.125,.25,.5,1] if panel.startswith(('E2','E3')) else [.25,.5,1]):
            end=d.d if lam==1 else d[f'CE{int(lam*16)}']-d.CE0
            preds={'Local GGN':lam*d.L0+lam**2*d.G0/2}
            if 'H0' in d:preds['Local Hessian']=lam*d.L0+lam**2*d.H0/2
            if int(lam*8) in positions:preds['Slope']=lam*d[f'L{int(lam*8)}']
            for name,v in preds.items():shrink.append(dict(panel=panel,rule=name,fraction=lam,n=len(d),median_error=np.median(abs(v-end)),wrong_pct=pct(wrong(v,end))))
        # Risk-coverage curves, fixed ordering, no fitting. Stable tie-break by model/image/calibration.
        def curve(name,pred,risk_score):
            idx=np.argsort(risk_score,kind='stable');w=wrong(pred,d.d)[idx];n=np.arange(1,len(d)+1);sel=np.unique(np.r_[np.arange(max(1,len(d)//100),len(d),max(1,len(d)//100)),len(d),int(keep.sum())])-1
            for j in sel:margin.append(dict(panel=panel,rule=name,coverage=100*n[j]/len(d),risk=100*np.cumsum(w)[j]/n[j]))
        curve('Slope check',d.m1,np.divide(abs(d.c),abs(d.m1),out=np.full(len(d),np.inf),where=d.m1!=0));curve('Slope margin',d.m1,-abs(d.m1));curve('Local GGN margin',d.P0,-abs(d.P0))
        for k in ['P0_D0','P0_D1','P0_D2','P0_D3']:
            if k+'_risk' in d:curve(k,d.P0,d[k+'_risk'])
        if panel=='E2_6':
            s=d[(d.model=='deit')&(d.calibration=='raw')&wrong(d.P0,d.d)&~wrong(d.m1,d.d)].copy();s['abs_d']=abs(s.d);s=s.sort_values('abs_d');assert len(s)==58;chosen=s.iloc[len(s)//2];fig1_example=pd.DataFrame({'t':np.arange(17)/16,'measured':[chosen[f'CE{i}']-chosen.CE0 for i in range(17)],'local_GGN':np.arange(17)/16*chosen.L0+(np.arange(17)/16)**2*chosen.G0/2,'mid_tangent':chosen.CE8-chosen.CE0+(np.arange(17)/16-.5)*chosen.m1});tables['example_curve']=fig1_example;tables['example_identity']=pd.DataFrame([{'model':'deit','image_index':chosen.image_index,'calibration':'raw','selection':'upper median of 58 by absolute endpoint contrast'}])
    tables.update(ordering=pd.DataFrame(order),reliability=pd.DataFrame(checks),by_checkpoint=pd.DataFrame(models),leave_one_out=pd.DataFrame(loo),by_magnitude=pd.DataFrame(magnitude),slope_positions=pd.DataFrame(slope),shortened_rays=pd.DataFrame(shrink),residual=pd.DataFrame(residual),checks_by_checkpoint=pd.DataFrame(multi),risk_coverage=pd.DataFrame(margin))
    sh=tables['shortened_rays'];tables['shortening_exponents']=pd.DataFrame([dict(panel=p,rule=r,exponent=np.polyfit(np.log(g.fraction),np.log(g.median_error),1)[0]) for (p,r),g in sh.groupby(['panel','rule'])])
    paths=csv(A/'mechanism_benchmark/data/mechanism_paths.csv');pairs=csv(A/'mechanism_benchmark/results/mechanism_contrasts.csv');tables['mechanism_paths']=paths.drop(columns=['source_archive','source_member','node_source']);tables['mechanism_contrasts']=pairs;tables['mechanism_strict_pairs']=pairs[pairs.both_strict & (pairs.case!='moco')]
    # E6: execute the original frozen analysis separately or consume verified freshly generated files.
    weights=[];length=[];damage=[];wm=[];dev=[];weight_model_counts=[]
    for fac in ('0.25','1'):
        wf=A/f'e2_e3_e6/data/weights/cases_{fac}.csv.gz';rf=A/f'e2_e3_e6/data/weights/rays_{fac}.csv';fresh=out/f'weights_frozen_{fac}.json'
        subprocess.run([sys.executable,'-B',str(A/'e2_e3_e6/analysis/e5b_analysis.py'),'test',str(wf),str(rf),str(fresh)],check=True,stdout=subprocess.DEVNULL,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        expected=json.loads((A/f'e2_e3_e6/results/E6_frozen_{"025" if fac=="0.25" else "1"}.json').read_text());actual=json.loads(fresh.read_text());assert actual==expected,fac
        for group,rec in actual.items():
            z=rec['main'];
            for name,v in z['errors'].items():weights.append(dict(factor=float(fac),group=group,rule=name,percent=v[0],ci_low=v[1],ci_high=v[2]))
            for name,v in [('kept',z['check']['kept']),('wrong among kept',z['check']['error_among_kept'])]:weights.append(dict(factor=float(fac),group=group,rule=name,percent=v[0],ci_low=v[1],ci_high=v[2]))
            for m,v in z['by_model'].items():wm.append(dict(factor=float(fac),group=group,model=m,**v))
        w=csv(wf);rays=csv(rf);rays['factor']=float(fac);
        for rr in rays.itertuples():
            for cal in ('layer','output'):
                for ray in ('S1','Full'):dev.append(dict(factor=float(fac),model=rr.model,group=rr.group,calibration=cal,ray=ray,damage=getattr(rr,'dev_'+ray+'_'+cal)-rr.clean_dev_ce))
        w['damage']=w.CE1-w.CE0;dmg=w.groupby(['model','group','calibration','ray']).damage.mean().reset_index();dmg['factor']=float(fac);damage.append(dmg)
        keys=['model','group','calibration','image_id'];s=w[w.ray=='S1'].set_index(keys);f=w[w.ray=='Full'].set_index(keys);assert s.index.is_unique and f.index.is_unique and set(s.index)==set(f.index);f=f.reindex(s.index);cols=[c for c in s.columns if c.startswith(('CE','L','G'))];v=f[cols]-s[cols]
        for (group,model),g in v.groupby(level=['group','model']):
            end=g.CE1-g.CE0;P0=g.L0+g.G0/2;m1=g.L50;m2=(g.L25+g.L75)/2;keep=abs(4*(m2-m1)/3)<abs(m1);weight_model_counts.append(dict(factor=float(fac),group=group,model=model,n=len(g),constant=min(pct(end<0),pct(end>0)),P0=pct(wrong(P0,end)),m1=pct(wrong(m1,end)),m2=pct(wrong(m2,end)),kept=int(keep.sum()),kept_pct=pct(keep),wrong_kept=int((keep&wrong(m1,end)).sum())))
        for group,g in v.groupby(level='group'):
            for lam,ce,sl in [(.25,'CE25','L125'),(.5,'CE50','L25'),(1.,'CE1','L50')]:
                end=g[ce]-g.CE0
                for name,pred in [('Local GGN',lam*g.L0+lam**2*g.G0/2),('Slope',lam*g[sl])]:length.append(dict(group=group,target=float(fac),ray_fraction=lam,fraction=float(fac)*lam,rule=name,median_error=np.median(abs(end-pred)),wrong_pct=pct(wrong(pred,end))))
    tables.update(weight_rules=pd.DataFrame(weights),weight_by_checkpoint=pd.DataFrame(wm),weight_shortening=pd.DataFrame(length),weight_damage=pd.concat(damage,ignore_index=True),weight_development_damage=pd.DataFrame(dev),weight_model_counts=pd.DataFrame(weight_model_counts))
    wl=tables['weight_shortening'];tables['weight_shortening_exponents']=pd.DataFrame([dict(group=g,rule=r,target=t,exponent=np.polyfit(np.log(z.fraction),np.log(z.median_error),1)[0]) for (g,r,t),z in wl.groupby(['group','rule','target'])]+[dict(group=g,rule=r,target='combined',exponent=np.polyfit(np.log(z.fraction),np.log(z.median_error),1)[0]) for (g,r),z in wl.groupby(['group','rule'])]);
    # Panel accounting and cross-checks against existing count manifests.
    tables['panel_counts']=pd.DataFrame([dict(panel=p,checkpoints=d.model.nunique(),images=d.image_index.nunique(),comparisons=len(d),resolved=int(d.resolved.sum()) if p!='E5' else np.nan) for p,d in ds.items()]+[dict(panel='E6',checkpoints=12,images=1024,comparisons=98304,resolved=np.nan),dict(panel='mechanism',checkpoints=5,images=1280,comparisons=len(paths),resolved=int(paths.strict.sum()))])
    for name,d in tables.items():d.to_csv(out/(name+'.csv'),index=False)
    plot(out,tables,ds)
    print('GENERATED',len(tables),'CSV tables',flush=True)

def plot(out,T,ds):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    def save(fig,name):fig.tight_layout();fig.savefig(out/(name+'.png'));plt.close(fig)
    # Main figure 1: numerical reconstruction, not a facsimile of original typography.
    fig,axs=plt.subplots(1,3,figsize=(12,3.7));a,b,c=axs
    ex=T['example_curve'];a.plot(ex.t,ex.measured,label='Measured');a.plot(ex.t,ex.local_GGN,label='Local GGN');a.plot(ex.t,ex.mid_tangent,label='Mid-ray tangent');a.axhline(0,color='gray',lw=.7);a.set(xlabel='Ray position',ylabel='Loss contrast');a.legend(fontsize=7)
    for p,g in T['slope_positions'].groupby('panel'):
        b.plot(g.t,g.percent,marker='.',label=p);b.fill_between(g.t.to_numpy(),g.ci_low.to_numpy(),g.ci_high.to_numpy(),alpha=.10)
    b.set(xlabel='Ray position',ylabel='Wrong ordering (%)');b.legend(fontsize=6)
    rules=['Local GGN','Local Hessian','Integrated GGN','Slope at 1/2']
    for p,g in T['ordering'].groupby('panel'):
        g=g.set_index('rule').reindex(rules);c.errorbar(range(4),g.percent,yerr=[g.percent-g.ci_low,g.ci_high-g.percent],marker='o',label=p,capsize=2)
    c.set_xticks(range(4),['Local\nGGN','Local\nHessian','Integrated\nGGN','Midpoint']);c.set_ylabel('Wrong ordering (%)');save(fig,'figure_1')
    fig,ax=plt.subplots(figsize=(8,3.6));g=T['mechanism_contrasts'];g=g[g.case.isin(['swin_mixed_tiny','augreg'])].sort_values(['case','baseline','full'],ascending=[False,True,True]);
    for i,(_,r) in enumerate(g.iterrows()):
        color='C0' if r.both_strict else '0.65';ax.plot([i,i],[1000*r.P,1000*r.d],color=color);ax.scatter(i,1000*r.P,marker='D',color=color);ax.scatter(i,1000*r.d,marker='o',color=color)
    ax.axhline(0,color='gray',lw=.6);ax.set_xticks(range(len(g)),[f'{r.full}' for r in g.itertuples()],rotation=45,ha='right');ax.set_ylabel('Full − S1 (milli-CE)');save(fig,'figure_2')
    fig,axs=plt.subplots(1,2,figsize=(9,3.5));sh=T['shortened_rays']
    for r,g in sh[sh.panel=='E3_11'].groupby('rule'):axs[0].loglog(g.fraction,g.median_error,'o-',label=r)
    for (p,r),g in sh[(sh.panel!='E5')&sh.rule.isin(['Local GGN','Slope'])].groupby(['panel','rule']):axs[1].plot(g.fraction,g.wrong_pct,'o-' if r=='Slope' else '--',label=p+' '+r,ms=3)
    axs[0].set(xlabel='Ray fraction',ylabel='Median absolute error');axs[1].set(xlabel='Ray fraction',ylabel='Wrong ordering (%)');axs[0].legend(fontsize=7);axs[1].legend(fontsize=5,ncol=2);save(fig,'figure_3')
    fig,axs=plt.subplots(1,2,figsize=(12,10));m=T['by_checkpoint'];m=m[~m.panel.isin(['E2_11','E4_11'])].copy();
    for ax,subset in zip(axs,[m[m.panel!='E5'],m[m.panel=='E5']]):
        y=np.arange(len(subset));ax.scatter(subset['Local GGN'],y,facecolors='none',edgecolors='C0',label='Local GGN');ax.scatter(subset['Slope at 1/2'],y,color='C0',label='Midpoint');ax.scatter(subset['Two slopes'],y,marker='|',color='k',label='Two slopes');ax.set_yticks(y,[p+' '+s for p,s in zip(subset.panel,subset.model)],fontsize=7);ax.invert_yaxis();ax.set_xlabel('Wrong ordering (%)');ax.legend(fontsize=7)
    save(fig,'figure_4')
    fig,axs=plt.subplots(1,3,figsize=(11,3.5));
    for p,ax in zip(('E4_6','E4_11','E5'),axs):
        for r,g in T['risk_coverage'][T['risk_coverage'].panel==p].groupby('rule'):ax.plot(g.coverage,g.risk,label=r)
        ax.set(xlim=(60,100),xlabel='Coverage (%)',ylabel='Risk (%)',title=p);ax.legend(fontsize=6)
    save(fig,'figure_5_core_curves')
    fig,axs=plt.subplots(1,2,figsize=(9,3.5));
    for (group,target,r),g in T['weight_shortening'].groupby(['group','target','rule']):
        label=f'{group} {r}' if target==.25 else None;style='o-' if r=='Slope' else 's--';axs[0].loglog(g.fraction,g.median_error,style,label=label,ms=3);axs[1].plot(g.fraction,g.wrong_pct,style,label=label,ms=3)
    axs[0].set(xlabel='Fraction of target',ylabel='Median absolute error');axs[1].set(xlabel='Fraction of target',ylabel='Wrong ordering (%)');axs[0].legend(fontsize=7);save(fig,'figure_6')
    fig,axs=plt.subplots(1,5,figsize=(13,3.4));
    for ax,p in zip(axs,['E2_11','E3_11','E4_11','E2_6','E4_6']):
        d=ds[p];z=d[d.resolved];B=z.d-z.P;op=z.P*B<0;rev=wrong(z.P,z.d)
        for mask,color,label in [(~op,'C0','Same sign'),(op&~rev,'0.55','Opposite, smaller'),(rev,'C3','Reversal')]:ax.scatter(z.P[mask],B[mask],s=1,alpha=.25,c=color,label=label)
        limit=1.05*max(abs(z.P).max(),abs(B).max());x=np.r_[-np.geomspace(limit,1e-5,100),0,np.geomspace(1e-5,limit,100)];ax.plot(x,-x,'k--',lw=.5);ax.set(xscale='symlog',yscale='symlog',xlim=(-limit,limit),ylim=(-limit,limit),xlabel='P',ylabel='B' if p=='E2_11' else '',title=p+'\n'+f'{pct(rev):.1f}% reversed');ax.set_xscale('symlog',linthresh=1e-5);ax.set_yscale('symlog',linthresh=1e-5);ticks=[v for v in [-10,-.01,-1e-5,0,1e-5,.01,10] if abs(v)<=limit];ax.set_xticks(ticks);ax.tick_params(axis='x',labelrotation=45,labelsize=7)
    axs[0].legend(fontsize=6)
    save(fig,'figure_S1')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();main(a.out)
