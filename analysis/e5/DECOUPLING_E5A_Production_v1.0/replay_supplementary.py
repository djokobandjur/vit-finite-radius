"""Independent replay of E5 supplementary criteria from archived case records.
Not the original supplementary analysis script. No model calls or fitting.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
from core import SPEC, ROWS, MODES, read_case, predictions, score, audit_index, save

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    models=SPEC['models']; K,N=len(models),len(ROWS)
    shape=(K,N,2)
    v={k:np.empty(shape) for k in ('D','P0','mid','m2','three','clean','quarter','threequarter','loss_half','Q4','Q2')}
    keep=np.zeros(shape,bool); audit_nodes=0; nodes=0
    max_reverse=max_fd=0.0
    for j,m in enumerate(models):
        for i in range(N):
            r=read_case(m,i)
            assert r['status']=='PASS'
            for k,mode in enumerate(MODES):
                a=r['modes'][mode]; rays=a['rays']; p=predictions(rays); sc=score(rays,p)
                assert all(a[x]==sc[x] for x in ('D','P0','mid','m2','three','accepted'))
                for x in ('D','P0','mid','m2','three'):v[x][j,i,k]=sc[x]
                keep[j,i,k]=sc['accepted']
                v['clean'][j,i,k],v['quarter'][j,i,k],_,v['threequarter'][j,i,k]=p['l']
                n0,n1=[ray['nodes'] for ray in rays]
                v['loss_half'][j,i,k]=(n1[2]['CE']-n1[0]['CE'])-(n0[2]['CE']-n0[0]['CE'])
                g=np.array([b['G']-a['G'] for a,b in zip(n0,n1)])
                v['Q4'][j,i,k]=p['l'][0]+float(g@np.array([1/12,1/4,1/12,1/12]))
                v['Q2'][j,i,k]=p['l'][0]+float(g@np.array([1/6,0,1/3,0]))
                assert a['audit_performed']==audit_index(i)
                if a['audit_performed']:assert a['numerical_ok'] is True
                for ray in rays:
                    assert [n['t'] for n in ray['nodes']]==[0,.25,.5,.75]
                    assert np.isfinite(ray['endpoint'])
                    for n in ray['nodes']:
                        nodes+=1
                        assert all(np.isfinite(n[x]) for x in ('CE','L','G'))
                        if a['audit_performed']:
                            b=n['audit']; ref=b['reference']; audit_nodes+=1
                            assert b['fast_match'] and ref['pass_numerical']
                            max_reverse=max(max_reverse,abs(ref['reverse']-ref['L']))
                            max_fd=max(max_fd,min(abs(x-ref['L']) for x in ref['fd'].values()))
                        else:assert 'audit' not in n
    assert np.all(v['D']!=0)
    err={x:np.sign(y)!=np.sign(v['D']) for x,y in v.items() if x not in ('D')}
    err['always_full']=v['D']<0
    def signflip(d):
        d=np.asarray(d,dtype=np.int64); observed=abs(int(d.sum())); hits=0
        for signs in itertools.product((-1,1),repeat=len(d)):
            hits+=abs(sum(int(x)*s for x,s in zip(d,signs)))>=observed
        return hits/(2**len(d))
    d1=(err['mid'].astype(int)-err['P0']).sum(axis=(1,2))
    d2=(err['m2'].astype(int)-err['mid']).sum(axis=(1,2))
    own=np.array([m.startswith(('deit_P','swin_P')) for m in models])
    def test(d):
        return dict(mean_difference_pp=float(d.mean()*100/(N*2)),
                    exact_two_sided_signflip_p=signflip(d),
                    public_difference_pp=float(d[~own].mean()*100/(N*2)),
                    own_difference_pp=float(d[own].mean()*100/(N*2)),
                    improved=int((d<0).sum()),tied=int((d==0).sum()))
    eligible=keep.mean(axis=(1,2))>=.5
    selected=keep & eligible[:,None,None]
    margin=np.zeros(shape,bool)
    order=np.argsort(-np.abs(v['mid']).ravel(),kind='stable')
    margin.ravel()[order[:int(keep.sum())]]=True
    # Reuse the same image cluster in each model and calibration. Fixed observed selection.
    rng=np.random.default_rng(20261225)
    out={k:[] for k in ('selected_pooled','selected_macro','selected_coverage','check_minus_margin')}
    sn=selected.sum(axis=(0,2)); sw=(selected&err['mid']).sum(axis=(0,2))
    mn=selected[eligible].sum(axis=2); mw=(selected[eligible]&err['mid'][eligible]).sum(axis=2)
    cn=keep.sum(axis=(0,2)); cw=(keep&err['mid']).sum(axis=(0,2))
    bn=margin.sum(axis=(0,2)); bw=(margin&err['mid']).sum(axis=(0,2))
    for _ in range(100):
        w=rng.multinomial(N,np.full(N,1/N),size=100)
        out['selected_pooled'].extend((w@sw)/(w@sn))
        out['selected_macro'].extend(((w@mw.T)/(w@mn.T)).mean(axis=1))
        out['selected_coverage'].extend((w@sn)/(K*N*2))
        out['check_minus_margin'].extend((w@cw)/(w@cn)-(w@bw)/(w@bn))
    result=dict(
        contrasts=K*N*2, stored_nodes=nodes, audited_nodes=audit_nodes,
        max_archived_reverse_error=max_reverse,max_archived_best_fd_error=max_fd,
        errors={x:int(e.sum()) for x,e in err.items()},
        criterion_A=dict(rejected_models=[m for m,e in zip(models,eligible) if not e],
                         accepted=int(selected.sum()),wrong=int((selected&err['mid']).sum()),
                         coverage=float(selected.mean()),pooled_upper95=float(np.quantile(out['selected_pooled'],.95)),
                         macro_upper95=float(np.quantile(out['selected_macro'],.95))),
        criterion_B=test(d1),criterion_C=test(d2),
        criterion_D=dict(accepted=int(keep.sum()),check_errors=int((keep&err['mid']).sum()),
                         margin_errors=int((margin&err['mid']).sum()),
                         difference_pp=float(((keep&err['mid']).sum()-(margin&err['mid']).sum())/keep.sum()*100),
                         CI95_pp=[float(x*100) for x in np.quantile(out['check_minus_margin'],[.025,.975])]),
        patterns=dict(mid_better=int((d1<0).sum()),two_slopes_no_worse=int((d2<=0).sum()),
                      coverage_over_70=int((keep.mean(axis=(1,2))>.7).sum()),
                      max_risk_among_eligible=float(((keep&err['mid']).sum(axis=(1,2))/keep.sum(axis=(1,2)))[eligible].max())),
        notes='Independent supplementary replay; fixed observed selectors, 10000 shared-image bootstrap draws, seed 20261225. Not the original supplementary script. Model sign-flip inference is nominal for this fixed panel.'
    )
    save(args.out,result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
