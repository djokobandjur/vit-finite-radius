#!/usr/bin/env python3
"""Extract original per-ray records and ray metadata for the frozen E6 analysis.
Read-only extraction; pass an uncompressed tar or a tar.gz. Output contains no image pixels or model weights.
"""
import argparse, csv, gzip, hashlib, json, math, re, tarfile
from pathlib import Path
import orjson

KEYS=['model','group','calibration','image_id','ray']
NUMBERS=['CE'+s for s in ['0','125','25','50','75','875','1']]+[k+s for k in ['L','G'] for s in ['0','125','25','50','75','875']]
RAY_COLUMNS='model group factor layers dimension weights_sha256 S1_sha256 Full_sha256 clean_dev_ce R best_100 best_200 best_400 second_100 dev_S1_layer dev_Full_layer dev_S1_output dev_Full_output rho_S1_layer rho_Full_layer rho_S1_output rho_Full_output seconds'.split()

def extract(paths, out):
    out.mkdir(parents=True,exist_ok=True); keys=set(); info={}; audit={}; identities={}; case_identities={}; writers={}; handles=[]; counts={}
    try:
        for path in paths:
            with tarfile.open(path,'r:') if str(path).endswith('.tar') else tarfile.open(path,'r|gz',bufsize=65536) as t:
                for m in t:
                    if not m.isfile() or '/main/' not in m.name: continue
                    if m.name.endswith('/rays.json'):
                        a=json.load(t.extractfile(m)); f=float(a['factor']); k=f,a['model'],a['group']; assert k not in info
                        ident=a.get('identity',a['spec_identity']); assert ident['factor']==f
                        assert a['checkpoint']==a['spec_identity']['weights']
                        r={k:a[k] for k in ['model','group','factor','layers','dimension','clean_dev_ce','R','best_100','best_200','best_400','second_100','seconds']}
                        r.update(weights_sha256=a['checkpoint'],S1_sha256=a['sha256']['S1'],Full_sha256=a['sha256']['Full'])
                        for ray in ['S1','Full']:
                            for cal,target in [('layer',.03),('output',.05)]:
                                key=ray+'_'+cal; q=a['calibration'][key]; assert q['done'] and abs(q['rho']-target*f)<=2e-5
                                r['rho_'+key]=q['rho']; r['dev_'+key]=a['A_CE'][key]
                        info[k]=r; identities[k]=ident
                    elif re.search(r'/cases/\d+_(layer|output)\.json$',m.name):
                        a=orjson.loads(t.extractfile(m).read()); f=float(a['identity']['factor']); assert len(a['rows'])==2; seen_ray=set()
                        if f not in writers:
                            h=gzip.open(out/f'cases_{f:g}.csv.gz','wt',newline='',compresslevel=1);handles.append(h);w=csv.DictWriter(h,fieldnames=KEYS+NUMBERS+['audit']);w.writeheader();writers[f]=w
                        for r in a['rows']:
                            k=f,*(r[x] for x in KEYS); assert k not in keys;keys.add(k); seen_ray.add(r['ray']);assert set(r)==set(KEYS+NUMBERS+['audit'])
                            assert all(math.isfinite(r[x]) for x in NUMBERS); assert r['audit'] in ('','PASS','FAIL'); writers[f].writerow(r)
                            if r['audit']:
                                audit.setdefault(f,[]).append({**{x:r[x] for x in KEYS},'status':r['audit']})
                            counts[f]=counts.get(f,0)+1
                        assert seen_ray=={'S1','Full'} and all(a['rows'][0][x]==a['rows'][1][x] for x in KEYS[:-1])
                        k=f,a['rows'][0]['model'],a['rows'][0]['group']
                        if k in case_identities: assert case_identities[k]==a['identity']
                        else: case_identities[k]=a['identity']
    finally:
        for h in handles:h.close()
    assert counts=={.25:98304,.5:98304,1.:98304}; assert len(info)==72; assert identities==case_identities
    for f in [.25,.5,1.]:
        with open(out/f'rays_{f:g}.csv','w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=RAY_COLUMNS);w.writeheader();w.writerows(r for k,r in sorted(info.items()) if k[0]==f)
    for (f,m,g),r in info.items():
        if f==.25:continue
        b=info[.25,m,g]; assert all(r[x]==b[x] for x in ['weights_sha256','S1_sha256','Full_sha256','dimension','layers']); assert identities[f,m,g]['parent']==identities[.25,m,g]
    sets=[{k[1:] for k in keys if k[0]==f} for f in [.25,.5,1.]];assert sets[0]==sets[1]==sets[2]
    summary={'rows':counts,'ray_records':len(info),'calibrations':len(info)*4,'max_calibration_error':max(abs(r['rho_'+ray+'_'+cal]-target*f) for (f,m,g),r in info.items() for ray in ['S1','Full'] for cal,target in [('layer',.03),('output',.05)]),'audit_counts':{f:{s:sum(a['status']==s for a in v) for s in ['PASS','FAIL']} for f,v in audit.items()},'audit_failures':[{'factor':f,**a} for f,v in audit.items() for a in v if a['status']=='FAIL'],'same_case_keys':True,'same_recorded_vector_sha256':True}
    (out/'weight_extraction_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);p.add_argument('followup',type=Path);p.add_argument('out',type=Path);a=p.parse_args();extract([a.base,a.followup],a.out)
