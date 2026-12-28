"""Verify the reduced numeric inputs against the original external archives."""
import argparse,csv,hashlib,io,json,tarfile
from collections import defaultdict
from pathlib import Path
import numpy as np

def sha(b):return hashlib.sha256(b).hexdigest()
def run(root,here):
    sources=list(csv.DictReader((here/'nonrotary_sources.csv').open())); dev=list(csv.DictReader((here/'development_endpoints.csv').open()))
    wants=defaultdict(dict)
    for r in sources:
        for k,h in [('member','sha256'),('E_summary_member','E_summary_sha256'),('AC_summary_member','AC_summary_sha256')]:wants[r['archive']][r[k]]=r[h]
    for r in dev:wants[r['archive']][r['member']]=r['sha256']
    count=0;cache={}
    for archive,members in wants.items():
        seen=set()
        with tarfile.open(root/archive,'r|gz') as t:
            for m in t:
                if m.name not in members:continue
                assert m.isfile() and m.name not in seen
                b=t.extractfile(m).read();assert sha(b)==members[m.name],m.name
                cache[archive,m.name]=b;seen.add(m.name);count+=1
        assert seen==set(members)
    with np.load(here/'nonrotary_E_damage.npz',allow_pickle=False) as a:
        for r in sources:
            p=r['archive']; e=json.loads(cache[p,r['E_summary_member']]);ac=cache[p,r['AC_summary_member']];assert sha(ac)==e['AC_sha'];k='S1_matched' if r['role']=='S1' else 'full_matched';assert e['results'][k]['sha256']==r['sha256']
            with np.load(io.BytesIO(cache[p,r['member']]),allow_pickle=False) as z:assert np.array_equal(z['damage'],a[r['model']+'__'+r['role']])
            assert abs(a[r['model']+'__'+r['role']].mean()-float(r['mean_damage']))<1e-14
    for r in dev:
        a=json.loads(cache[r['archive'],r['member']]);
        if r['panel']=='e26':clean=a['clean_A'];end=a['records'][r['source_ray']]['CE_A']
        else:ray,cal=r['source_ray'].split('/');clean=a['setup']['clean'];end=a['results'][ray][cal]['CE_A']
        assert clean==float(r['clean_ce']) and end==float(r['perturbed_ce'])
    print('PASS',count,'unique archived members;',len(sources),'per-ray arrays;',len(dev),'development endpoint pairs')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archives',type=Path,required=True);p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();run(a.archives,a.data)
