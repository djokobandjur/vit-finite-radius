"""Run with the path of the extracted E4 archive. No torch required."""
from pathlib import Path
import hashlib,json,math,sys
import pandas as pd
from policy import predict,screen
assert __debug__
base=Path(sys.argv[1]);src=base/'DECOUPLING_E4_Progressive_v1';root=src.with_name(src.name+'_results')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
cf=src/'output/candidate.json'; candidate=load(cf)
assert sha(cf)=='252d62b5c153ca2a604bd65a509d7a318619e181d25f7539dcfeb17e6a165ecd'
assert sha(src/'policy.py')==sha(Path(__file__).with_name('policy.py'))
mp=src/'E4_candidate_v1.json';imgs=load(mp)
assert len(imgs)==1024 and all(len(set(im[k] for im in imgs))==1024 for k in ['path','sha256','image_id'])
assert not set(candidate['train_images']).intersection(im['path'] for im in imgs)
rows=[]
for mdir in sorted(root.glob('*/E4')):
 m=mdir.parent.name; lock=load(mdir/'frozen.json')
 assert lock['candidate']==sha(cf) and lock['manifest']==sha(mp) and lock['phase']=='E4'
 assert all(sha(src/k)==v for k,v in lock['code'].items())
 assert len(list((mdir/m).glob('*/result.json')))==2048
 for i,im in enumerate(imgs):
  for metric in ['raw','centered']:
   path=mdir/m/f'{i:04d}_{metric}'; rec=load(path/'result.json')
   assert (rec['index'],rec['model'],rec['metric'],rec['phase'],rec['manifest'],rec['pins'])==(i,m,metric,'E4',lock['manifest'],lock['models'][m])
   dig=rec['receipts']
   assert len(dig)==3 and all(sha(path/k)==v for k,v in dig.items())
   a,b,r=[load(path/k) for k in ['01_early.json','02_B.json','03_reference.json']]
   assert a['key']==dict(model=m,image_id=im['path'],metric=metric,manifest_sha256=lock['manifest'])
   assert a['candidate']==lock['candidate'] and b['previous']==dig['01_early.json'] and r['previous']==dig['02_B.json']
   f=a['features'];P0=f['L0']+f['G0']/2; assert P0==a['P0']
   scores=predict(f,candidate)
   for k,v in scores.items():
    av=a['scores'][k];assert abs(av['risk']-v['risk'])<1e-12 and av['retain']==v['retain']
   s,h=r['refs'];P=(h['L']+h['IG'])-(s['L']+s['IG']);D=h['D']-s['D']
   assert P==r['P'] and D==r['D'] and D*P*P0!=0
   ok=s['status']==h['status']=='PASS';assert ok==(rec['status']=='PASS')
   Y0=P0*D<0;Y=P*D<0
   assert (r['Y0'],r['Y'])==((Y0,Y) if ok else (None,None))
   B=b['B'];acc=B['accepted'];err=B['pred']!=Y if acc else None
   assert r['B_error']==(err if ok else None)
   assert (B['P']*B['D']<0 if acc else None)==B['pred']
   q=screen(B['P'],B['D'],candidate['qb']) if acc else None
   if acc:assert q['flag']==b['screen']['flag'] and abs(q['q']-b['screen']['q'])<1e-12
   nodes={(v['ray'],v['t']):v for v in B['observed_nodes']}
   def diff(t):return nodes[1,t]['CE']-nodes[0,t]['CE']
   assert abs(diff(0))<1e-9
   rows.append(dict(model=m,image=im['path'],metric=metric,status=rec['status'],**f,P0=P0,P=P,D=D,Y0=int(Y0),Y=int(Y),
        CE25=diff(.25)-diff(0),CE50=diff(.5)-diff(0),B_P=B['P'],B_D=B['D'],accept=int(acc),err=int(err) if acc else None,q=q['q'] if acc else None,flag=int(q['flag']) if acc else None,
        gap=abs(B['D']-D),max_n=max(s['n'],h['n']),closure=max(abs(h['closure']),abs(s['closure'])),IR=h['IR']-s['IR'],
        **{k:v['risk'] for k,v in scores.items()},**{'keep_'+k:int(v['retain']) for k,v in scores.items()}))
 print(m, len(rows),flush=True)
d=pd.DataFrame(rows);assert len(d)==12288
print(d.groupby(['model','status']).agg({'err':'sum','flag':'sum','accept':'sum','Y0':'sum','Y':'sum','gap':'max','max_n':'max'}).to_string())
d.to_csv('E4_verified.csv',index=False)
