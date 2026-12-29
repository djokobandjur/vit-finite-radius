from core import *
import re
DATA=Path('/lustre/data/djoko.bandjur.ftnkm/datasets/ImageNet_val_full/ILSVRC2012_val_imagefolder/val')
def iid(p):return int(re.search(r'(\d+)\.[^.]+$',str(p)).group(1))
def main():
 man=read(HERE/'source/A_C_samples.json'); used=set(read(HERE/'source/used_ids.json'))
 for rows in [*man['splits'].values(),read(HERE/'source/E5_candidate_v1.json'),read(HERE/'source/E6_candidate_v1.json')]:
  used.update(iid(r['path']) for r in rows)
 files=sorted(DATA.glob('*/*.JPEG'));assert len(files)==50000
 excluded={sha(p) for p in files if iid(p) in used}; selected=[]
 for p in sorted((p for p in files if iid(p) not in used),key=lambda p:hashlib.sha256(('E7-v1|'+p.stem).encode()).hexdigest()):
  h=sha(p)
  if h in excluded:continue
  excluded.add(h);selected.append(dict(path=str(p.relative_to(DATA)),label=man['class_to_idx'][p.parent.name],sha256=h,image_id=p.stem))
  if len(selected)==1024:break
 assert len(selected)==1024
 out=HERE/'E7_images.json'
 if out.exists():assert read(out)==selected
 else:save_json(out,selected)
 print('PASS',len(used),len(selected),sha(out))
if __name__=='__main__':main()
