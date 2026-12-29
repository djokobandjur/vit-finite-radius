"""Model adapters for the E5-B 12-checkpoint panel.

Fail closed when historical weights or exact forward implementation cannot be established;
no network fetching, no auto-download, no pretrained=True.
"""
from pathlib import Path
from core import ROOT,sha

GENERIC={
'augreg_vit_small':'vit_small_patch16_224.augreg_in1k',
'deit_base':'deit_base_patch16_224.fb_in1k',
'swin_tiny':'swin_tiny_patch4_window7_224.ms_in1k',
'swinv2_tiny':'swinv2_tiny_window8_256.ms_in1k',
'beit_base':'beit_base_patch16_224.in22k_ft_in22k_in1k',
'beitv2_base':'beitv2_base_patch16_224.in1k_ft_in1k',
'relpos_small':'vit_relpos_small_patch16_224.sw_in1k',
'medium_reg1':'vit_medium_patch16_reg1_gap_256.sbb_in1k'
}

def public(name,spec,timm,torch):
 from safetensors.torch import load_file
 from timm.data import resolve_model_data_config,create_transform
 timm_name=GENERIC[name]
 roots=[Path('/lustre/data/djoko.bandjur.ftnkm/Notebooks/DECOUPLING/HF_Public_Models'),ROOT/'HF_Public_Models']
 cp=next((r/timm_name/'model.safetensors' for r in roots if (r/timm_name/'model.safetensors').is_file()),None)
 assert cp is not None,(name,'local public weights unavailable')
 assert sha(cp)==spec['sha256'],('checkpoint digest mismatch',name)
 model=timm.create_model(timm_name,pretrained=False)
 state=load_file(str(cp))
 # Some versions serialize deterministic buffer indices; preserve existing generated buffers.
 buf=dict(model.named_buffers())
 for k in set(state)-set(model.state_dict()):
  assert k in buf and k.endswith(('.relative_position_index','.attn_mask')) and torch.equal(state[k],buf[k]),('unexpected checkpoint key',k)
  state.pop(k)
 model.load_state_dict(state,strict=True)
 return model,create_transform(**resolve_model_data_config(model),is_training=False)

def construct(name,spec,timm,torch):
 from timm.data import resolve_model_data_config,create_transform
 if name in GENERIC:return public(name,spec,timm,torch)
 if name=='moco_v3_base':
  import importlib.util
  path=ROOT/'DECOUPLING_P43_E2_Bridge_v1/worker.py'
  sp=importlib.util.spec_from_file_location('e7_bridge_worker',path);W=importlib.util.module_from_spec(sp);sp.loader.exec_module(W)
  old=W.Model('moco_base')
  assert old.pin['checkpoint']==spec['sha256']
  return old.model,old.tf
 if name=='rope_mixed_deit_base':
  source=ROOT/'DECOUPLING_E4_Progressive_v1'
  assert (source/'naver_operator.py').is_file()
  import sys
  if str(source) not in sys.path:sys.path.insert(0,str(source))
  inventory=ROOT/'DECOUPLING_P4_NIGHT_v2'
  assert (inventory/'inventory.py').is_file()
  sys.path.insert(0,str(inventory))
  from naver_operator import load_model
  m,op,h=load_model('rope_mixed_deit_base_patch16_LS')
  assert h==spec['sha256']
  # Retain the live RoPE FP64 patch from the archived source; weight-space changes only.
  return m,create_transform(**resolve_model_data_config(m),is_training=False)
 if name=='own_deit_P1':
  import importlib.util,sys
  path=ROOT/'DECOUPLING_E5A_Preflight_v0.6/preflight.py'
  assert path.is_file()
  s=importlib.util.spec_from_file_location('e5a_pinned_own_deit',str(path));mod=importlib.util.module_from_spec(s);sys.modules[s.name]=mod;s.loader.exec_module(mod)
  a=mod.SPECS['deit_P1'];assert a['checkpoint_sha256']==spec['sha256']
  m=mod.Operator(a,torch);m.fp64()
  from torchvision import transforms
  tf=transforms.Compose([transforms.Resize(256,interpolation=transforms.InterpolationMode.BICUBIC),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
  return m.model,tf
 if name=='dinov2_small_reg4':
  import sys
  from pathlib import Path
  source=ROOT/'DECOUPLING_P43_E2_DINO_APE_HeadFix_v1'
  code=source/'worker_dino_ape_headfix.py'
  assert code.is_file() and sha(code)=='3469206d96c8a63aced7ae45c302ce01a6f91e909f8fcac2ed5af53d26a9de89'
  if str(source) not in sys.path:sys.path.insert(0,str(source))
  import worker_dino_ape_headfix as DN
  DN.check_source()
  old=DN.DinoModel('dino_ape')
  assert old.cfg['model']['backbone']['sha256']==spec['sha256'],('DINOv2 backbone digest',old.cfg['model']['backbone']['sha256'])
  return old.model,old.tf
 raise ValueError(name)
