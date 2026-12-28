import hashlib, inspect, json, sys, textwrap
from pathlib import Path
import torch
from torchvision import transforms
H=Path(__file__).resolve().parent
BASE=Path(__import__('os').environ['FR_LEGACY_STORAGE']); ADS=BASE/'Notebooks/ADSv3'; DATA=Path(__import__('os').environ['FR_IMAGENET_VAL'])
SPECS=json.loads((H/'MODELS.json').read_text())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def locate(case):
    spec=SPECS[case]; root=ADS/'checkpoints'/('public_naver_ropevit_imagenet1k' if case=='naver' else 'public_nonrotary_imagenet1k'); folder=root/spec['folder']; path=folder/spec['file']
    assert path.stat().st_size==spec['bytes'],str(path)
    assert sha(path)==spec['sha256'],f'checkpoint SHA mismatch {path}'
    if case=='naver':cfg={'input_size':[3,224,224],'crop_pct':.875,'interpolation':'bicubic','mean':[.485,.456,.406],'std':[.229,.224,.225]}
    else:
        cp=folder/'config.json'; assert sha(cp)==spec['config_sha256']; d=json.loads(cp.read_text()); assert d['architecture']==spec['arch'] and d['num_classes']==1000; cfg=d['pretrained_cfg']; assert cfg['crop_mode']=='center'
    return path,cfg

def tf(cfg):
    assert cfg['input_size']==[3,224,224] and cfg['interpolation']=='bicubic'
    # floor as timm transforms_imagenet_eval; single scalar => shorter edge
    return transforms.Compose([transforms.Resize(int(224/cfg['crop_pct']),interpolation=transforms.InterpolationMode.BICUBIC),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(cfg['mean'],cfg['std'])])

def prepare_swin_state(model, state):
    # timm 1.0.22 regenerates these deterministic, non-persistent buffers.
    # Compare them before dropping them from the serialized state; do not
    # discard any trained parameter or relax strict loading.
    expected=model.state_dict()
    buffers=dict(model.named_buffers())
    out=dict(state)
    checked=[]
    for k in sorted(set(state)-set(expected)):
        suffix=k.rsplit('.',1)[-1]
        if suffix not in ('relative_position_index','attn_mask') or k not in buffers:
            raise RuntimeError(f'Unexpected Swin checkpoint key: {k}')
        a,b=state[k],buffers[k]
        if suffix=='relative_position_index':
            if a.numel()!=b.numel() or not torch.equal(a.reshape(-1),b.reshape(-1)):
                raise RuntimeError(f'Swin regenerated index differs: {k}: {list(a.shape)} vs {list(b.shape)}')
        elif a.shape!=b.shape or not torch.equal(a,b):
            raise RuntimeError(f'Swin regenerated mask differs: {k}: {list(a.shape)} vs {list(b.shape)}')
        checked.append(dict(key=k,checkpoint_shape=list(a.shape),runtime_shape=list(b.shape),values_equal=True))
        del out[k]
    return out,checked

def build(case):
    import timm
    path,cfg=locate(case)
    if case=='naver':
        assert timm.__version__=='0.3.2',timm.__version__
        sys.path.insert(0,str(ADS/'vendor/rope-vit_step9/deit'))
        import models_v2 as mod
        model=mod.deit_base_patch16_LS(pretrained=False,img_size=224,num_classes=1000)
        state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if 'model' in state:state=state['model']
    else:
        assert timm.__version__=='1.0.22',timm.__version__
        from safetensors.torch import load_file
        model=timm.create_model(SPECS[case]['arch'],pretrained=False,num_classes=1000)
        state=load_file(str(path),device='cpu')
    verified_buffers=[]
    if case=='swin': state,verified_buffers=prepare_swin_state(model,state)
    model.load_state_dict(state,strict=True); del state
    params=dict(model.named_parameters())
    if case in ('naver','deit','augreg'):
        keys=['pos_embed']; assert tuple(params[keys[0]].shape)==(1,196 if case=='naver' else 197,768)
    elif case=='swin':
        keys=sorted(k for k in params if k.endswith('.attn.relative_position_bias_table')); assert len(keys)==24 and all(params[k].shape[0]==169 for k in keys)
    else:
        keys=sorted(k for k in params if '.attn.rel_pos.mlp.' in k); assert len(keys)==48,keys
        assert not any(k.endswith('pos_embed') for k in params)
    mods=[(n,m) for n,m in model.named_modules() if n.endswith('.attn')]; assert len(mods)==(24 if case=='swin' else 12)
    cls={type(m) for _,m in mods}; assert len(cls)==1; cls=cls.pop()
    files={str(Path(inspect.getfile(c))):sha(Path(inspect.getfile(c))) for c in {type(model),cls,*[type(m.rel_pos) for _,m in mods if getattr(m,'rel_pos',None) is not None]}}
    meta=dict(case=case,checkpoint=str(path),sha256=sha(path),config=cfg,timm=timm.__version__,timm_file=timm.__file__,source_sha256=files,torch=str(torch.__version__),keys={k:list(params[k].shape) for k in keys},dimension=sum(params[k].numel() for k in keys))
    if case=='swin': meta['verified_regenerated_buffers']=verified_buffers
    return model.eval().requires_grad_(False).cuda(),cls,keys,meta

def instrument(model,cls,case,rec):
    original=cls.forward; src=textwrap.dedent(inspect.getsource(original))
    if case=='swin':
        anchor='attn = attn + self._get_rel_pos_bias()'
        assert src.count(anchor)==1, 'Swin attention capture anchor mismatch'
        lines=src.splitlines()
        i=next(i for i,v in enumerate(lines) if v.strip()==anchor)
        indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]
        lines.insert(i+1,indent+'self._nr_capture(attn, mask)')
        src='\n'.join(lines)+'\n'
    else:
        anchor='attn = attn.softmax(dim=-1)'; assert src.count(anchor)==1
        lines=src.splitlines(); i=next(i for i,v in enumerate(lines) if v.strip()==anchor); indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]; lines.insert(i,indent+'self._nr_capture(attn)'); src='\n'.join(lines)+'\n'
    env=dict(original.__globals__); exec(compile(src,'<nr_attention>','exec'),env); cls.forward=env['forward']
    names=[]
    for name,m in model.named_modules():
        if type(m) is cls:
            m._nr_capture=lambda z,mask=None,name=name:rec.capture(name,z,mask); names.append(name)
    assert len(names)==(24 if case=='swin' else 12)
    return src,names

def make_space(model,keys):
    params=dict(model.named_parameters()); base=[params[k].detach() for k in keys]; d=sum(x.numel() for x in base)
    def call(delta,x):
        repl={k:p+v.reshape_as(p) for k,p,v in zip(keys,base,delta.split([p.numel() for p in base]))}
        return torch.func.functional_call(model,repl,(x,),strict=False)
    return d,call
