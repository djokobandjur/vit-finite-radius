import hashlib, inspect, json, textwrap, math, os
from pathlib import Path
from functools import partial
import torch
from torch import nn
from torchvision import transforms
H=Path(__file__).resolve().parent
BASE=Path(__import__('os').environ['FR_LEGACY_STORAGE']); DATA=Path(__import__('os').environ['FR_IMAGENET_VAL'])
MODELS=Path(os.environ.get('SA_MODELS_ROOT',str(BASE/'Notebooks/ADSv3/checkpoints/public_nonrotary_imagenet1k')))
MOCO={'SA1':('linear-vit-b-300ep.pth.tar',768,349403595,'9f583fb485607a2b894af4fa025e63bd24a9b89c8b5f0c2f211f1f44144873c6'),'SA2':('linear-vit-s-300ep.pth.tar',384,89799627,'b0f7b02a5c030628ad6166c75b47c70317cf0f891656e434e39e55377aac5032')}
DINO=['dinov2_vits14_reg4_pretrain.pth','alibi_dv2_vits14_reg4.pth','dinov2_vits14_reg4_linear_head.pth','dinov2_vits14_reg4_linear4_head.pth']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def locate(name):
    paths=sorted(MODELS.rglob(name))
    if len(paths)!=1: raise RuntimeError(f'Expected exactly one {name} below {MODELS}, found {paths}')
    return paths[0]
def filemeta(p):return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
def load(p):
    obj=torch.load(p,map_location='cpu',weights_only=True)
    for k in ('state_dict','model','backbone'):
        if isinstance(obj,dict) and k in obj and isinstance(obj[k],dict):obj=obj[k];break
    if not isinstance(obj,dict) or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in obj.items()):raise ValueError(f'Unknown checkpoint schema: {p}; top keys {list(obj)[:20]}')
    obj=dict(obj); stripped=[]
    for prefix in ('module.','model.','backbone.','vit.'):
        if obj and all(k.startswith(prefix) for k in obj):obj={k[len(prefix):]:v for k,v in obj.items()};stripped.append(prefix)
    return obj,stripped

def tf():return transforms.Compose([transforms.Resize(256,interpolation=transforms.InterpolationMode.BILINEAR),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
def check_timm():
    import timm
    if timm.__version__!='1.0.22':raise RuntimeError(f'Wrong timm {timm.__version__}')
    return timm

def sincos(dim):
    x,y=torch.meshgrid(torch.arange(14,dtype=torch.float32),torch.arange(14,dtype=torch.float32),indexing='ij'); w=1/(10000.**(torch.arange(dim//4,dtype=torch.float32)/(dim//4)))
    a=x.flatten()[:,None]*w; b=y.flatten()[:,None]*w
    return torch.cat([torch.zeros(1,dim),torch.cat([a.sin(),a.cos(),b.sin(),b.cos()],1)],0)[None]

def build_moco(job):
    timm=check_timm(); name,dim,n,h=MOCO[job]; p=locate(name); meta=filemeta(p)
    assert meta['bytes']==n and meta['sha256']==h,meta
    from timm.models.vision_transformer import VisionTransformer
    model=VisionTransformer(img_size=224,patch_size=16,embed_dim=dim,depth=12,num_heads=12,mlp_ratio=4,qkv_bias=True,norm_layer=partial(nn.LayerNorm,eps=1e-6),num_classes=1000)
    state,prefix=load(p); model.load_state_dict(state,strict=True)
    assert tuple(model.pos_embed.shape)==(1,197,dim)
    error=float((model.pos_embed.detach()-sincos(dim)).abs().max()); assert error<2e-6,('fixed sinusoidal mismatch',error)
    cls=type(model.blocks[0].attn); assert len(model.blocks)==12 and all(type(b.attn)==cls and b.attn.num_heads==12 for b in model.blocks)
    meta.update(timm=timm.__version__,torch=str(torch.__version__),checkpoint_prefix=prefix,dimension=model.pos_embed.numel(),keys={'pos_embed':list(model.pos_embed.shape)},sinusoidal_max_abs_error=error,heads=12,source_sha256=filemeta(Path(inspect.getfile(cls))),space='fixed_table_additive',preprocess='resize256 bilinear, center224, ImageNet mean/std',reference='modern timm reconstruction; no original runtime replay yet')
    return model.eval().requires_grad_(False).cuda(),cls,['pos_embed'],meta

def instrument(model,cls,rec):
    original=cls.forward; src=textwrap.dedent(inspect.getsource(original)); anchor='attn = attn.softmax(dim=-1)'; assert src.count(anchor)==1
    lines=src.splitlines(); i=next(i for i,v in enumerate(lines) if v.strip()==anchor); indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]; lines.insert(i,indent+'self._sa_capture(attn)'); src='\n'.join(lines)+'\n'; env=dict(original.__globals__);exec(compile(src,'<sa_attention>','exec'),env);cls.forward=env['forward']
    names=[]
    for name,m in model.named_modules():
        if type(m) is cls:m._sa_capture=lambda z,name=name:rec.capture(name,z);names.append(name)
    assert len(names)==12
    return src,names

def make_space(model,keys):
    params=dict(model.named_parameters());base=[params[k].detach() for k in keys];sizes=[p.numel() for p in base]
    def call(delta,x):
        repl={k:p+v.reshape_as(p) for k,p,v in zip(keys,base,delta.split(sizes))}
        return torch.func.functional_call(model,repl,(x,),strict=False)
    return sum(sizes),call

def distance_bias(grid=16):
    c=torch.arange(grid,dtype=torch.float32); coords=torch.stack(torch.meshgrid(c,c,indexing='ij'),-1).reshape(-1,2);d=(coords[:,None]-coords[None,:]).abs();d=torch.minimum(d,grid-d);d=d.square().sum(-1).sqrt();d=-d/d.max();return torch.nn.functional.pad(d,(5,0,5,0))

def alibi_forward(self,x,attn_mask=None,**kwargs):
    B,N,C=x.shape; q,k,v=self.qkv(x).reshape(B,N,3,self.num_heads,self.head_dim).permute(2,0,3,1,4).unbind(0);q,k=self.q_norm(q),self.k_norm(k)
    z=(q*self.scale)@k.transpose(-2,-1)+self.sa_bias
    x=(self.attn_drop(z.softmax(-1))@v).transpose(1,2).reshape(B,N,C)
    return self.proj_drop(self.proj(x))

def build_dino(alibi):
    import types
    timm=check_timm(); p=locate(DINO[int(alibi)]); state,prefix=load(p); original_keys=list(state)
    if alibi:
        # Source registration: constant slopes, wrapped normalized Euclidean distance, no APE.
        model=timm.create_model('vit_small_patch14_reg4_dinov2',pretrained=False,img_size=224,num_classes=0)
        model.pos_embed=None
        assert 'pos_embed' not in state, 'ALiBi candidate unexpectedly contains APE; inspect source/checkpoint'
        assert not any(k.endswith('.m') for k in state), 'unexpected learned slopes'
        for block in model.blocks:
            a=block.attn; assert a.num_heads==6 and isinstance(a.q_norm,nn.Identity) and isinstance(a.k_norm,nn.Identity)
            a.register_buffer('sa_bias',distance_bias(),persistent=False);a.forward=types.MethodType(alibi_forward,a)
    else:
        from timm.models.vision_transformer import checkpoint_filter_fn
        # Keep the native 518-grid weights; timm performs interpolation on 224 images.
        model=timm.create_model('vit_small_patch14_reg4_dinov2',pretrained=False,img_size=518,dynamic_img_size=True,num_classes=0)
        assert 'mask_token' in state and 'register_tokens' in state and tuple(state['pos_embed'].shape)==(1,1370,384)
        state=checkpoint_filter_fn(state,model)
    model.load_state_dict(state,strict=True)
    assert model.num_prefix_tokens==5
    return model.eval().requires_grad_(False).cuda(),dict(**filemeta(p),prefix=prefix,original_keys=original_keys,timm=timm.__version__,source_sha256=filemeta(Path(inspect.getfile(type(model)))),construction='candidate timm reconstruction; original author wrapper replay not yet established' if alibi else 'timm DINOv2 conversion; dynamic interpolation at 224, not original torch hub replay')

def build_head(layers):
    p=locate(DINO[2 if layers==1 else 3]);state,prefix=load(p); h=nn.Linear((layers+1)*384,1000);h.load_state_dict(state,strict=True);return h.eval().requires_grad_(False).cuda(),dict(**filemeta(p),prefix=prefix,layers=layers)

def dino_features(m,x,layers):
    x=m.patch_embed(x)
    if m.pos_embed is None:
        x=torch.cat([m.cls_token.expand(x.shape[0],-1,-1),m.reg_token.expand(x.shape[0],-1,-1),x],dim=1)
        x=m.pos_drop(x)
    else:x=m._pos_embed(x)
    x=m.patch_drop(x);x=m.norm_pre(x);last=[]
    for i,b in enumerate(m.blocks):
        x=b(x)
        if i>=12-layers:last.append(m.norm(x))
    assert len(last)==layers and last[-1].shape[1]==261
    return torch.cat([*(v[:,0] for v in last),last[-1][:,5:].mean(1)],1)
