import torch,sys,types
from torch.func import functional_call
import inventory as I
PINS={'rope_axial_deit_small_patch16_LS':'baf490724098cbb1831cf9df7bb43dc0e49af03bd30226fb77a8b5e253987016','rope_mixed_deit_base_patch16_LS':'207849ddddb31b66ea0fd5d5b05a3b16ca1b4a470b7d97391a8a8eafdd824aee'}
def load_model(name):
 source=I.BASE/'ADSv3/vendor/rope-vit_step9/deit'
 for f,h in {'models_v2.py':'31847b6e7e38f412391dfb61ba99444cc676364a9a0efe9a10f14c93b7bac810','models_v2_rope.py':'b5549bd7ff61bf979f4ac0b1438e9835175a2fffe5a5cc7b21a5aea51e141cff'}.items():assert I.sha(source/f)==h
 sys.path.insert(0,str(source));import models_v2_rope as M
 cp=I.BASE/'ADSv3/checkpoints/public_naver_ropevit_imagenet1k/naver-ai'/name/'pytorch_model.bin';assert I.sha(cp)==PINS[name]
 m=getattr(M,name)(pretrained=False).eval().requires_grad_(False);st=torch.load(cp,map_location='cpu',weights_only=True);m.load_state_dict(st.get('model',st.get('state_dict',st)),strict=True);del st;m.cuda()
 class Op:
  kind='naver'
  def __init__(self):
   self.d=m.freqs.numel() if m.rope_mixed else 2;self.records={};self.capture=False
   if not m.rope_mixed:self.base=m.freqs_cis.detach().cuda().to(torch.complex128)
  def f(self,v,x,capture=False):
   self.records={};self.capture=capture
   try:
    if m.rope_mixed:return functional_call(m,{'freqs':m.freqs+v.reshape_as(m.freqs).to(m.freqs.dtype)},(x,),strict=False)
    base=self.base.to(torch.complex128 if x.dtype==torch.float64 else torch.complex64);angle=torch.angle(base);mid=angle.shape[-1]//2;v=v.to(angle.dtype);phase=torch.cat((v[0]*angle[:,:mid],v[1]*angle[:,mid:]),-1);old=m.freqs_cis;m.freqs_cis=base*torch.exp(torch.complex(torch.zeros_like(phase),phase))
    try:return m(x)
    finally:m.freqs_cis=old
   finally:self.capture=False
 op=Op()
 if not m.rope_mixed:m.freqs_cis=op.base.to(torch.complex64)
 def rotary(q,k,freqs_cis):
  def rot(x):
   z=torch.view_as_complex(x.reshape(*x.shape[:-1],-1,2));c=M.reshape_for_broadcast(freqs_cis,z).to(z.dtype);return torch.view_as_real(z*c).flatten(3)
  return rot(q),rot(k)
 M.apply_rotary_emb=rotary
 def safe(self,x,freqs_cis):
  B,n,C=x.shape;q,k,v=self.qkv(x).reshape(B,n,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4).unbind(0);qr,kr=rotary(q[:,:,1:],k[:,:,1:],freqs_cis);q=torch.cat((q[:,:,:1],qr),2);k=torch.cat((k[:,:,:1],kr),2);z=(q*self.scale)@k.transpose(-2,-1)
  if op.capture:op.records[self._probe_name]=z.detach()
  return self.proj_drop(self.proj((self.attn_drop(z.softmax(-1))@v).transpose(1,2).reshape(B,n,C)))
 for k,a in m.named_modules():
  if isinstance(a,M.RoPEAttention):a._probe_name=k;a.forward=types.MethodType(safe,a)
 return m,op,PINS[name]
