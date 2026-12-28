import torch

def valid_vector(z,mask=None,center=False):
    if mask is None:
        return (z-z.mean(-1,keepdim=True) if center else z).reshape(-1)
    nw,n,n2=mask.shape; b,h,q,k=z.shape
    assert n==n2==q==k and b%nw==0
    z=z.reshape(b//nw,nw,h,n,n)
    valid=(mask==0)[None,:,None,:,:].expand_as(z)
    if center:
        count=valid.sum(-1,keepdim=True); assert bool((count>0).all())
        z=z-torch.where(valid,z,0.).sum(-1,keepdim=True)/count
    return z[valid]

class Recorder:
    def __init__(self,center=False): self.center=center; self.active=False; self.values=[]; self.all_values=[]; self.names=[]; self.full=False
    def capture(self,name,z,mask=None):
        if not self.active:return
        self.names.append(name)
        if self.full:self.all_values.append(z.reshape(-1))
        self.values.append(valid_vector(z,mask,self.center))
    def run(self,fn,full=False):
        self.values=[]; self.all_values=[]; self.names=[]; self.active=True; self.full=full
        try:return fn(),tuple(self.values),tuple(self.all_values)
        finally:self.active=False
