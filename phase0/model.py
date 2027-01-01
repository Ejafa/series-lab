import math
import torch
from torch import nn
import torch.nn.functional as F

D=192
def linear(a,b):
    return nn.Linear(a,b,bias=False)

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.RMSNorm(D,eps=1e-6)
        self.q,self.k,self.v,self.out=[linear(D,D) for _ in range(4)]

    def forward(self,x,causal=False):
        n,c,t,d=x.shape
        z=self.norm(x)
        q,k,v=[m(z).reshape(n*c,t,6,32).transpose(1,2) for m in (self.q,self.k,self.v)]
        a=F.scaled_dot_product_attention(q,k,v,is_causal=causal)
        return x+self.out(a.transpose(1,2).reshape_as(x))

class Block(nn.Module):
    def __init__(self,cross):
        super().__init__()
        self.time=Attention()
        self.cross=Attention() if cross else None
        self.norm=nn.RMSNorm(D,eps=1e-6)
        self.gate,self.value,self.down=linear(D,472),linear(D,472),linear(472,D)
    def forward(self,x,causal):
        x=self.time(x,causal)
        if self.cross is not None:
            x=self.cross(x.transpose(1,2)).transpose(1,2)
        z=self.norm(x)
        return x+self.down(F.silu(self.gate(z))*self.value(z))

class Model(nn.Module):
    def __init__(self,mask):
        super().__init__()
        assert mask in ('A','B')
        self.causal=mask=='B'
        self.patch=linear(16,D)
        self.query=nn.Parameter(torch.randn(D)*.02)
        self.pos=nn.Parameter(torch.randn(27,D)*.02)
        self.blocks=nn.ModuleList(Block(i%2==1) for i in range(4))
        self.norm=nn.RMSNorm(D,eps=1e-6)
        self.head=nn.Linear(D,144)
        for m in self.modules():
            if isinstance(m,nn.Linear): nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(self.head.bias)
        assert sum(p.numel() for p in self.parameters())==2010576

    def hidden(self,x):
        n,t,c=x.shape
        assert t==336
        z=self.patch(x.transpose(1,2).reshape(n,c,21,16))
        z=torch.cat((z,self.query.expand(n,c,6,-1)),2)+self.pos
        for block in self.blocks: z=block(z,self.causal)
        return self.norm(z)

    def forward(self,x):
        h=self.hidden(x)[:,:,-6:]
        raw=self.head(h).float().reshape(x.shape[0],x.shape[2],96,9).transpose(1,2)
        mid=raw[...,4:5]
        low=mid-F.softplus(raw[...,:4]).flip(-1).cumsum(-1).flip(-1)
        high=mid+F.softplus(raw[...,5:]).cumsum(-1)
        return torch.cat((low,mid,high),-1)

def optimizers(model):
    mats=[p for p in model.blocks.parameters() if p.ndim==2]
    ids=set(map(id,mats))
    other=[p for p in model.parameters() if id(p) not in ids]
    assert len(ids)==len(mats)==36 and len(other)+36==len(list(model.parameters()))
    return (torch.optim.Muon(mats,lr=.02,momentum=.95,nesterov=True,ns_steps=5,
                             weight_decay=.01,adjust_lr_fn=None),
            torch.optim.AdamW(other,lr=.0003,betas=(.9,.95),eps=1e-8,weight_decay=0.))

def rates(step,total=2000):
    f=step/100 if step<=100 else .1+.45*(1+math.cos(math.pi*(step-100)/(total-100)))
    return .02*f,.0003*f

def loss(pred,y):
    e=y.float().unsqueeze(-1)-pred.float()
    q=torch.arange(1,10,device=pred.device)/10
    return torch.maximum(q*e,(q-1)*e).mean()
