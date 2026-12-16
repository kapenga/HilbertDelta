"""Optional static-shape fusion. The recurrent transition is unchanged."""
import torch
from torch.nn import functional as F


@torch.compile(fullgraph=True, dynamic=False)
def read_inputs(states, initial, fresh, resets, token, dtype):
    prev = torch.cat((initial[:,None,:],states[:,:-1,:]),dim=1)
    prev = torch.where(resets.unsqueeze(-1),fresh[:,None,:],prev)
    p = prev.to(dtype)
    return states.to(dtype),(states-prev).to(dtype),p,p*token.to(dtype)


@torch.compile(fullgraph=True, dynamic=False)
def swiglu(x):
    u,g = x.chunk(2,-1)
    return F.silu(u)*g


@torch.compile(fullgraph=True, dynamic=False)
def direction(pred, z, dz, token, read, wz, wd, wt, wr):
    dt = pred.dtype
    x = pred + wz.to(dt)*z + wd.to(dt)*dz + wt.to(dt)*token.to(dt) + wr.to(dt)*read
    return F.normalize(x.float(),dim=-1,eps=1e-6).to(dt)
