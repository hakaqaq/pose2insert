"""Shared temporal tactile encoder and two-pass TCP-frame residual pose decoder."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from isaaclab.utils.math import matrix_from_quat, quat_mul


@dataclass(frozen=True)
class Config:
    dim: int = 128
    heads: int = 4
    ffn: int = 256
    groups: int = 8
    history: int = 30
    tcp_scale_m: float = 0.1
    opening_scale_m: float = 0.01
    candidate_center_m: tuple = (0., 0., 0.05)
    candidate_scale_m: tuple = (0.006, 0.003, 0.01)
    s_p: float = 0.001
    s_R: float = math.radians(1)
    translation_weight: float = 1.
    rotation_weight: float = 2000.
    sdf_weight: float = 0.5
    seed: int = 71
    epochs: int = 16
    lr: float = 0.0002
    weight_decay: float = 0.001
    clip_grad: float = 1.0
    local_m: float = 0.0025
    local_deg: float = 3.
    coarse_per_frame: int = 2
    perturbed_per_frame: int = 2
    perturb_translation_m: tuple = (0.00075, 0.00008, 0.00075)
    perturb_rotation_deg: float = 0.8


def mlp(n, c):
    return nn.Sequential(nn.Linear(n,c.dim), nn.SiLU(), nn.Linear(c.dim,c.dim))


class ImageTokens(nn.Module):
    def __init__(self, c):
        super().__init__()
        layers = []
        for a,b in ((3,32),(32,64),(64,c.dim)):
            layers.extend([nn.Conv2d(a,b,3,2,1), nn.GroupNorm(c.groups,b), nn.SiLU()])
        self.cnn = nn.Sequential(*layers)
        self.side = nn.Parameter(torch.randn(2,c.dim)*0.02)

    def tokens(self, maps):
        # Each side has its own (row,column) origin on the complete sensor grid.
        n,s,d,h,w = maps.shape
        freq = 10000 ** (-torch.arange(d//4,device=maps.device)/(d//4))
        def positions(length):
            phase = torch.arange(length,device=maps.device)[:,None]*freq
            return torch.cat([phase.sin(), phase.cos()], dim=-1)
        pos = torch.cat([positions(h)[:,None,:].expand(-1,w,-1),
                         positions(w)[None,:,:].expand(h,-1,-1)], dim=-1)
        tokens = maps.permute(0,1,3,4,2) + pos + self.side[None,:,None,None,:]
        return tokens.reshape(n,s*h*w,d)


class ReadMemory(nn.Module):
    def __init__(self,c,*,self_attention):
        super().__init__()
        self.q_norm = nn.LayerNorm(c.dim)
        self.kv_norm = nn.LayerNorm(c.dim)
        self.cross = nn.MultiheadAttention(c.dim,c.heads,batch_first=True)
        self.self_attn = None
        if self_attention:
            self.self_norm = nn.LayerNorm(c.dim)
            self.self_attn = nn.MultiheadAttention(c.dim,c.heads,batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(c.dim),nn.Linear(c.dim,c.ffn),nn.SiLU(),nn.Linear(c.ffn,c.dim))

    def forward(self,x,memory,padding=None):
        kv = self.kv_norm(memory)
        x = x + self.cross(self.q_norm(x),kv,kv,key_padding_mask=padding,need_weights=False)[0]
        if self.self_attn is not None:
            u = self.self_norm(x)
            x = x + self.self_attn(u,u,u,need_weights=False)[0]
        return x + self.ff(x)


class Encoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.cfg = c
        self.image = ImageTokens(c)
        self.body = nn.Sequential(mlp(21,c), nn.LayerNorm(c.dim))
        self.modality = nn.Parameter(torch.randn(c.dim)*0.02)
        self.spatial = nn.TransformerEncoderLayer(c.dim,c.heads,c.ffn,dropout=0.,activation=F.silu,
                                                  batch_first=True,norm_first=True)
        self.lag = nn.Embedding(c.history,c.dim)
        nn.init.normal_(self.lag.weight,std=.02)
        self.temporal = nn.ModuleList(ReadMemory(c,self_attention=False) for _ in range(2))
        self.out = nn.LayerNorm(c.dim)

    def forward(self,rgb,low,valid,reset):
        """Oldest first. RGB [B,30,2,H,W,3] uint8, low [B,30,21] in physical units."""
        b,t = valid.shape
        if t != self.cfg.history or low.shape != (b,t,21) or rgb.shape[:3] != (b,t,2) or not valid[:,-1].all():
            raise ValueError('Expected 30 history slots with a valid current frame')
        clock = torch.arange(t,device=valid.device)
        last_reset = torch.where(reset & valid, clock, -1).amax(1,keepdim=True)
        valid = valid & (clock >= last_reset)
        # Drop globally empty slots; never feed padding RGB/low through the CNN or attention.
        used = valid.any(0)
        frames = self.frame_tokens(rgb[valid],low[valid])
        n,d = frames.shape[1:]
        slots = valid[:,used]
        grouped = frames.new_zeros((b,slots.shape[1],n,d))
        grouped[slots] = frames
        padding = (~slots)[:,:,None].expand(-1,-1,n).flatten(1,2)
        return self.history_memory(grouped,t-1-clock[used],padding)

    def frame_tokens(self,rgb,u):
        actual_rgb = rgb.permute(0,1,4,2,3).float()/255
        left,right = actual_rgb.unbind(1)
        maps = self.image.cnn(torch.cat((left,right),dim=-1))
        vision = self.image.tokens(torch.stack(maps.chunk(2,dim=-1),dim=1))
        normalized = torch.cat((u[:,:7]/math.pi, u[:,7:10]/self.cfg.tcp_scale_m, u[:,10:14],
                                u[:,14:15]/self.cfg.opening_scale_m, u[:,15:]),dim=-1)
        body = self.body(normalized) + self.modality
        return self.spatial(torch.cat([vision,body[:,None]],dim=1))

    def history_memory(self,grouped,lags,padding=None):
        x = grouped[:,-1]
        memory = (grouped+self.lag(lags)[None,:,None,:]).flatten(1,2)
        for layer in self.temporal:
            x = layer(x,memory,padding)
        memory_out = self.out(x)
        return memory_out, memory_out[:,-1]


def update_pose(pose, residual,c):
    theta = c.s_R*residual[:,3:]
    angle = theta.norm(dim=-1,keepdim=True)
    dq = torch.cat([(angle/2).cos(), .5*torch.sinc(angle/(2*math.pi))*theta],dim=-1)
    return torch.cat([pose[:,:3]+c.s_p*residual[:,:3], F.normalize(quat_mul(dq,pose[:,3:]),dim=-1)],dim=-1)


class PoseDecoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.cfg = c
        self.image = ImageTokens(c)
        self.condition = mlp(10,c)
        self.query = nn.Parameter(torch.randn(1,1,c.dim)*0.02)
        self.blocks = nn.ModuleList(ReadMemory(c,self_attention=True) for _ in range(2))
        self.head = nn.Sequential(nn.LayerNorm(c.dim),nn.Linear(c.dim,c.dim),nn.SiLU(),nn.Linear(c.dim,6))
        nn.init.normal_(self.head[-1].weight,std=.001)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,memory,comparison,pose,opening):
        k = pose.shape[0]
        maps = self.image.cnn(comparison.flatten(0,1)).unflatten(0,(k,2))
        comparisons = self.image.tokens(maps)
        rot6 = matrix_from_quat(pose[:,3:])[:,:,:2].transpose(1,2).reshape(k,6)
        center,scale = (pose.new_tensor(v) for v in (self.cfg.candidate_center_m,self.cfg.candidate_scale_m))
        cond = self.condition(torch.cat([(pose[:,:3]-center)/scale,rot6,opening.reshape(k,1)/self.cfg.opening_scale_m],-1))
        x = torch.cat((self.query.expand(k,-1,-1),comparisons),dim=1) + cond[:,None]
        for block in self.blocks:
            x = block(x,memory)
        return update_pose(pose,self.head(x[:,0]),self.cfg)
