"""Matched fusion controls and literature-inspired local/global regression."""
import copy
import torch
from torch import nn
from .reference.models import VertebralSetRegressor
from .reference.controls import ControlsRegressor
from .reference.legacy import StackedResNet3D


class LocalGlobal(VertebralSetRegressor):
    def __init__(self, config, scalers):
        super().__init__(config,scalers,'transformer')
        # Copies do not advance RNG. Auxiliary dropout disabled to preserve the
        # main-model dropout random stream in a matched loss comparison.
        self.auxiliary=nn.ModuleList([copy.deepcopy(self.head) for _ in range(7)])
        for head in self.auxiliary:head[2].p=config['model']['auxiliary_dropout']

    def local_predictions(self, tokens):
        return torch.stack([head(tokens[:,i]).squeeze(-1) for i,head in enumerate(self.auxiliary)],dim=1)


class LegacyStatistics(nn.Module):
    """Old2.12 CNN trunk, all7 level slots, zero missing crops, common raw stats.

    This is a strong historical-architecture ADAPTATION, not an exact historical
    protocol reproduction. No old pretrained weights are loaded.
    """
    def __init__(self, config, scalers):
        super().__init__()
        c=config['model']
        self.encoder=StackedResNet3D(stem_stride=c['legacy_stem_stride'],stage_channels=c['legacy_stage_channels'],
                                    stage_blocks=c['legacy_stage_blocks'],stage_strides=c['legacy_stage_strides'],dropout=c['legacy_dropout'])
        self.encoder.fc=nn.Identity()
        self.head=nn.Sequential(nn.Linear(256+21,64),nn.ReLU(),nn.Dropout(c['legacy_dropout']),nn.Linear(64,1))
        self.register_buffer('statistics_mean',torch.tensor(scalers['raw_statistics_mean'],dtype=torch.float32))
        self.register_buffer('statistics_std',torch.tensor(scalers['raw_statistics_std'],dtype=torch.float32))

    def patient_input(self, batch, override=None):
        images=batch['images']
        b=len(batch['patient_id']); _,_,d,h,w=images.shape
        slots=images.new_zeros((b,7,d,h,w))
        stats=images.new_zeros((b,7,2),dtype=torch.float32)
        valid=torch.zeros(b,7,device=images.device,dtype=torch.bool)
        pi,li=batch['patient_indices'],batch['levels']-6
        keep=torch.ones(len(li),device=li.device,dtype=torch.bool) if override is None else override[pi,li]
        assert keep.any()
        slots[pi[keep],li[keep]]=images[keep,0]
        valid[pi[keep],li[keep]]=True
        stats[pi[keep],li[keep]]=(batch['statistics'][keep].float()-self.statistics_mean)/self.statistics_std
        assert valid.any(1).all()
        position=(torch.arange(1,8,device=images.device,dtype=images.dtype)*.1)[None,:,None,None,None].expand(b,7,d,h,w)
        volume=torch.stack([slots,position],dim=1).reshape(b,2,7*d,h,w)
        metadata=torch.cat([stats.flatten(1),valid.float()],dim=1)
        return volume,metadata

    def forward(self, batch, override=None):
        volume,metadata=self.patient_input(batch,override)
        features=self.encoder(volume)
        return self.head(torch.cat([features.float(),metadata],dim=1)).squeeze(-1)


def build_model(config, scalers, method):
    if method=='transformer_aux':return LocalGlobal(config,scalers)
    if method in ('gap_matched','gated_mil'):return ControlsRegressor(config,scalers,method)
    if method=='legacy_stats':return LegacyStatistics(config,scalers)
    return VertebralSetRegressor(config,scalers,method)


def matched_initialization(model, config, scalers, method, seed):
    if method=='legacy_stats':return {'scope':'different architecture; initialized from scratch','seed':seed}
    reference='transformer' if method in ('transformer','transformer_aux','gap_matched') else 'mean'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        other=VertebralSetRegressor(config,scalers,reference)
    own=model.state_dict()
    assert all(torch.equal(own[k].detach().cpu(),v) for k,v in other.state_dict().items())
    return {'reference':reference,'all_common_tensors_identical':True,'seed':seed}


def forward_batch(model,batch,method,warmup=False,override=None):
    if method=='legacy_stats':return model(batch,override),None,None
    tokens,valid=model.encode(batch['images'],batch['statistics'],batch['levels'],batch['patient_indices'],len(batch['patient_id']))
    used=valid if override is None else valid&override
    return model.fuse(tokens,used,warmup),tokens,used
