import PoseCommon_pytorch
import torch.nn as nn
import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone, BackboneWithFPN
import logging
import numpy as np
import PoseTools
from torchvision.ops import misc as misc_nn_ops
import pickle
import os
import cv2
from torchvision import transforms
from torch.nn.parameter import Parameter
from scipy.optimize import linear_sum_assignment
from packaging import version
import mmpose


class pred_layers(nn.Module):

    def __init__(self, n_in, n_out,dropout=0.0):
        super(pred_layers,self).__init__()
        momentum=0.1
        self.conv1 = nn.Conv2d(n_in,n_in, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        torch.nn.init.xavier_normal_(self.conv1.weight)
        self.bn1  = nn.BatchNorm2d(n_in,momentum=momentum)
        # self.bn1  = my_bn(n_in,momentum=momentum)
        self.conv2 = nn.Conv2d(n_in,n_in, 3, padding=1)
        torch.nn.init.xavier_normal_(self.conv2.weight)
        self.bn2  = nn.BatchNorm2d(n_in,momentum=momentum)
        self.conv3 = nn.Conv2d(n_in,n_in, 3, padding=1)
        torch.nn.init.xavier_normal_(self.conv3.weight)
        self.bn3  = nn.BatchNorm2d(n_in,momentum=momentum)
        self.conv_out = nn.Conv2d(n_in,n_out, 1, padding=0)
        torch.nn.init.xavier_normal_(self.conv_out.weight)

    def forward(self, x):
        x1 = self.bn1(self.dropout(self.conv1(F.relu(x))))
        x = self.bn2(self.conv2(F.relu(x1)))
        x = self.bn3(self.conv3(F.relu(x)))
        x = F.relu(x + x1)
        x = self.conv_out(x)
        return x


class my_bn(nn.Module):
    def __init__(self,num_features,**kwargs):
        super(my_bn,self).__init__()
        self.bn = nn.BatchNorm2d(num_features,**kwargs)
        self.rmean = Parameter(torch.Tensor(1,num_features,1,1),requires_grad=False)
        self.rvar = Parameter(torch.Tensor(1,num_features,1,1),requires_grad=False)
        self.rmean.zero_()
        self.rvar.zero_()


    def forward(self,x):
        if self.bn.training:
            with torch.no_grad():
                xm = x.mean(dim=[0, 2, 3], keepdim=True)
                xsq = (x**2).mean(dim=[0,2,3],keepdim=True)
                nb = self.bn.num_batches_tracked
                new_rmean = xm/(nb+1) + self.rmean*nb/(nb+1)
                new_rvar = xsq/(nb+1) + self.rvar*nb/(nb+1)
                self.rmean.copy_(new_rmean)
                self.rvar.copy_(new_rvar)
        cur_var = self.rvar - self.rmean**2
        x = (x-self.rmean)/(torch.sqrt(cur_var)+self.bn.eps)
        with torch.no_grad():
            y = self.bn(x)
        return x



def freeze_bn(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        # m.track_running_stats = False
        m.eval()


def nanmean(v,*args,**kwargs):
    v = v.clone()
    is_nan = torch.isnan(v)
    v[is_nan] = 0.
    return v.sum(*args,**kwargs)/(~is_nan).float().sum(*args,**kwargs)

def nansum(v,*args,**kwargs):
    v = v.clone()
    is_nan = torch.isnan(v)
    v[is_nan] = 0.
    return v.sum(*args,**kwargs)

def nanmin(v):
    k = v[~torch.isnan(v)]
    if k.size()[0] == 0:
        return torch.ones(device=v.device)*np.nan
    else:
        return torch.min(k)


def my_vit_backbone(im_sz):
    from mmpretrain.models.backbones.vision_transformer import VisionTransformer
    backbone = VisionTransformer(arch='base',
        img_size=im_sz,
        patch_size=16,
        qkv_bias=True,
        drop_path_rate=0.3,
        with_cls_token=False,
        out_type='featmap',
        patch_cfg=dict(padding=2),
        init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmpose/'
            'v1/pretrained_models/mae_pretrain_vit_base_20230913.pth'))
    backbone.init_weights()
    return backbone

def my_vit_neck():
    from mmpose.models.necks.fmap_proc_neck import FeatureMapProcessor
    return FeatureMapProcessor(scale_factor=4.0, apply_relu=True)

class my_vit(nn.Module):
    def __init__(self,im_sz):
        super(my_vit,self).__init__()
        self.backbone = my_vit_backbone(im_sz)
        self.neck = my_vit_neck()

    def forward(self,x):
        x1 = self.backbone(x)
        x = self.neck(x1)
        return {'0':x[0],'1':x1[0],'2':x1[0],'3':x1[0]}

def my_convnext_backbone():
    from mmpretrain.models.backbones.convnext import ConvNeXt
    backbone = ConvNeXt(arch='base',
        frozen_stages=1,
        drop_path_rate=0.5,
        out_indices=(0, 1, 2, 3),
        gap_before_final_norm = False,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmclassification/v0/convnext/convnext-base_3rdparty_in21k_20220124-13b83eec.pth'))
    backbone.init_weights()
    return backbone

def my_convnext_neck():
    from mmpose.models.necks.fpn import FPN
    neck = FPN([128,256,512,1024], out_channels=1024,add_extra_convs=True,num_outs=4)
    neck.init_weights()
    return neck

class my_convnext(nn.Module):
    def __init__(self):
        super(my_convnext,self).__init__()
        self.backbone = my_convnext_backbone()
        self.neck = my_convnext_neck()

    def forward(self,x):
        x1 = self.backbone(x)
        x = self.neck(x1)
        return {'0':x[0],'1':x[1],'2':x[2],'3':x1[-1]}


def my_swin_backbone(im_sz):
    from mmpretrain.models.backbones.swin_transformer import SwinTransformer
    backbone = SwinTransformer(arch='base',
        img_size=im_sz,
        window_size=7,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        drop_path_rate=0.5,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmclassification/v0/swin-transformer/convert/swin_base_patch4_window7_224_22kto1k-f967f799.pth'))
    backbone.init_weights()
    return backbone

def my_swin_neck():
    from mmpose.models.necks.fpn import FPN
    neck = FPN([128, 256, 512, 1024], out_channels=1024, add_extra_convs=True, num_outs=4)
    neck.init_weights()
    return neck

class my_swin(nn.Module):
    def __init__(self, im_sz):
        super(my_swin, self).__init__()
        self.backbone = my_swin_backbone(im_sz)
        self.neck = my_swin_neck()

    def forward(self, x):
        x1 = self.backbone(x)
        x = self.neck(x1)
        return {'0': x[0], '1': x[1], '2': x[2], '3': x1[-1]}


def my_hrnet_fpn_backbone():
    from mmpose.models import HRNet
    extra = dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block='BOTTLENECK',
                num_blocks=(4, ),
                num_channels=(64, )),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block='BASIC',
                num_blocks=(4, 4),
                num_channels=(32, 64)),
            stage3=dict(
                num_modules=4,
                num_branches=3,
                block='BASIC',
                num_blocks=(4, 4, 4),
                num_channels=(32, 64, 128)),
            stage4=dict(
                num_modules=3,
                num_branches=4,
                block='BASIC',
                num_blocks=(4, 4, 4, 4),
                num_channels=(32, 64, 128, 256)))

    if version.parse(mmpose.__version__).major == 0:
        backbone = HRNet(extra,in_channels=3)
        backbone.init_weights(pretrained='https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w32-36af842e.pth')
    elif version.parse(mmpose.__version__).major == 1:
        backbone = HRNet(extra,in_channels=3,

            init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmpose/'
            'pretrain_models/hrnet_w32-36af842e.pth'))
        backbone.init_weights()  # mmpose 1.x applies init_cfg only here

    return hrnet_fpn(backbone)


class hrnet_fpn(nn.Module):
    def __init__(self,backbone):
        super(hrnet_fpn,self).__init__()
        self.backbone = backbone

    def forward(self,x):
        x = self.backbone(x)[0]
        return {'0':x,'1':x,'2':x,'3':x}


def my_hrformer_backbone(pretrained=True):
    # HRFormer-Base: same repeated multi-resolution fusion structure as HRNet
    # (my_hrnet_fpn_backbone above), but with local-window self-attention
    # blocks (HRFORMERBLOCK) in stages 2-4 instead of conv bottleneck blocks.
    # Config matches mmpose's bundled
    # configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrformer-base_8xb32-210e_coco-384x288.py
    # (base is the LARGER of the only two HRFormer sizes mmpose ships --
    # small is 32/64/128/256 channels, base is 78/156/312/624; there is no
    # large/huge variant, so this is the biggest HRFormer available).
    # Checkpoint is the actual end-to-end COCO-keypoint-trained model
    # (backbone+head; prefix='backbone.' pulls just the backbone weights,
    # dropping the COCO-specific 17-keypoint head, which wouldn't match
    # ChimpACT's schema anyway). Previously this loaded mmpose's
    # pretrain_models/hrformer_base-32815020_20220226.pth checkpoint instead
    # -- that one is only ImageNet-pretrained (it's the checkpoint mmpose's
    # own config uses to INIT the backbone before COCO training even starts,
    # not a finished task checkpoint), a strictly weaker starting point for
    # a pose task than the real COCO-trained backbone below.
    # Of the two input resolutions each size ships at, this uses the
    # 384x288 weights rather than 256x192: same architecture and param
    # count, but trained at higher resolution and scoring better on COCO
    # (AP 0.774 vs 0.754), and closer to ChimpACT's own 736x1280 frames --
    # which should matter most for the window-attention RPE tables, whose
    # learned spatial biases depend on how much real content a 7x7 window
    # covers.
    # pretrained=False skips the checkpoint (random init), for comparing
    # against backbones that have no pretrained weights available.
    from mmpose.models import HRFormer
    extra = dict(
        drop_path_rate=0.2,
        with_rpe=True,
        stage1=dict(
            num_modules=1,
            num_branches=1,
            block='BOTTLENECK',
            num_blocks=(2, ),
            num_channels=(64, ),
            num_heads=[2],
            mlp_ratios=[4]),
        stage2=dict(
            num_modules=1,
            num_branches=2,
            block='HRFORMERBLOCK',
            num_blocks=(2, 2),
            num_channels=(78, 156),
            num_heads=[2, 4],
            mlp_ratios=[4, 4],
            window_sizes=[7, 7]),
        stage3=dict(
            num_modules=4,
            num_branches=3,
            block='HRFORMERBLOCK',
            num_blocks=(2, 2, 2),
            num_channels=(78, 156, 312),
            num_heads=[2, 4, 8],
            mlp_ratios=[4, 4, 4],
            window_sizes=[7, 7, 7]),
        stage4=dict(
            num_modules=2,
            num_branches=4,
            block='HRFORMERBLOCK',
            num_blocks=(2, 2, 2, 2),
            num_channels=(78, 156, 312, 624),
            num_heads=[2, 4, 8, 16],
            mlp_ratios=[4, 4, 4, 4],
            window_sizes=[7, 7, 7, 7]))

    if pretrained:
        backbone = HRFormer(extra, in_channels=3,
            init_cfg=dict(
                type='Pretrained',
                checkpoint='https://download.openmmlab.com/mmpose/'
                'top_down/hrformer/hrformer_base_coco_384x288-ecf0758d_20220316.pth',
                prefix='backbone.'))
    else:
        backbone = HRFormer(extra, in_channels=3)
    backbone.init_weights()
    return hrnet_fpn(backbone)


# ----------------------------------------------------------------------------
# DaViT-style dual-attention block engineered into HRFormer's multi-resolution
# network structure. The block honors mmpose's HRFomerModule._make_one_branch
# constructor contract (in_features, out_features, num_heads=, window_size=,
# mlp_ratio=, drop_path=, norm_cfg=, transformer_norm_cfg=, init_cfg=,
# with_rpe=, with_pad_mask=) and maps (B,C,H,W) -> (B,C,H,W), so it drops into
# the same per-stage block slot as HRFORMERBLOCK; the branch/fusion topology is
# untouched. Attention internals follow the official DaViT (Ding et al. 2022):
# non-shifted window attention + transposed channel-group attention, with all
# position information from depthwise-conv position encodings (ConvPosEnc)
# instead of HRFormer's relative position embeddings.
# ----------------------------------------------------------------------------

class DaViTConvPosEnc(nn.Module):
    # Depthwise-conv positional encoding, applied to the live feature map each
    # forward pass, so it adapts to any H/W with no pos-embed interpolation.
    def __init__(self, dim, k=3):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, k, 1, k // 2, groups=dim)

    def forward(self, x, H, W):
        # x: (B, N, C)
        B, N, C = x.shape
        feat = x.transpose(1, 2).view(B, C, H, W)
        x = x + self.proj(feat).flatten(2).transpose(1, 2)
        return x


def _davit_build_relative_position_index(window_size):
    # Standard Swin/HRFormer-style relative position index: for every pair of
    # positions in a window_size x window_size window, encodes their (dy,dx)
    # offset as a single index into a (2*ws-1)*(2*ws-1) table. Self-consistent
    # (same offset -> same index) is all that's required here -- no pretrained
    # RPE table exists for this hybrid to load, so exact index-numbering
    # parity with mmpose's own (differently-derived) convention doesn't matter.
    ws = window_size
    coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing='ij'))  # 2,ws,ws
    coords_flat = torch.flatten(coords, 1)  # 2, ws*ws
    rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # 2, ws*ws, ws*ws
    rel = rel.permute(1, 2, 0).contiguous()  # ws*ws, ws*ws, 2
    rel[:, :, 0] += ws - 1
    rel[:, :, 1] += ws - 1
    rel[:, :, 0] *= 2 * ws - 1
    return rel.sum(-1)  # ws*ws, ws*ws


class DaViTWindowAttention(nn.Module):
    # Non-shifted local-window MSA. Optional relative position bias (RPE),
    # matching HRFormer's own WindowMSA: a learned, zero-initialized table
    # indexed by relative offset within the window, added to the attention
    # logits before softmax. RPE only requires a "relative offset between two
    # tokens" -- meaningful here (spatial window attention) but not for
    # DaViTChannelAttention (channel groups have no spatial relative offset),
    # which is why RPE lives only in this class and ConvPosEnc (resolution-
    # agnostic, works for either attention type) covers the channel half.
    def __init__(self, dim, num_heads, window_size, with_rpe=True):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

        self.with_rpe = with_rpe
        if with_rpe:
            ws = window_size
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * ws - 1) * (2 * ws - 1), num_heads))
            self.register_buffer('relative_position_index',
                                 _davit_build_relative_position_index(ws))

    def forward(self, x, H, W):
        # x: (B, N, C)
        B, N, C = x.shape
        ws = self.window_size
        x = x.view(B, H, W, C)
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        Hp, Wp = H + pad_h, W + pad_w
        x = x.view(B, Hp // ws, ws, Wp // ws, ws, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)

        qkv = self.qkv(windows).reshape(-1, ws * ws, 3, self.num_heads,
                                        self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if self.with_rpe:
            bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)].view(ws * ws, ws * ws, -1)
            bias = bias.permute(2, 0, 1).contiguous()  # heads, ws*ws, ws*ws
            attn = attn + bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, ws * ws, C)
        out = self.proj(out)

        out = out.view(B, Hp // ws, Wp // ws, ws, ws, C)
        out = out.permute(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, C)
        if pad_h or pad_w:
            out = out[:, :H, :W, :]
        return out.reshape(B, N, C)


class DaViTChannelAttention(nn.Module):
    # DaViT's transposed attention: the attention matrix is head_dim x
    # head_dim (over channel groups, built from Q and K, summed over the N
    # spatial positions), applied to V -- the standard cross-covariance
    # attention form (XCiT/Restormer-style). Cost is linear in N and the
    # receptive field is global at every resolution.
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, heads, N, head_dim)
        q = q.transpose(-2, -1)  # (B, heads, head_dim, N)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, head_dim, head_dim), from Q and K
        attn = attn.softmax(dim=-1)
        out = attn @ v                                  # applied to V: (B, heads, head_dim, N)

        out = out.transpose(-2, -1).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class DaViTDropPath(nn.Module):
    # Stochastic depth (per-sample residual drop), standard implementation.
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0], ) + (1, ) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * mask


class DaViTCrossFFN(nn.Module):
    # FFN with a depthwise 3x3 conv sandwiched between two 1x1 convs, matching
    # mmpose's HRFormer CrossFFN (BatchNorm2d here instead of CrossFFN's
    # SyncBN, since that needs a distributed process group). This is HRFormer's
    # mechanism for spatial mixing ACROSS window boundaries: its windowed
    # attention never shifts windows (no Swin-style shift), so this dw3x3 is
    # the only way information crosses a window edge between attention calls.
    # A plain token-wise MLP (Linear-GELU-Linear, no spatial mixing at all)
    # would leave DaViTBlock's windows unable to communicate except through
    # ConvPosEnc's own small 3x3 receptive field, so this replaces that plain
    # MLP in both the spatial-window and channel-group halves below.
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.norm1 = nn.BatchNorm2d(hidden)
        self.act1 = nn.GELU()
        self.dw3x3 = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1, groups=hidden)
        self.norm2 = nn.BatchNorm2d(hidden)
        self.act2 = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.norm3 = nn.BatchNorm2d(dim)
        self.act3 = nn.GELU()

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.act1(self.norm1(self.fc1(x)))
        x = self.act2(self.norm2(self.dw3x3(x)))
        x = self.act3(self.norm3(self.fc2(x)))
        return x.flatten(2).transpose(1, 2)


class DaViTBlock(nn.Module):
    # One DaViT "dual attention" unit: a spatial-window sub-block followed by
    # a channel-group sub-block, each with its own ConvPosEnc pair, prenorm
    # and CrossFFN, exactly mirroring how DaViT alternates the two attention
    # types (CrossFFN swapped in for DaViT's own plain MLP -- see
    # DaViTCrossFFN docstring above for why).
    expansion = 1

    def __init__(self, in_features, out_features, num_heads, window_size=7,
                 mlp_ratio=4.0, drop_path=0.0, norm_cfg=None,
                 transformer_norm_cfg=None, init_cfg=None, with_rpe=True,
                 with_pad_mask=False, **kwargs):
        super().__init__()
        assert in_features == out_features, 'DaViTBlock is channel-preserving'
        dim = in_features
        hidden = int(dim * mlp_ratio)

        # spatial-window half. with_rpe applies ONLY here -- RPE needs a
        # spatial relative-offset between tokens, which channel attention
        # (below) has no analog for, so it stays ConvPosEnc-only.
        self.cpe1a = DaViTConvPosEnc(dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.window_attn = DaViTWindowAttention(dim, num_heads, window_size, with_rpe=with_rpe)
        self.cpe1b = DaViTConvPosEnc(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp1 = DaViTCrossFFN(dim, hidden)

        # channel-group half
        self.cpe2a = DaViTConvPosEnc(dim)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6)
        self.channel_attn = DaViTChannelAttention(dim, num_heads)
        self.cpe2b = DaViTConvPosEnc(dim)
        self.norm4 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp2 = DaViTCrossFFN(dim, hidden)

        self.drop_path = DaViTDropPath(drop_path) if drop_path > 0. else nn.Identity()

    def _forward_impl(self, x):
        B, C, H, W = x.shape
        x = x.view(B, C, -1).permute(0, 2, 1)  # (B, N, C)

        x = self.cpe1a(x, H, W)
        x = x + self.drop_path(self.window_attn(self.norm1(x), H, W))
        x = self.cpe1b(x, H, W)
        x = x + self.drop_path(self.mlp1(self.norm2(x), H, W))

        x = self.cpe2a(x, H, W)
        x = x + self.drop_path(self.channel_attn(self.norm3(x), H, W))
        x = self.cpe2b(x, H, W)
        x = x + self.drop_path(self.mlp2(self.norm4(x), H, W))

        return x.permute(0, 2, 1).view(B, C, H, W)

    def forward(self, x):
        # The dual sub-block pair roughly doubles activation memory vs a
        # single-attention block, which OOMs an 80GB H100 at batch 4 /
        # 736x1280 (the stride-4 branch alone is ~59k tokens). Gradient
        # checkpointing recomputes this block's activations in backward,
        # trading ~30% speed for fitting the same batch size as the
        # hrformer baseline.
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class TwinsGSA(nn.Module):
    # Global Sub-Sampled Attention (Twins-SVT, Chu et al. 2021). Q stays at
    # full spatial resolution; K/V are computed from a spatially-REDUCED
    # (pooled) version of the same feature map. Critically, unlike channel
    # attention, the attention matrix here is (N x N_reduced) -- every one of
    # the N real query positions gets its OWN row of attention weights over
    # the reduced landmarks, so different spatial positions can genuinely
    # attend differently to what's elsewhere in the image (position-specific
    # relational information), not just a single global per-image reweighting.
    #
    # Reduction: real Twins uses a fixed-stride Conv2d(kernel=stride=sr_ratio),
    # which can produce a 0-sized output if sr_ratio exceeds H or W -- a real
    # risk at HRNet's smallest branches (we hit exactly this edge case testing
    # DaViTBlock earlier). Using F.adaptive_avg_pool2d to a size derived from
    # the ACTUAL H,W at each forward call instead guarantees a valid ndge>=1
    # output regardless of branch size, then a learned 1x1 conv (channel
    # mixing) + LayerNorm stands in for Twins' conv doing both in one op.
    def __init__(self, dim, num_heads, sr_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio
        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim)
        if sr_ratio > 1:
            self.sr_proj = nn.Conv2d(dim, dim, kernel_size=1)
            self.sr_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            feat = x.transpose(1, 2).reshape(B, C, H, W)
            th = max(1, H // self.sr_ratio)
            tw = max(1, W // self.sr_ratio)
            feat = torch.nn.functional.adaptive_avg_pool2d(feat, (th, tw))
            feat = self.sr_proj(feat).flatten(2).transpose(1, 2)  # (B, th*tw, C)
            kv_in = self.sr_norm(feat)
        else:
            kv_in = x

        Nk = kv_in.shape[1]
        kv = self.kv(kv_in).reshape(B, Nk, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q * self.scale) @ k.transpose(-2, -1)   # (B, heads, N, Nk) -- one row per real query position
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class TwinsLocalPyramid(nn.Module):
    # Multi-scale attention on pooled landmarks, fourth attempt -- three
    # prior versions each got one thing wrong. Attempt 1 (concatenated-
    # landmark GSA) paired every query against every landmark across ALL
    # scales in one shared attention op; including a too-fine ratio (sr=2)
    # blew Nk up to ~14.7k at HRNet's largest branch and OOM'd at the real
    # 736x1280 training resolution. Attempt 2 (windowed) fixed the OOM by
    # windowing instead of pooling globally, but ALSO pooled the QUERY (not
    # just K/V), so it broadcast one shared, duplicated output to every
    # full-res position in a pooled cell via nearest-neighbor upsampling --
    # no per-query specificity. Attempt 3 (TwinsGSAPyramid, two independent
    # TwinsGSA instances at coarse ratios) fixed both of those, but ended up
    # structurally identical to plain TwinsGSA repeated twice -- genuinely
    # GLOBAL reach (every query attends to ALL Nk landmarks) at two ratios,
    # not a real "pyramid" of BOUNDED scales. Genuinely global reach also
    # means Nk scales with H*W, so a model trained at one image size and run
    # at a much larger one at inference sees a landmark count and attention
    # distribution it never encountered in training.
    #
    # This version: Q stays at full resolution (never pooled, same fix as
    # attempt 3), but each query attends to only a SMALL, FIXED-SIZE
    # neighborhood of nearby pooled cells (neigh_size x neigh_size, default
    # 7x7 -- matching local_attn's own window_size=7) -- gathered via
    # unfold, not the whole pooled grid. pool_ratio and
    # neigh_size are both fixed numbers independent of H/W, so the amount of
    # real-world content a query's neighborhood covers stays constant
    # regardless of image size -- train small, infer large, and a query
    # still sees "about the same physical neighborhood," the same property
    # window_size=7 already gives local_attn, just at a coarser pooled
    # scale. Every resize operation here is EXACT integer arithmetic, not
    # interpolation: avg_pool2d (not adaptive_avg_pool2d, which does
    # irregular bin averaging when H isn't an exact multiple of pool_ratio)
    # on an explicitly-padded input, and repeat_interleave (not
    # F.interpolate) to broadcast each pooled cell's neighborhood back to
    # the r x r full-res positions that map to it -- pure discrete
    # duplication, no resampling math, so behavior is identical in kind at
    # any image size, not just similar.
    # A FIFTH version of this class's internals shipped only briefly (never
    # merged into a stable run): mathematically correct (same shapes, same
    # locality/size-generalization properties, verified) but ~11-16x slower
    # than twins_hrformer, traced via direct profiling to kv_fc (the K/V
    # Linear projection) running AFTER broadcasting to full resolution --
    # i.e. recomputing the IDENTICAL projection separately for every one of
    # the ratio^2 full-res positions sharing one pooled landmark, instead of
    # computing it once per landmark and sharing it (a ~440x redundancy at
    # the largest branch). The version below computes kv_fc ONCE per pooled
    # landmark (exactly matching TwinsGSA's own approach) and never
    # materializes a full-resolution (H, W, k^2, C) tensor at all: Q is
    # reshaped to align with the pooled grid (splitting each spatial axis
    # into pooled-cell-index x offset-within-cell) so ordinary matmul
    # broadcasting handles the "each pooled cell's ratio^2 queries share one
    # small K/V set" relationship, rather than explicitly duplicating K/V
    # out to every query via repeat_interleave. Verified numerically
    # IDENTICAL (max abs diff ~1e-7) against a deliberately naive,
    # unambiguous per-query reference implementation on an awkward
    # non-square, non-divisible test case before this was adopted.
    def __init__(self, dim, num_heads, pool_ratios=(3, 9), neigh_size=7):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pool_ratios = pool_ratios
        self.neigh_size = neigh_size
        self.q = nn.Linear(dim, dim, bias=True)
        self.kv_projs = nn.ModuleList([nn.Conv2d(dim, dim, kernel_size=1) for _ in pool_ratios])
        self.kv_norms = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in pool_ratios])
        self.kvs = nn.ModuleList([nn.Linear(dim, dim * 2, bias=True) for _ in pool_ratios])
        self.proj = nn.Linear(dim, dim)

    def _level_out(self, x, q_padded, H, W, Hp, Wp, ratio, kv_proj, kv_norm, kv_fc):
        B, N, C = x.shape
        th, tw = Hp // ratio, Wp // ratio
        k = self.neigh_size

        # Q: split each spatial axis into (pooled-cell-index, offset-within-
        # cell) -- a view (cheap) -- then ONE necessary copy at the
        # conv-layout -> token-layout boundary (same as everywhere else in
        # this file), landing on a (B, th*tw, heads, ratio^2, head_dim)
        # layout where th*tw joins B/heads as a batch dim for matmul.
        q_view = q_padded.view(B, self.num_heads, self.head_dim, th, ratio, tw, ratio)
        q_r = q_view.permute(0, 3, 5, 1, 4, 6, 2).contiguous().reshape(
            B, th * tw, self.num_heads, ratio * ratio, self.head_dim)

        # K/V: pool + project ONCE per landmark (cheap, th*tw scale --
        # exactly matching TwinsGSA), THEN gather neighborhoods. Never
        # broadcast to full resolution -- th*tw stays small throughout.
        feat = x.transpose(1, 2).reshape(B, C, H, W)
        feat_p = F.pad(feat, (0, Wp - W, 0, Hp - H), mode='replicate')
        pooled = F.avg_pool2d(feat_p, kernel_size=ratio, stride=ratio)   # (B, C, th, tw), EXACT
        pooled = kv_proj(pooled)

        pooled_tok = pooled.flatten(2).transpose(1, 2)   # (B, th*tw, C) -- cheap view
        pooled_tok = kv_norm(pooled_tok)
        kv_tok = kv_fc(pooled_tok)   # (B, th*tw, 2C) -- Linear ONCE per landmark, not per query
        kv_bchw = kv_tok.transpose(1, 2).reshape(B, 2 * C, th, tw)

        pad = k // 2
        kv_padded = F.pad(kv_bchw, (pad, pad, pad, pad), mode='replicate')
        unfolded = F.unfold(kv_padded, kernel_size=k)          # (B, 2C*k*k, th*tw), EXACT -- SMALL (th*tw)
        unfolded = unfolded.view(B, 2, self.num_heads, self.head_dim, k * k, th, tw)
        kv_r = unfolded.permute(0, 5, 6, 2, 1, 3, 4).contiguous().reshape(
            B, th * tw, self.num_heads, 2, self.head_dim, k * k)
        kk = kv_r[:, :, :, 0]                      # (B, th*tw, heads, head_dim, k*k)
        vv = kv_r[:, :, :, 1].transpose(-2, -1)     # (B, th*tw, heads, k*k, head_dim)

        attn = (q_r * self.scale) @ kk   # (B, th*tw, heads, ratio^2, k*k) -- ONE fused matmul, no broadcast copy
        attn = attn.softmax(dim=-1)
        out = attn @ vv   # (B, th*tw, heads, ratio^2, head_dim)

        out = out.reshape(B, th, tw, self.num_heads, ratio, ratio, self.head_dim)
        out = out.permute(0, 1, 4, 2, 5, 3, 6).contiguous().reshape(B, Hp, Wp, self.num_heads, self.head_dim)
        return out[:, :H, :W]   # (B, H, W, heads, head_dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q_tok = self.q(x)
        q_bchw = q_tok.transpose(1, 2).reshape(B, C, H, W)

        out = 0
        for ratio, kv_proj, kv_norm, kv_fc in zip(self.pool_ratios, self.kv_projs, self.kv_norms, self.kvs):
            Hp = -(-H // ratio) * ratio
            Wp = -(-W // ratio) * ratio
            q_padded = F.pad(q_bchw, (0, Wp - W, 0, Hp - H), mode='replicate')
            level_out = self._level_out(x, q_padded, H, W, Hp, Wp, ratio, kv_proj, kv_norm, kv_fc)
            out = out + level_out.reshape(B, N, C)

        return self.proj(out)


class TwinsPyramidBlock(nn.Module):
    # Same local+global two-sub-block unit as TwinsBlock, but the "global"
    # half is TwinsLocalPyramid -- attention over a SMALL, FIXED-SIZE
    # (7x7, matching local_attn's own window_size) neighborhood of pooled
    # landmarks at ratios (3, 9 by default), Q always at full resolution,
    # summed across scales -- in place of
    # TwinsGSA's single-scale, genuinely-global-reach pooled attention.
    # Bounded (not whole-image) reach at every scale means the amount of
    # real-world content a query sees doesn't depend on image size, unlike
    # plain GSA (see TwinsLocalPyramid's own docstring for the three earlier
    # attempts that got some part of this wrong). Tests whether that
    # size-independent multi-scale design helps beyond twins_hrformer's
    # already-strong single-scale GSA, with everything else held identical
    # to TwinsBlock.
    expansion = 1

    def __init__(self, in_features, out_features, num_heads, window_size=7,
                 mlp_ratio=4.0, drop_path=0.0, norm_cfg=None,
                 transformer_norm_cfg=None, init_cfg=None, with_rpe=True,
                 with_pad_mask=False, pool_ratios=(3, 9), **kwargs):
        super().__init__()
        assert in_features == out_features, 'TwinsPyramidBlock is channel-preserving'
        dim = in_features
        hidden = int(dim * mlp_ratio)

        # local (LSA) half
        self.cpe1a = DaViTConvPosEnc(dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.local_attn = DaViTWindowAttention(dim, num_heads, window_size, with_rpe=with_rpe)
        self.cpe1b = DaViTConvPosEnc(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp1 = DaViTCrossFFN(dim, hidden)

        # global (local pyramid) half
        self.cpe2a = DaViTConvPosEnc(dim)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6)
        self.global_attn = TwinsLocalPyramid(dim, num_heads, pool_ratios=pool_ratios)
        self.cpe2b = DaViTConvPosEnc(dim)
        self.norm4 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp2 = DaViTCrossFFN(dim, hidden)

        self.drop_path = DaViTDropPath(drop_path) if drop_path > 0. else nn.Identity()

    def _forward_impl(self, x):
        B, C, H, W = x.shape
        x = x.view(B, C, -1).permute(0, 2, 1)

        x = self.cpe1a(x, H, W)
        x = x + self.drop_path(self.local_attn(self.norm1(x), H, W))
        x = self.cpe1b(x, H, W)
        x = x + self.drop_path(self.mlp1(self.norm2(x), H, W))

        x = self.cpe2a(x, H, W)
        x = x + self.drop_path(self.global_attn(self.norm3(x), H, W))
        x = self.cpe2b(x, H, W)
        x = x + self.drop_path(self.mlp2(self.norm4(x), H, W))

        return x.permute(0, 2, 1).view(B, C, H, W)

    def forward(self, x):
        # same gradient-checkpointing rationale as TwinsBlock.forward.
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class TwinsBlock(nn.Module):
    # One Twins-SVT "local + global" unit: Locally-Grouped (window) attention
    # followed by Global Sub-Sampled Attention, matching how Twins alternates
    # the two -- structurally the same "two independently-residualed
    # sub-blocks per unit" shape as DaViTBlock, so it drops into HRFormer's
    # block slot the same way (see my_davit_hrformer_backbone's num_blocks
    # halving comment -- the same halving applies here and is done below).
    # Reuses DaViTWindowAttention (RPE-capable), DaViTConvPosEnc, and
    # DaViTCrossFFN as-is for the local half and the position/FFN machinery,
    # since those are unrelated to the DaViT-vs-Twins distinction (that
    # distinction is specifically local+CHANNEL vs local+SPATIALLY-POOLED
    # global attention).
    expansion = 1

    def __init__(self, in_features, out_features, num_heads, window_size=7,
                 mlp_ratio=4.0, drop_path=0.0, norm_cfg=None,
                 transformer_norm_cfg=None, init_cfg=None, with_rpe=True,
                 with_pad_mask=False, sr_ratio=4, **kwargs):
        super().__init__()
        assert in_features == out_features, 'TwinsBlock is channel-preserving'
        dim = in_features
        hidden = int(dim * mlp_ratio)

        # local (LSA) half
        self.cpe1a = DaViTConvPosEnc(dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.local_attn = DaViTWindowAttention(dim, num_heads, window_size, with_rpe=with_rpe)
        self.cpe1b = DaViTConvPosEnc(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp1 = DaViTCrossFFN(dim, hidden)

        # global (GSA) half
        self.cpe2a = DaViTConvPosEnc(dim)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6)
        self.global_attn = TwinsGSA(dim, num_heads, sr_ratio=sr_ratio)
        self.cpe2b = DaViTConvPosEnc(dim)
        self.norm4 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp2 = DaViTCrossFFN(dim, hidden)

        self.drop_path = DaViTDropPath(drop_path) if drop_path > 0. else nn.Identity()

    def _forward_impl(self, x):
        B, C, H, W = x.shape
        x = x.view(B, C, -1).permute(0, 2, 1)

        x = self.cpe1a(x, H, W)
        x = x + self.drop_path(self.local_attn(self.norm1(x), H, W))
        x = self.cpe1b(x, H, W)
        x = x + self.drop_path(self.mlp1(self.norm2(x), H, W))

        x = self.cpe2a(x, H, W)
        x = x + self.drop_path(self.global_attn(self.norm3(x), H, W))
        x = self.cpe2b(x, H, W)
        x = x + self.drop_path(self.mlp2(self.norm4(x), H, W))

        return x.permute(0, 2, 1).view(B, C, H, W)

    def forward(self, x):
        # same gradient-checkpointing rationale as DaViTBlock.forward: two
        # attention+FFN sub-blocks per unit roughly doubles activation memory.
        #
        # APT_DISABLE_GRAD_CHECKPOINT is an opt-in escape hatch for A/B
        # timing tests ONLY -- unset (the default) reproduces the exact
        # behavior every currently-running job was launched with, so this
        # doesn't change anything for jobs already training against this
        # file. Set to '1' to skip checkpointing and measure its real
        # wall-clock cost on GPU (CPU timing can't isolate this -- the whole
        # point of checkpointing is trading GPU memory for GPU compute).
        if os.environ.get('APT_DISABLE_GRAD_CHECKPOINT', '0') == '1':
            return self._forward_impl(x)
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class FocalNetLayerNorm2d(nn.Module):
    # Channels-first LayerNorm (normalizes over C while keeping (B,C,H,W)
    # layout), matching timm's LayerNorm2d convention. FocalNet operates
    # natively in image format throughout, unlike our token-format
    # DaViT/Twins blocks -- no (B,N,C) conversion needed anywhere here.
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[None, :, None, None] * x + self.bias[None, :, None, None]


class FocalModulationHRFormer(nn.Module):
    # Focal Modulation (Yang et al. 2022, "Focal Modulation Networks",
    # NeurIPS 2022), mechanically matching timm's FocalModulation. NO
    # attention/QKV at all -- a learned, PER-PIXEL gated sum over
    # `focal_level` local depthwise-conv context maps at GROWING kernel sizes
    # (applied sequentially, so each level's receptive field compounds on top
    # of the previous one), plus one final fully-global average-pooled level.
    # This is the "pyramid of scales, not just local-vs-global" mechanism:
    # focal_level+1 distinct context scales, each position independently
    # choosing (via its own learned gate) how much of each to draw from.
    # Position is never discarded (unlike channel attention) -- gates and
    # context maps are both computed per-pixel throughout.
    def __init__(self, dim, focal_window=3, focal_level=2, focal_factor=2):
        super().__init__()
        self.focal_level = focal_level
        self.input_split = [dim, dim, focal_level + 1]
        self.f = nn.Conv2d(dim, 2 * dim + (focal_level + 1), kernel_size=1)
        self.h = nn.Conv2d(dim, dim, kernel_size=1)
        self.act = nn.GELU()
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.focal_layers = nn.ModuleList()
        for k in range(focal_level):
            ks = focal_factor * k + focal_window   # always odd -> 'same' padding works at any H,W>=1,
            self.focal_layers.append(nn.Sequential(  # no small-branch edge case to guard (unlike windowing/pooling)
                nn.Conv2d(dim, dim, kernel_size=ks, groups=dim, padding=ks // 2, bias=False),
                nn.GELU()))

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.f(x)
        q, ctx, gates = torch.split(x, self.input_split, 1)
        ctx_all = 0
        for level, focal_layer in enumerate(self.focal_layers):
            ctx = focal_layer(ctx)
            ctx_all = ctx_all + ctx * gates[:, level:level + 1]
        ctx_global = self.act(ctx.mean((2, 3), keepdim=True))
        ctx_all = ctx_all + ctx_global * gates[:, self.focal_level:]
        x_out = q * self.h(ctx_all)
        return self.proj(x_out)


class FocalNetHRBlock(nn.Module):
    # One FocalNet unit: focal modulation + residual, then a conv-MLP +
    # residual -- structurally ONE HRFormerBlock-equivalent sub-block (unlike
    # DaViTBlock/TwinsBlock, which each pack TWO attention+FFN pairs into one
    # unit), since focal modulation already blends multiple scales
    # internally in a single operation. So num_blocks does NOT get halved for
    # this backbone -- see my_focalnet_hrformer_backbone below, which keeps
    # the same num_blocks as my_hrformer_backbone.
    #
    # window_size/with_rpe/with_pad_mask are accepted (HRFormer's scaffolding
    # always passes them to whatever block class is registered) but unused --
    # focal modulation has no window or attention/RPE concept.
    expansion = 1

    def __init__(self, in_features, out_features, num_heads, window_size=7,
                 mlp_ratio=4.0, drop_path=0.0, norm_cfg=None,
                 transformer_norm_cfg=None, init_cfg=None, with_rpe=True,
                 with_pad_mask=False, focal_level=2, focal_window=3, **kwargs):
        super().__init__()
        assert in_features == out_features, 'FocalNetHRBlock is channel-preserving'
        dim = in_features
        hidden = int(dim * mlp_ratio)

        self.norm1 = FocalNetLayerNorm2d(dim)
        self.modulation = FocalModulationHRFormer(dim, focal_window=focal_window, focal_level=focal_level)
        self.ls1 = nn.Parameter(1e-4 * torch.ones(dim))  # layerscale, matches FocalNet's own init

        self.norm2 = FocalNetLayerNorm2d(dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1), nn.GELU(),
            nn.Conv2d(hidden, dim, kernel_size=1))
        self.ls2 = nn.Parameter(1e-4 * torch.ones(dim))

        self.drop_path = DaViTDropPath(drop_path) if drop_path > 0. else nn.Identity()

    def _forward_impl(self, x):
        x = x + self.drop_path(self.ls1[None, :, None, None] * self.modulation(self.norm1(x)))
        x = x + self.drop_path(self.ls2[None, :, None, None] * self.mlp(self.norm2(x)))
        return x

    def forward(self, x):
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


def my_focalnet_hrformer_backbone():
    # HRFormer's multi-resolution parallel-branch topology with FocalNet
    # blocks in stages 2-4 instead of HRFORMERBLOCK. num_blocks is NOT
    # halved here (unlike DaViT/Twins) -- see FocalNetHRBlock's docstring.
    # No pretrained checkpoint exists for this hybrid -- compare against
    # hrformer_scratch and the davit/twins hybrids, all trained from scratch.
    from mmpose.models import HRFormer
    HRFormer.blocks_dict['FOCALBLOCK'] = FocalNetHRBlock
    extra = dict(
        drop_path_rate=0.2,
        with_rpe=True,
        stage1=dict(
            num_modules=1,
            num_branches=1,
            block='BOTTLENECK',
            num_blocks=(2, ),
            num_channels=(64, ),
            num_heads=[2],
            mlp_ratios=[4]),
        stage2=dict(
            num_modules=1,
            num_branches=2,
            block='FOCALBLOCK',
            num_blocks=(2, 2),
            num_channels=(78, 156),
            num_heads=[2, 4],
            mlp_ratios=[4, 4],
            window_sizes=[7, 7]),
        stage3=dict(
            num_modules=4,
            num_branches=3,
            block='FOCALBLOCK',
            num_blocks=(2, 2, 2),
            num_channels=(78, 156, 312),
            num_heads=[2, 4, 8],
            mlp_ratios=[4, 4, 4],
            window_sizes=[7, 7, 7]),
        stage4=dict(
            num_modules=2,
            num_branches=4,
            block='FOCALBLOCK',
            num_blocks=(2, 2, 2, 2),
            num_channels=(78, 156, 312, 624),
            num_heads=[2, 4, 8, 16],
            mlp_ratios=[4, 4, 4, 4],
            window_sizes=[7, 7, 7, 7]))

    backbone = HRFormer(extra, in_channels=3)
    backbone.init_weights()
    return hrnet_fpn(backbone)


def transfer_pretrained_hrformer_local_half(target_backbone):
    # Partial ImageNet+COCO transfer for TwinsBlock/TwinsPyramidBlock hybrids:
    # no one has ever pretrained these HRFormer-shaped hybrids (a full
    # ImageNet campaign -- hundreds of epochs over 1.28M images -- is
    # impractical here), but stage1/transitions/fuse_layers are
    # architecturally IDENTICAL to vanilla HRFormer, and each block's LOCAL
    # half (local_attn + mlp1 + norm1/norm2) mechanically matches
    # HRFormerBlock's own (attn + ffn + norm1/norm2) exactly -- same shapes,
    # same math, just different attribute names. So we copy every matching
    # tensor directly from the real COCO-keypoint-pretrained HRFormer
    # checkpoint (see my_hrformer_backbone(pretrained=True)) and leave
    # everything with no HRFormer counterpart (CPE convs, norm3/norm4, and
    # the whole "global" half -- GSA / window-pyramid / channel attention)
    # at its own random init. Verified (see conversation) this transfers
    # ~50-55% of params exactly, confirmed via key-by-key equality checks,
    # and leaves the rest untouched.
    #
    # Mutates target_backbone's own HRFormer submodule in place; returns the
    # list of parameter names left at random init, for logging.
    source = my_hrformer_backbone(pretrained=True)
    src_sd = source.backbone.state_dict()
    tgt_sd = target_backbone.backbone.state_dict()

    new_sd = {}
    n_transferred = numel_transferred = n_random = numel_random = 0
    missed = []
    for k, v in tgt_sd.items():
        src_k = None
        if k in src_sd:
            src_k = k   # exact-name match: stem, stage1, transitions, fuse_layers, norm1/norm2
        elif 'local_attn.' in k:
            cand = k.replace('local_attn.', 'attn.attn.')
            if cand in src_sd:
                src_k = cand
        elif 'mlp1.' in k:
            cand = k.replace('mlp1.', 'ffn.')
            if cand in src_sd:
                src_k = cand

        if src_k is not None and src_sd[src_k].shape == v.shape:
            new_sd[k] = src_sd[src_k].clone()
            n_transferred += 1
            numel_transferred += v.numel()
        else:
            new_sd[k] = v
            n_random += 1
            numel_random += v.numel()
            missed.append(k)

    target_backbone.backbone.load_state_dict(new_sd, strict=True)
    total, total_numel = n_transferred + n_random, numel_transferred + numel_random
    logging.info('transfer_pretrained_hrformer_local_half: transferred %d/%d tensors (%.1f%%), '
                  '%.1fM/%.1fM params (%.1f%%) from COCO-pretrained HRFormer',
                  n_transferred, total, 100 * n_transferred / total,
                  numel_transferred / 1e6, total_numel / 1e6, 100 * numel_transferred / total_numel)
    return missed


def my_twins_hrformer_backbone(pretrained=False):
    # HRFormer's multi-resolution parallel-branch topology with Twins-SVT
    # local+GSA blocks in stages 2-4 instead of HRFORMERBLOCK. Same
    # num_blocks-halving rationale as my_davit_hrformer_backbone (each
    # TwinsBlock is two independently-residualed sub-blocks). No pretrained
    # checkpoint exists for this hybrid as a whole; pretrained=True instead
    # does a partial transfer of the local half from the real COCO-pretrained
    # HRFormer checkpoint (see transfer_pretrained_hrformer_local_half) --
    # the global (GSA) half has no HRFormer counterpart and stays randomly
    # initialized either way.
    from mmpose.models import HRFormer
    HRFormer.blocks_dict['TWINSBLOCK'] = TwinsBlock
    extra = dict(
        drop_path_rate=0.2,
        with_rpe=True,
        stage1=dict(
            num_modules=1,
            num_branches=1,
            block='BOTTLENECK',
            num_blocks=(2, ),
            num_channels=(64, ),
            num_heads=[2],
            mlp_ratios=[4]),
        stage2=dict(
            num_modules=1,
            num_branches=2,
            block='TWINSBLOCK',
            num_blocks=(1, 1),
            num_channels=(78, 156),
            num_heads=[2, 4],
            mlp_ratios=[4, 4],
            window_sizes=[7, 7]),
        stage3=dict(
            num_modules=4,
            num_branches=3,
            block='TWINSBLOCK',
            num_blocks=(1, 1, 1),
            num_channels=(78, 156, 312),
            num_heads=[2, 4, 8],
            mlp_ratios=[4, 4, 4],
            window_sizes=[7, 7, 7]),
        stage4=dict(
            num_modules=2,
            num_branches=4,
            block='TWINSBLOCK',
            num_blocks=(1, 1, 1, 1),
            num_channels=(78, 156, 312, 624),
            num_heads=[2, 4, 8, 16],
            mlp_ratios=[4, 4, 4, 4],
            window_sizes=[7, 7, 7, 7]))

    backbone = HRFormer(extra, in_channels=3)
    backbone.init_weights()
    backbone = hrnet_fpn(backbone)
    if pretrained:
        transfer_pretrained_hrformer_local_half(backbone)
    return backbone


def my_twins_pyramid_hrformer_backbone(pretrained=False):
    # Same as my_twins_hrformer_backbone, except the global half of each
    # block is TwinsLocalPyramid -- attention over a small, fixed-size (7x7)
    # neighborhood of pooled landmarks at ratios (3,9), Q always at
    # full resolution, summed -- instead of TwinsGSA's single-scale,
    # whole-image-reach pooled attention. Same num_blocks halving
    # (TwinsPyramidBlock is still two independently-residualed sub-blocks
    # per unit) and same channel/head schedule as my_twins_hrformer_backbone,
    # so params/depth are directly comparable -- only the global-attention
    # mechanism itself differs.
    from mmpose.models import HRFormer
    HRFormer.blocks_dict['TWINSPYRAMIDBLOCK'] = TwinsPyramidBlock
    extra = dict(
        drop_path_rate=0.2,
        with_rpe=True,
        stage1=dict(
            num_modules=1,
            num_branches=1,
            block='BOTTLENECK',
            num_blocks=(2, ),
            num_channels=(64, ),
            num_heads=[2],
            mlp_ratios=[4]),
        stage2=dict(
            num_modules=1,
            num_branches=2,
            block='TWINSPYRAMIDBLOCK',
            num_blocks=(1, 1),
            num_channels=(78, 156),
            num_heads=[2, 4],
            mlp_ratios=[4, 4],
            window_sizes=[7, 7]),
        stage3=dict(
            num_modules=4,
            num_branches=3,
            block='TWINSPYRAMIDBLOCK',
            num_blocks=(1, 1, 1),
            num_channels=(78, 156, 312),
            num_heads=[2, 4, 8],
            mlp_ratios=[4, 4, 4],
            window_sizes=[7, 7, 7]),
        stage4=dict(
            num_modules=2,
            num_branches=4,
            block='TWINSPYRAMIDBLOCK',
            num_blocks=(1, 1, 1, 1),
            num_channels=(78, 156, 312, 624),
            num_heads=[2, 4, 8, 16],
            mlp_ratios=[4, 4, 4, 4],
            window_sizes=[7, 7, 7, 7]))

    backbone = HRFormer(extra, in_channels=3)
    backbone.init_weights()
    backbone = hrnet_fpn(backbone)
    if pretrained:
        transfer_pretrained_hrformer_local_half(backbone)
    return backbone


def my_davit_hrformer_backbone():
    # HRFormer's multi-resolution parallel-branch topology (identical stage
    # config to my_hrformer_backbone, EXCEPT num_blocks is halved -- see
    # below) with DaViT dual-attention blocks in stages 2-4 instead of
    # HRFORMERBLOCK. No pretrained checkpoint exists for this hybrid, so it
    # trains from random init (compare against backbone_type 'hrformer_scratch'
    # for a like-for-like baseline).
    #
    # num_blocks halved vs my_hrformer_backbone: each DaViTBlock already
    # contains its own two independently-residualed sub-blocks (spatial-window
    # attn+residual+MLP+residual, then channel-group attn+residual+MLP+
    # residual) -- computationally identical to two separate alternating
    # single-attention blocks stacked back-to-back, exactly how the original
    # DaViT paper interleaves the two attention types. So num_blocks=(2,2) here
    # would build 4 single-attention-equivalent sub-blocks per branch, twice
    # the depth HRFormer's own (2,2) gives with single-attention
    # HRFORMERBLOCKs. Halving it to (1,1) makes total depth match.
    from mmpose.models import HRFormer
    HRFormer.blocks_dict['DAVITBLOCK'] = DaViTBlock
    extra = dict(
        drop_path_rate=0.2,
        with_rpe=True,  # matches HRFormer's own window-attn RPE (DaViTBlock
                        # applies it only to the window-attn half; the
                        # channel-attn half has no relative-offset concept to
                        # bias, so it stays ConvPosEnc-only regardless).
        stage1=dict(
            num_modules=1,
            num_branches=1,
            block='BOTTLENECK',
            num_blocks=(2, ),
            num_channels=(64, ),
            num_heads=[2],
            mlp_ratios=[4]),
        stage2=dict(
            num_modules=1,
            num_branches=2,
            block='DAVITBLOCK',
            num_blocks=(1, 1),
            num_channels=(78, 156),
            num_heads=[2, 4],
            mlp_ratios=[4, 4],
            window_sizes=[7, 7]),
        stage3=dict(
            num_modules=4,
            num_branches=3,
            block='DAVITBLOCK',
            num_blocks=(1, 1, 1),
            num_channels=(78, 156, 312),
            num_heads=[2, 4, 8],
            mlp_ratios=[4, 4, 4],
            window_sizes=[7, 7, 7]),
        stage4=dict(
            num_modules=2,
            num_branches=4,
            block='DAVITBLOCK',
            num_blocks=(1, 1, 1, 1),
            num_channels=(78, 156, 312, 624),
            num_heads=[2, 4, 8, 16],
            mlp_ratios=[4, 4, 4, 4],
            window_sizes=[7, 7, 7, 7]))

    backbone = HRFormer(extra, in_channels=3)
    backbone.init_weights()
    return hrnet_fpn(backbone)

def my_davit_backbone():
    # DaViT-Base: every block runs local spatial-window attention and cheap
    # global channel-group attention in parallel, and position information
    # comes entirely from a depthwise-conv position encoding (ConvPosEnc,
    # applied fresh to the actual feature map each forward pass) rather than
    # an absolute learned position embedding tied to a training-time grid --
    # so unlike vit/swin it needs no pos-embed interpolation at all, and
    # handles a different train/inference field-of-view natively.
    import timm
    backbone = timm.create_model('davit_base', pretrained=True, features_only=True)
    return backbone

def my_davit_neck():
    # from mmpose.models.necks.fpn import FPN
    # neck = FPN([128, 256, 512, 1024], out_channels=1024, add_extra_convs=True, num_outs=4)
    from mmpose.models.necks.yolox_pafpn import YOLOXPAFPN
    neck = YOLOXPAFPN([128, 256, 512, 1024], out_channels=1024, num_csp_blocks=3)
    neck.init_weights()
    return neck

class my_davit(nn.Module):
    def __init__(self):
        super(my_davit, self).__init__()
        self.backbone = my_davit_backbone()
        self.neck = my_davit_neck()

    def forward(self, x):
        x1 = self.backbone(x)
        x = self.neck(x1)
        # Unlike the plain FPN used for swin/convnext, YOLOXPAFPN's bottom-up
        # pass deliberately re-injects fine-detail information into the
        # deepest level, so level 3 uses the neck's own output here rather
        # than bypassing it with the raw backbone feature (x1[-1]).
        return {'0': x[0], '1': x[1], '2': x[2], '3': x[3]}

def my_resnet_fpn_backbone(backbone_name, pretrained, norm_layer=misc_nn_ops.FrozenBatchNorm2d, trainable_layers=3):
    """
    From torchvision backbone utils.
    Modified to support more channels
    
    Constructs a specified ResNet backbone with FPN on top. Freezes the specified number of layers in the backbone.

    Examples::

        >>> from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        >>> backbone = resnet_fpn_backbone('resnet50', pretrained=True, trainable_layers=3)
        >>> # get some dummy image
        >>> x = torch.rand(1,3,64,64)
        >>> # compute the output
        >>> output = backbone(x)
        >>> print([(k, v.shape) for k, v in output.items()])
        >>> # returns
        >>>   [('0', torch.Size([1, 256, 16, 16])),
        >>>    ('1', torch.Size([1, 256, 8, 8])),
        >>>    ('2', torch.Size([1, 256, 4, 4])),
        >>>    ('3', torch.Size([1, 256, 2, 2])),
        >>>    ('pool', torch.Size([1, 256, 1, 1]))]

    Arguments:
        backbone_name (string): resnet architecture. Possible values are 'ResNet', 'resnet18', 'resnet34', 'resnet50',
             'resnet101', 'resnet152', 'resnext50_32x4d', 'resnext101_32x8d', 'wide_resnet50_2', 'wide_resnet101_2'
        norm_layer (torchvision.ops): it is recommended to use the default value. For details visit:
            (https://github.com/facebookresearch/maskrcnn-benchmark/issues/267)
        pretrained (bool): If True, returns a model with backbone pre-trained on Imagenet
        trainable_layers (int): number of trainable (not frozen) resnet layers starting from final block.
            Valid values are between 0 and 5, with 5 meaning all backbone layers are trainable.
    """
    # select layers that wont be frozen

    backbone = models.resnet.__dict__[backbone_name](
        pretrained=pretrained,
        norm_layer=norm_layer)
    assert trainable_layers <= 5 and trainable_layers >= 0
    layers_to_train = ['layer4', 'layer3', 'layer2', 'layer1', 'conv1'][:trainable_layers]
    # freeze layers only if pretrained backbone is used
    for name, parameter in backbone.named_parameters():
        if all([not name.startswith(layer) for layer in layers_to_train]):
            parameter.requires_grad_(False)

    return_layers = {'layer1': '0', 'layer2': '1', 'layer3': '2', 'layer4': '3'}

    in_channels_stage2 = backbone.inplanes // 8
    in_channels_list = [
        in_channels_stage2,
        in_channels_stage2 * 2,
        in_channels_stage2 * 4,
        in_channels_stage2 * 8,
    ]
    out_channels = backbone.inplanes//4
    return BackboneWithFPN(backbone, return_layers, in_channels_list, out_channels)


class mdn_joint(nn.Module):

    def __init__(self, npts, device, pretrain_freeze_bnorm=True, k_j=4, k_r=3, wt_offset=-5,fpn_joint_layer=3,fpn_ref_layer=0,pred_occluded=False,backbone_type='resnet50',use_hrnet=False,dropout=0.0,do_dist_pred=True,hmap_loss=False,im_sz=None):
        super(mdn_joint,self).__init__()

        bn_layer = misc_nn_ops.FrozenBatchNorm2d if pretrain_freeze_bnorm else None
        # Use already available fpn. woohoo.
        if use_hrnet:
            if backbone_type == 'vit':
                backbone = my_vit(im_sz)
                n_ftrs = 768
            elif backbone_type == 'convnext':
                backbone = my_convnext()
                n_ftrs = 1024
            elif backbone_type == 'swin':
                backbone = my_swin(im_sz)
                n_ftrs = 1024
            elif backbone_type == 'hrformer':
                backbone = my_hrformer_backbone()
                n_ftrs = 78
            elif backbone_type == 'hrformer_scratch':
                backbone = my_hrformer_backbone(pretrained=False)
                n_ftrs = 78
            elif backbone_type == 'davit_hrformer':
                backbone = my_davit_hrformer_backbone()
                n_ftrs = 78
            elif backbone_type == 'twins_hrformer':
                backbone = my_twins_hrformer_backbone()
                n_ftrs = 78
            elif backbone_type == 'twins_hrformer_pretrained':
                backbone = my_twins_hrformer_backbone(pretrained=True)
                n_ftrs = 78
            elif backbone_type == 'twins_pyramid_hrformer':
                backbone = my_twins_pyramid_hrformer_backbone()
                n_ftrs = 78
            elif backbone_type == 'twins_pyramid_hrformer_pretrained':
                backbone = my_twins_pyramid_hrformer_backbone(pretrained=True)
                n_ftrs = 78
            elif backbone_type == 'focalnet_hrformer':
                backbone = my_focalnet_hrformer_backbone()
                n_ftrs = 78
            elif backbone_type == 'davit':
                backbone = my_davit()
                n_ftrs = 1024
            else:
                backbone = my_hrnet_fpn_backbone()
                n_ftrs = 32
        else:
            backbone = my_resnet_fpn_backbone(backbone_type,pretrained=True,trainable_layers=5,norm_layer=bn_layer)

            n_ftrs = backbone.fpn.layer_blocks[0].out_channels

        # else:
        #     backbone = models.resnet50(pretrained=True)
        #     n_ftrs = backbone.layer4[2].conv3.weight.shape[0]
        #
        #     backbone = nn.Sequential(*list(backbone.children())[:-2])
        #     if pretrain_freeze_bnorm:
        #         backbone.apply(freeze_bn)
        #     # self.bn_backone = nn.BatchNorm2d(n_ftrs)
        #     # self.bn_backone_fpn = None

        self.backbone = backbone

        self.locs_joint = pred_layers(n_ftrs, 2*npts*k_j,dropout)
        self.wts_joint = pred_layers(n_ftrs, k_j)
        if hmap_loss:
            self.locs_ref = pred_layers(n_ftrs,npts,dropout)
        else:
            self.locs_ref = pred_layers(n_ftrs,npts*2*k_r,dropout)
        self.wts_ref = pred_layers(n_ftrs,npts*k_r)
        if do_dist_pred:
            self.dist_pred = pred_layers(n_ftrs,npts*k_j)
        else:
            self.dist_pred = None
        self.pred_occluded = pred_occluded
        if pred_occluded:
            self.p_occ = pred_layers(n_ftrs,npts*k_j)
        self.npts= npts
        self.device = device
        self.k_r = k_r
        self.k_j = k_j
        self.im_mean = torch.tensor([[[0.485]], [[0.456]], [[0.406]]]).to(self.device)
        self.im_std = torch.tensor([[[0.229]], [[0.224]], [[0.225]]]).to(self.device)
        self.wt_offset = wt_offset
        self.fpn_joint_layer = fpn_joint_layer
        self.fpn_ref_layer = fpn_ref_layer
        self.hmap_loss = hmap_loss

    def forward(self, input):
        x = input['images']
        x = x.float()
        if not (x.device.type == 'cuda'):
            x = x.to(self.device)
        # Normalize according torchvision models
        im_mean = self.im_mean.to(x.device)
        im_std = self.im_std.to(x.device)
        x = x - im_mean
        x = x / im_std

        x = self.backbone(x)
        x_j = x[f'{self.fpn_joint_layer}']
        x_r = x[f'{self.fpn_ref_layer}']


        locs_j = self.locs_joint(x_j)
        wts_j = self.wts_joint(x_j) + self.wt_offset
        locs_r = self.locs_ref(x_r)
        wts_r = self.wts_ref(x_r)

        js = locs_j.shape

        if self.dist_pred is None:
            dist_pred = None
        else:
            dist_pred = self.dist_pred(x_j)
            dist_pred = dist_pred.reshape(js[0:1]+(self.npts,self.k_j)+js[2:])

        locs_j = locs_j.reshape(js[0:1] + (self.npts,2,self.k_j) + js[2:])
        y_off_j, x_off_j = torch.meshgrid([torch.arange(js[-2],device=self.device),torch.arange(js[-1],device=self.device)])
        # Add the offsets. NOTE: Torch meshgrid behaves differently than numpy meshgrid!!
        locs_j_x = locs_j[...,0,:,:,:] + x_off_j
        locs_j_y = locs_j[...,1,:,:,:] + y_off_j
        locs_j_off = torch.stack([locs_j_x,locs_j_y],2)


        if self.hmap_loss:
            locs_r_off = locs_r
        else:
            rs = locs_r.shape
            locs_r = locs_r.reshape(rs[0:1] + (self.npts,2,self.k_r) + rs[2:])
            y_off_r, x_off_r = torch.meshgrid([torch.arange(rs[-2],device=self.device),torch.arange(rs[-1],device=self.device)])
            locs_r_x = locs_r[...,0,:,:,:] + x_off_r
            locs_r_y = locs_r[...,1,:,:,:] + y_off_r
            locs_r_off = torch.stack([locs_r_x,locs_r_y],2)

            wr = wts_r.shape
            wts_r = torch.reshape(wts_r,wr[0:1] + (self.npts,self.k_r) + wr[2:])

        if self.pred_occluded:
            pred_occ = self.p_occ(x_j)
            pred_occ = pred_occ.reshape(js[0:1]+(self.npts,self.k_j)+js[2:])
        else:
            pred_occ = None

        return locs_j_off, wts_j, locs_r_off, wts_r, pred_occ, dist_pred


def unravel_index(index, shape):
    out = []
    for dim in reversed(shape):
        out.append(index % dim)
        index = index // dim
    return tuple(reversed(out))

class Pose_multi_mdn_joint_torch(PoseCommon_pytorch.PoseCommon_pytorch):
    can_split_preproc = True

    def __init__(self,conf,**kwargs):
        super(Pose_multi_mdn_joint_torch, self).__init__(conf, **kwargs)
        if conf.get('mdn_use_hrnet', False) and conf.get('mdn_backbone', 'resnet50').startswith('resnet'):
            # models trained before mdn_backbone existed selected hrnet with mdn_use_hrnet alone
            conf.mdn_backbone = 'hrnet'
        if conf.get('mdn_backbone','resnet50').startswith('resnet'): #not conf.get('mdn_use_hrnet',False): # resnet50
            self.fpn_joint_layer = self.conf.get('mdn_joint_layer_num',3)
            self.fpn_ref_layer  = self.conf.get('mdn_joint_ref_layer_num',0)
            conf.mdn_use_hrnet = False
        else: #mmpose networks
            if conf.get('mdn_backbone', 'resnet50') == 'vit':
                self.fpn_joint_layer = self.conf.get('mdn_joint_layer_num', 2)
                self.fpn_ref_layer = self.conf.get('mdn_joint_ref_layer_num', 0)
            elif conf.get('mdn_backbone', 'resnet50') == 'convnext':
                self.fpn_joint_layer = self.conf.get('mdn_joint_layer_num', 3)
                self.fpn_ref_layer = self.conf.get('mdn_joint_ref_layer_num', 0)
            elif conf.get('mdn_backbone', 'resnet50') == 'swin':
                self.fpn_joint_layer = self.conf.get('mdn_joint_layer_num', 3)
                self.fpn_ref_layer = self.conf.get('mdn_joint_ref_layer_num', 0)
            elif conf.get('mdn_backbone', 'resnet50') == 'davit':
                self.fpn_joint_layer = self.conf.get('mdn_joint_layer_num', 3)
                self.fpn_ref_layer = self.conf.get('mdn_joint_ref_layer_num', 0)
            else: #hrnet
                self.fpn_joint_layer = 0
                self.fpn_ref_layer = 0
            conf.mdn_use_hrnet = True

        self.offset = 4*(2**self.fpn_joint_layer)
        self.ref_scale = 4*(2**self.fpn_ref_layer)
        self.scaled_noise = self.conf.get('mdn_ref_scaled_noise',True)
        if self.scaled_noise:
            if not self.conf.is_multi:
                self.locs_noise = 0.05
            else:
                self.locs_noise = self.get_ref_noise_multi()

        else:
            self.locs_noise = self.conf.get('mdn_joint_ref_noise', 0.1)

        self.locs_noise_type = self.conf.get('mdn_joint_ref_noise_type', 'gaussian')

        # self.k_j = 4 if self.fpn_joint_layer ==3 else 1
        self.k_j = self.conf.get('mdn_joint_k_j',1)
        self.k_r = 1
        self.wt_offset = self.conf.get('mdn_joint_wt_offset',-5)
        self.mdn_joint_max_assign = conf.get('mdn_joint_max_assign',100)
        self.top_k_factor = self.conf.get('mdn_joint_top_k',5)
        self.use_base_loss = self.conf.get('mdn_use_base_loss',False)
        self.hmap_loss = self.conf.get('mdn_hmap_loss',False)
        if self.hmap_loss:
            from mmpose.datasets.pipelines.bottom_up_transform import HeatmapGenerator
            in_sz = [self.conf.imsz[0]/self.conf.resize,self.conf.imsz[1]/self.conf.resize]
            in_sz = [int(np.ceil(in_sz[0]/32)*32), int(np.ceil(in_sz[1]/32)*32)]
            hmap_sz = [int(in_sz[1]//4),int(in_sz[0]//4)]
            self.heatmap_gen = HeatmapGenerator(hmap_sz,self.conf.n_classes,2)
            # self.heatmap_gen = HeatmapGenerator([int(self.conf.imsz[1]//4),int(self.conf.imsz[0]//4)],self.conf.n_classes,2)
        self.min_hmap_sz = self.conf.get('mdn_min_hmap_sz',10)
        self.version = 3
        self.do_dist_pred = True
        self.mdn_assign_weigh_dist = self.conf.get('mdn_assign_weigh_dist',False)
        # version 1 has k_j = 4
        # version 2 has k_j = 1 and k_r = 3
        # version 3 has k_j = 1 and k_r = 1

    def get_ref_noise_multi(self):
        # Find the distance between the same landmarks for different animals. Find the lower end of that distance as the 1% percentile. The noise shouldn't be larger half of (split the distance between both the animals) this distance.

        conf = self.conf
        tfile = os.path.join(conf.cachedir, conf.trainfilename + '.json')
        if not os.path.exists(tfile):
            # during inference train file might not exist. Use default value because it doesn't matter.
            return 0.05
        try:
            ims, pts = PoseTools.read_coco(tfile)
        except (KeyError, TypeError, ValueError):
            # a model trained before the switch to coco-format training
            # databases has a train file in the old format; some older
            # multi_only_ht train files also have a categories/annotation
            # keypoint-count mismatch (see commit 5d8a1ebc) and raise
            # ValueError instead. As above, the value doesn't matter during
            # inference.
            logging.info(f'{tfile} is not in coco format; using default ref noise')
            return 0.05
        occ = pts[...,2]
        pts = pts[...,:2]
        pts[occ<.5] = np.nan
        dd = np.linalg.norm(pts[:, None, ..., :2] - pts[:, :, None, ..., :2], axis=-1)/2
        if dd.shape[1] <2:
            return 0.05 # if there is only one animal, use a default value.
        aa = np.partition(dd, 1, axis=1)[:,1]

        span = np.nanmax(pts,axis=-2)-np.nanmin(pts,axis=-2)
        span = np.linalg.norm(span,axis=-1)
        norm_dist = aa / span[:, :, None]

        norm_dist = np.reshape(norm_dist, [-1, norm_dist.shape[-1]])
        vv = np.nanmin(np.nanpercentile(norm_dist, 1, axis=0, method='lower'))
        vv_min = np.nanmin(norm_dist.flatten()) # in case the percentile is nan or of there are few labels, use the min value.
        vv = np.nanmax([vv, vv_min])

        if np.isnan(vv):
            # in case only 1 animal is present, use a default value.
            vv = 0.05

        vv = np.max([vv,0.02]) # min 2% noise

        # select the min over all the landmarks. No per landmark adaptive noise.
        return vv

    def create_model(self):
        backbone_type = self.conf.get('mdn_backbone','resnet50')
        if not backbone_type.startswith('resnet'):
            use_hrnet = True
        else:
            use_hrnet = self.conf.get('mdn_use_hrnet',False)
        dropout = self.conf.get('mdn_dropout',0.0)
        im_sz = [int(ii//self.conf.rescale) for ii in self.conf.imsz]
        return mdn_joint(self.conf.n_classes, self.device,pretrain_freeze_bnorm=self.conf.pretrain_freeze_bnorm, k_j=self.k_j, k_r=self.k_r, wt_offset=self.wt_offset,fpn_joint_layer=self.fpn_joint_layer,fpn_ref_layer=self.fpn_ref_layer,pred_occluded=self.conf.predict_occluded,backbone_type=backbone_type,use_hrnet=use_hrnet,dropout=dropout,do_dist_pred=self.do_dist_pred,hmap_loss=self.hmap_loss,im_sz=im_sz)

    def loss_slow(self, preds, labels):
        n_classes = self.conf.n_classes
        offset = self.offset
        locs_joint, wts_joint, locs_ref, wts_ref, pred_occ, dist_pred = preds
        labels = labels.to(self.device)

        ll_joint = torch.sigmoid(wts_joint)
        ls = locs_joint.shape
        locs_joint_flat = locs_joint.reshape([locs_joint.shape[0],1,n_classes,2,self.k_j*ls[-2]*ls[-1]]).permute([0,1,4,2,3])
        ll_joint_flat = ll_joint.reshape([ll_joint.shape[0],self.k_j*ls[-1]*ls[-2]])

        valid = torch.all(torch.all(labels>-1000,dim=3),dim=2)

        dd = torch.norm(locs_joint_flat*offset-labels.unsqueeze(2),dim=-1)
        qq = torch.unsqueeze(labels[...,0],2)
        qq = qq.repeat([1,1,ls[-1]*ls[-2]*self.k_j,1])
        dd = torch.where(qq>-1000,dd,1000*torch.ones_like(dd))
        # dd has the distance between all the predictions and all the labels
        dd_all = dd.sum(-1)
        p_assign = torch.softmax(-dd_all.detach()/n_classes,axis=1)

        # loss between predictions and labels
        cur_pred_loss = 0
        cur_wt_loss = 0
        # assign each prediction to the label based on its distance. The compute the weighted loss between the prediction and that label
        ll_detach = ll_joint_flat

        dist_pred_loss = 0
        for b in range(locs_joint.shape[0]):
            for lpts in torch.where(valid[b,:])[0]:

                assign = p_assign[b,lpts,:]*ll_detach[b,:]
                assign_norm = assign/(assign.sum())
                dloss = assign_norm * dd_all[b,lpts,:]
                cur_pred_loss = cur_pred_loss + dloss.sum()
                cur_wt_loss = cur_wt_loss + (1.-assign.sum())**2

        joint_loss = cur_pred_loss / self.offset
        wt_loss = cur_wt_loss*n_classes

        # Loss to ensure that the number of predictions match the number of labeled animals. This weight needs to be upweighted otherwise the training converges to degenerate case where  ll_joint is predicted as zero, which would make joint_loss 0.
        # w_assign = p_assign * ll_joint_flat.unsqueeze(1)
        # wt_loss = (w_assign.sum(dim=-1) - valid.type(torch.float32))**2
        # wt_loss = n_classes * wt_loss.sum()

        cur_loss = 0
        locs_noise_mag = self.locs_noise
        locs_noise_mag = torch.tensor(locs_noise_mag).to(self.device)
        if locs_noise_mag > 0.001:
            locs_noise = locs_joint_flat + (torch.rand(locs_joint_flat.shape,device=self.device)-0.5)*2*locs_noise_mag
        else:
            locs_noise = locs_joint
        locs_noise = locs_noise * self.offset/self.ref_scale

        for b in range(ll_joint.shape[0]):
            for g in range(labels.shape[1]):
                if not valid[b,g]:
                    continue
                assign = p_assign[b,g,:]*ll_joint_flat[b,:]
                selex = torch.argmax(assign)
                # torch supports histogramming. Maybe instead of argmax that can be used.

                idx = torch.round(locs_noise[b, 0, selex, :, :]).int()
                # ids are predicted as x,y to match input locs.
                idx_y = torch.clamp(idx[:,1], 0, locs_ref.shape[-2] - 1)
                idx_x = torch.clamp(idx[:,0], 0, locs_ref.shape[-1] - 1)
                for cls in range(labels.shape[2]):
                    if (labels[b,g,cls,0] < -1000) or torch.isnan(labels[b,g,cls,0]):
                        continue

                    pp = labels[b, g, cls:cls + 1, :]
                    cur_ref = locs_ref[b, cls, :, :, idx_y[cls], idx_x[cls]] * self.ref_scale

                    dd_ref = torch.norm(pp-cur_ref.T,dim=-1)
                    ll_ref = torch.softmax(wts_ref[b,cls,:,idx_y[cls],idx_x[cls]],0)
                    cur_loss_ref = torch.sum(dd_ref*ll_ref)
                    cur_loss = cur_loss + cur_loss_ref

        ref_loss = cur_loss

        tot_loss = wt_loss  + joint_loss + ref_loss + dist_pred_loss
        return tot_loss / n_classes


    def loss(self, preds, labels_dict):
        labels = labels_dict['locs'].float()
        occ = labels_dict['occ'].float()
        labels = labels.to(self.device)
        occ = occ.to(self.device)
        n_classes = self.conf.n_classes
        offset = self.offset
        locs_joint, wts_joint, locs_ref, wts_ref, occ_pred,dist_pred = preds
        if self.init_from_model_file:
            # The wt_offset boost curriculum is for training from scratch. Applying it when starting from a trained model shifts the loss optimum for the detection logits down by wt_offset, suppressing detections at prediction time for the first half of training.
            j_wt_factor = 0.
        else:
            j_wt_factor = max(0,(self.step[1]*0.5-self.step[0])/(self.step[1]*0.5))
        wts_joint = wts_joint - self.wt_offset*j_wt_factor

        # ll_joint has the weight logits
        ll_joint = torch.sigmoid(wts_joint) + 1e-5

        # Mask the predictions
        if self.conf.multi_loss_mask:
            mask_down = labels_dict['mask'][:,::offset,::offset].to(self.device)
            ll_joint = torch.where(mask_down[:,None,:,:]>0.5,ll_joint,torch.zeros_like(ll_joint))

        ls = locs_joint.shape
        locs_joint_flat = locs_joint.reshape(
            [locs_joint.shape[0], 1, n_classes, 2, self.k_j * ls[-2] * ls[-1]]).permute([0, 1, 4, 2, 3])
        ll_joint_flat = ll_joint.reshape([ll_joint.shape[0], self.k_j * ls[-1] * ls[-2]])
        dist_pred_flat = dist_pred.reshape([dist_pred.shape[0],n_classes,self.k_j*ls[-1]*ls[-2]]).permute([0,2,1])

        valid = torch.any(torch.all(labels > -1000, dim=3), dim=2)
        valid_lbl = labels[...,0] > -1000
        missing = torch.all(~valid,1)

        dd = torch.norm(locs_joint_flat * offset - labels.unsqueeze(2), dim=-1)
        # dd has the distance between all the predictions and all the labels

        qq = torch.unsqueeze(labels[..., 0], 2)
        qq = qq.repeat([1, 1, ls[-1] * ls[-2] * self.k_j, 1])
        dd1 = torch.where(qq > -1000, dd, torch.zeros_like(dd))
        # Set the distances to 0 where labels are invalid

        n_pts = ((labels[..., 0]>-1000).sum(-1)+1)

        dd_all1 = dd1.sum(-1)  # all is all the landmarks
        qq_all = torch.unsqueeze(valid,2)
        qq_all = qq_all.repeat([1,1,ls[-1]*ls[-2]*self.k_j])
        # Set distances to invalid instances to a very high value.
        dd_all = torch.where(qq_all,dd_all1,10000*torch.ones_like(dd_all1)*self.conf.n_classes)
        dd_all = dd_all/n_pts[:,:,None]

        p_assign = torch.softmax(-dd_all.detach(), axis=1)

        # assign each prediction to the label based on its distance. Then compute the weighted loss between the prediction and that label
        assign = p_assign * torch.unsqueeze(ll_joint_flat, 1)
        assign[assign<1e-10] = 0
        assign_sum = torch.where(valid,assign.sum(axis=-1),torch.ones_like(assign[:,:,0]))
        assign_norm = assign/ torch.unsqueeze(assign_sum+1e-10,dim=-1)
        assign_norm_det = assign_norm.detach()

        dloss = (assign_norm*dd_all).sum(axis=-1)
        cur_pred_loss = torch.where(valid,dloss,torch.zeros_like(dloss))


        # loss for predicting the accuracy of our prediction
        d_pred_valid = torch.abs(dd-dist_pred_flat[:,None])
        dd_valid = torch.where(valid_lbl[:,:,None],d_pred_valid,torch.zeros_like(d_pred_valid))
        dist_pred_loss = (assign_norm_det * dd_valid.sum(axis=-1)).sum(axis=(-1,-2))/50
        # dist_pred_loss = 0

        # Predict occluded loss
        if self.conf.predict_occluded:
            occ_flat = occ_pred.reshape([occ_pred.shape[0], 1, n_classes, self.k_j * ls[-2] * ls[-1]]).permute(
                [0, 1, 3, 2])
            dd_occ = (occ_flat - occ[:,:,None]) ** 2
            dd_occ = torch.where(valid[:, :, None, None], dd_occ, torch.zeros_like(dd_occ))
            # Set the loss 0 where labels are missing
            dd_occ = dd_occ.sum(-1)
            docc_loss = (assign_norm_det * dd_occ).sum(axis=-1)
            cur_occ_loss = torch.where(valid, docc_loss, torch.zeros_like(docc_loss))
            cur_pred_loss = cur_pred_loss + cur_occ_loss*10
            # occ loss is roughly equal to missing a pose by 10px


        # We want only one prediction for each label. We penalize multiple predictions by taking the total weight that gets assigned to a label. This should sum to 1. However this leads to corner case where three close by pixels can have values < 0, but the sum of their sigmoids is 1. To avoid this have that they total weight for each label is 2. With this even for corner cases we will have that one pixels value is greater than 0. Also, this will force close by pixels too to predict the pose.

        assign_sum = assign.sum(axis=-1)
        assign_sum_sq = (assign**2).sum(axis=-1)
        assign_sum1 = torch.clamp(assign_sum,0,self.mdn_joint_max_assign*2)

        if self.use_base_loss:
            wt_loss_sum_target = 5.
        else:
            wt_loss_sum_target = 2.

        if 'mdn_scale_baseloss' in self.conf.__dict__:
            wt_loss_sum_target = n_pts
        else:
            wt_loss_sum_target = min(wt_loss_sum_target,self.mdn_joint_max_assign)

        wt_loss_all = (wt_loss_sum_target-assign_sum1)**2 + (wt_loss_sum_target/2-assign_sum_sq)**2 #+ (assign.max(axis=-1).values-1)**2*wt_loss_sum_target

        if self.mdn_assign_weigh_dist:
            dd_all_min = (dd_all + 1) / (dd_all + 1).min(axis=-1, keepdim=True).values
            dd_all_min = torch.clamp(dd_all_min.detach()-0.1,1,3)
            assign_dd = (assign / dd_all_min)

            wt_loss_all = wt_loss_all + ((assign_dd.detach() - assign)**2).sum(axis=-1)

        cur_wt_loss = torch.where(valid,wt_loss_all,torch.zeros_like(wt_loss_all))

        # when an example has no animal, use a different path.

        logit_sum = ll_joint_flat.sum(-1)
        logit_err = logit_sum**2
        cur_wt_loss_sum = torch.where(missing,logit_err,cur_wt_loss.sum(axis=-1))


        if 'mdn_down_weight' in self.conf.__dict__:
            down_wt = 1/self.conf.mdn_down_weight
        else:
            down_wt = 1.

        # Add base loss i.e., sum of all ll_joint. This is mainly so that all other weight locations have large negative value
        wt_loss = (cur_wt_loss_sum  * 10) #* n_classes
        # 10 is so that, 10 pixel mean error in distance loss is equivalent to missing the whole animal

        # if self.use_base_loss:
        #     cur_wt_loss_clamp = torch.zeros_like(wt_loss_all)
        # else:
        #     # underweight joint loss when animal detection weights are not working well
        #     assign_sum = torch.clamp(assign_sum,0,2) # missing is worse than more prediction
        #     cur_wt_loss_clamp = torch.where(valid,(2.-assign_sum)**2,torch.zeros_like(wt_loss_all))
        #
        # loss_wt = 1. - cur_wt_loss_clamp
        # loss_wt = torch.clamp(loss_wt,0.1,1.).detach()
        #
        # joint_loss = (cur_pred_loss*loss_wt).sum(axis=-1) #/ self.offset
        joint_loss = cur_pred_loss.sum(axis=-1)
        loss_wt = 1.

        if self.hmap_loss:
            ref_loss = self.ref_hmap_loss(locs_ref,labels_dict['hmap'],mask_down)
        else:
            ref_loss = self.ref_loss(locs_ref,wts_ref,labels,locs_joint_flat,assign,valid_lbl,loss_wt)


        tot_loss = wt_loss  + (joint_loss + ref_loss + dist_pred_loss)*down_wt
        return tot_loss / n_classes

    def ref_loss(self,locs_ref,wts_ref,labels,locs_joint_flat,assign,valid_lbl,loss_wt):
        # Loss to ensure that the number of predictions match the number of labeled animals. This weight needs to be upweighted otherwise the training converges to degenerate case where  ll_joint is predicted as zero, which would make joint_loss 0.

        assign_ndx = torch.argmax(assign, axis=-1)
        bsz = labels.shape[0]
        n_max = labels.shape[1]
        npts = labels.shape[2]

        # Add noise to the joint predictions so that refined predctions learn to predict well even if the joint predictions are not accurate.
        if self.scaled_noise:
            scaled_noise_mag = self.locs_noise

            # FInd the x-span and y-span of each label
            label_span = torch.zeros_like(labels[...,0,:],device=self.device)
            dist_closest = torch.ones_like(labels[...,0],device=self.device)* 10000
            for l1 in range(labels.shape[0]):
                for l2 in range(labels.shape[1]):
                    sel_pts = valid_lbl[l1,l2,:]
                    if ~torch.any(sel_pts):
                        continue
                    label_span[l1,l2,:] = torch.max(labels[l1,l2,sel_pts,:],dim=0).values - torch.min(labels[l1,l2,sel_pts,:],dim=0).values
                    for l3 in range(labels.shape[2]):
                        if not sel_pts[l3]:
                            continue
                        other_labels = labels[l1,valid_lbl[l1,:,l3],l3,:]
                        if other_labels.shape[0] == 1:
                            continue
                        dist_others = torch.norm(other_labels - labels[l1,l2,l3,:],dim=-1)
                        dist_closest[l1,l2,l3] = torch.topk(dist_others,2,dim=0,largest=False).values[1]

            dist_closest = dist_closest/2

            # # use a fraction of it as noise to be added to the label
            label_span = label_span[:,:,None].repeat([1,1,npts,1])* scaled_noise_mag

            # # For each landmark (i) find the closest landmark (i) from all other animal.
            # # The max noise that we add to the label should be half the distance to the closest landmark if it is larger than the span of the label.
            # label_dist = torch.norm(labels[:,None]-labels[:,:,None,:],dim=-1)
            # dist_closest = torch.topk(label_dist,2,dim=2,largest=False).values[:,:,1]/2


            dist_closest = dist_closest[...,None].repeat([1,1,1,2])
            dist_closest_span = dist_closest/torch.sqrt(torch.tensor(2))

            # If the span is smaller than the distance to closest landmark, then use the span as the noise else cap it to the half the distance to the closest landmark
            span_dist = torch.norm(label_span,dim=-1,keepdim=True).repeat([1,1,1,2])
            label_span = torch.where(span_dist<dist_closest,label_span,dist_closest_span)

            # Index locs_joint_flat directly rather than repeating it n_max times first.
            # Its dim 1 has size 1, so every copy the repeat made was identical and the
            # gather below picked among them arbitrarily; i1 and assign_ndx already
            # broadcast to [bsz, n_max]. Same result, without allocating the copies.
            i1, _ = torch.meshgrid(torch.arange(0, bsz, device=self.device), torch.arange(0, n_max, device=self.device))
            idx_pre = locs_joint_flat[i1, 0, assign_ndx, :, :]*self.offset/self.ref_scale

            # Add noise to the joint predictions
            if self.locs_noise_type == 'uniform':
                label_noise = (torch.rand(idx_pre.shape, device=self.device) - 0.5) * 2 * label_span
            elif self.locs_noise_type == 'gaussian':
                label_noise = torch.randn(idx_pre.shape, device=self.device) * label_span
            elif self.locs_noise_type == 'laplacian':
                label_noise = torch.distributions.laplace.Laplace(0, 1).sample(idx_pre.shape).to(self.device) * label_span

            label_noise = label_noise/self.ref_scale
            idx = torch.round(idx_pre + label_noise).long()

        else:
            locs_noise_mag = self.locs_noise
            locs_noise_mag = torch.tensor(locs_noise_mag).to(self.device)
            if locs_noise_mag > 0.001:
                locs_noise = locs_joint_flat + (
                            torch.rand(locs_joint_flat.shape, device=self.device) - 0.5) * 2 * locs_noise_mag
            else:
                locs_noise = locs_joint_flat

            locs_noise = locs_noise * self.offset/self.ref_scale
            i1, _ = torch.meshgrid(torch.arange(0, bsz, device=self.device), torch.arange(0, n_max, device=self.device))
            idx = torch.round(locs_noise[i1, 0, assign_ndx, :, :]).long()

        idx_y = torch.clamp(idx[..., 1], 0, locs_ref.shape[-2] - 1)
        idx_x = torch.clamp(idx[..., 0], 0, locs_ref.shape[-1] - 1)

        # Index the reference maps directly instead of first replicating them n_max times
        # along a new animal axis. That replication cost n_max copies of the full
        # resolution maps, all identical and all retained for the backward pass, while the
        # gather below only ever reads [bsz, n_max, npts] positions out of them, which is
        # what runs an 80GB card out of memory once max_n_animals is large. idx_y and
        # idx_x already carry the animal axis, so the old i2 index only ever chose between
        # identical copies and dropping it leaves the result bit for bit identical.
        i1, _, i3 = torch.meshgrid(torch.arange(bsz, device=self.device), torch.arange(n_max, device=self.device),
                                   torch.arange(npts, device=self.device))
        ref_pred = locs_ref[i1, i3, :, :, idx_y, idx_x]
        ref_pred = ref_pred * self.ref_scale
        ref_wts = wts_ref[i1, i3, :, idx_y, idx_x]
        ref_wts = torch.softmax(ref_wts, 3)
        ref_dist = torch.norm(ref_pred - torch.unsqueeze(labels, -1), dim=-2)
        ref_loss_all = torch.sum(ref_wts * ref_dist, dim=-1)
        ref_loss_sel = torch.where(valid_lbl, ref_loss_all, torch.zeros_like(ref_loss_all))
        ref_loss = ref_loss_sel.sum(axis=-1)

        # downweight refine loss if the animal detection is not working.
        ref_loss = (ref_loss*loss_wt).sum(axis=-1)

        return ref_loss


    def ref_hmap_loss(self,locs_ref,labels_hmap,mask_down):
        if self.conf.multi_loss_mask:
            locs_ref = torch.where(mask_down[:, None, :, :] > 0.5, locs_ref, torch.zeros_like(locs_ref))
        return ((locs_ref-labels_hmap)**2).sum(axis=(-1,-2,-3))


    def loss_sq(self, preds, labels_dict):
        labels = labels_dict['locs'].float()
        occ = labels_dict['occ'].float()
        labels = labels.to(self.device)
        occ = occ.to(self.device)
        n_classes = self.conf.n_classes
        offset = self.offset
        locs_joint, wts_joint, locs_ref, wts_ref, occ_pred = preds
        if self.init_from_model_file:
            # The wt_offset boost curriculum is for training from scratch. Applying it when starting from a trained model shifts the loss optimum for the detection logits down by wt_offset, suppressing detections at prediction time for the first half of training.
            j_wt_factor = 0.
        else:
            j_wt_factor = max(0,(self.step[1]*0.5-self.step[0])/(self.step[1]*0.5))
        wts_joint = wts_joint - self.wt_offset*j_wt_factor

        # ll_joint has the weight logits
        ll_joint = torch.sigmoid(wts_joint)

        # Mask the predictions
        if self.conf.multi_loss_mask:
            mask_down = labels_dict['mask'][:,::offset,::offset].to(self.device)
            ll_joint = torch.where(mask_down[:,None,:,:]>0,ll_joint,torch.zeros_like(ll_joint))

        ls = locs_joint.shape
        locs_joint_flat = locs_joint.reshape(
            [locs_joint.shape[0], 1, n_classes, 2, self.k_j * ls[-2] * ls[-1]]).permute([0, 1, 4, 2, 3])
        ll_joint_flat = ll_joint.reshape([ll_joint.shape[0], self.k_j * ls[-1] * ls[-2]])
        valid = torch.any(torch.all(labels > -1000, dim=3), dim=2)
        valid_lbl = labels[...,0] > -1000
        missing = torch.all(~valid,1)

        dd = torch.sum( (locs_joint_flat * offset - labels.unsqueeze(2))**2, dim=-1)
        # dd has the distance between all the predictions and all the labels

        qq = torch.unsqueeze(labels[..., 0], 2)
        qq = qq.repeat([1, 1, ls[-1] * ls[-2] * self.k_j, 1])
        dd1 = torch.where(qq > -1000, dd, torch.zeros_like(dd))
        # Set the distances to 0 where labels are invalid

        dd_all1 = dd1.sum(-1)  # all is all the landmarks
        qq_all = torch.unsqueeze(valid,2)
        qq_all = qq_all.repeat([1,1,ls[-1]*ls[-2]*self.k_j])
        # Set distances to invalid label instances to a very high value.
        dd_all = torch.where(qq_all,dd_all1,10000000*torch.ones_like(dd_all1)*self.conf.n_classes)

        p_assign = torch.softmax(-torch.sqrt(dd_all.detach()), axis=1)

        # assign each prediction to the label based on its distance. Then compute the weighted loss between the prediction and that label
        assign = p_assign * torch.unsqueeze(ll_joint_flat, 1)
        assign_sum = torch.where(valid,assign.sum(axis=-1),torch.ones_like(assign[:,:,0]))
        assign_norm = assign/ torch.unsqueeze(assign_sum+1e-10,dim=-1)
        dloss = (assign_norm*dd_all).sum(axis=-1)
        cur_pred_loss = torch.where(valid,dloss,torch.zeros_like(dloss))

        # Predict occluded loss
        if self.conf.predict_occluded:
            occ_flat = occ_pred.reshape([occ_pred.shape[0], 1, n_classes, self.k_j * ls[-2] * ls[-1]]).permute(
                [0, 1, 3, 2])
            dd_occ = (occ_flat - occ[:,:,None]) ** 2
            dd_occ = torch.where(valid[:, :, None, None], dd_occ, torch.zeros_like(dd_occ))
            # Set the loss 0 where labels are missing
            dd_occ = dd_occ.sum(-1)
            docc_loss = (assign_norm * dd_occ).sum(axis=-1)
            cur_occ_loss = torch.where(valid, docc_loss, torch.zeros_like(docc_loss))
            cur_pred_loss = cur_pred_loss + cur_occ_loss*10
            # occ loss is roughly equal to missing a pose by 10px


        # We want only one prediction for each label. We penalize multiple predictions by taking the total weight that gets assigned to a label. This should sum to 1. However this leads to corner case where three close by pixels can have values < 0, but the sum of their sigmoids is 1. To avoid this have that they total weight for each label is 2. With this even for corner cases we will have that one pixels value is greater than 0. Also, this will force close by pixels too to predict the pose.
        assign_sum = assign.sum(axis=-1)
        wt_loss_all = (2.-assign_sum)**2
        cur_wt_loss = torch.where(valid,wt_loss_all,torch.zeros_like(wt_loss_all))

        # when an example has no animal, use a different path.
        logit_sum = ll_joint_flat.sum(-1)
        logit_err = logit_sum**2
        cur_wt_loss_sum = torch.where(missing,logit_err,cur_wt_loss.sum(axis=-1))
        wt_loss = (cur_wt_loss_sum * n_classes*n_classes * 10)

        # underweight joint loss when animal detection weights are not working well
        assign_sum = torch.clamp(assign_sum,0,2) # missing is worse than more prediction
        cur_wt_loss_clamp = torch.where(valid,(2.-assign_sum)**2,torch.zeros_like(wt_loss_all))

        loss_wt = 1 - cur_wt_loss_clamp
        loss_wt = torch.clamp(loss_wt,0.1,1).detach()

        joint_loss = (cur_pred_loss*loss_wt).sum(axis=-1) #/ self.offset


        # Loss to ensure that the number of predictions match the number of labeled animals. This weight needs to be upweighted otherwise the training converges to degenerate case where  ll_joint is predicted as zero, which would make joint_loss 0.

        locs_noise_mag = self.locs_noise
        locs_noise_mag = torch.tensor(locs_noise_mag).to(self.device)
        if locs_noise_mag > 0.001:
            locs_noise = locs_joint_flat + (
                        torch.rand(locs_joint_flat.shape, device=self.device) - 0.5) * 2 * locs_noise_mag
        else:
            locs_noise = locs_joint_flat
        locs_noise = locs_noise * self.offset/self.ref_scale

        assign_ndx = torch.argmax(assign, axis=-1)
        bsz = labels.shape[0]
        n_max = labels.shape[1]
        npts = labels.shape[2]
        # See ref_loss above: index directly rather than replicating along an animal axis.
        i1, _ = torch.meshgrid(torch.arange(0, bsz, device=self.device), torch.arange(0, n_max, device=self.device))
        idx = torch.round(locs_noise[i1, 0, assign_ndx, :, :]).long()
        idx_y = torch.clamp(idx[..., 1], 0, locs_ref.shape[-2] - 1)
        idx_x = torch.clamp(idx[..., 0], 0, locs_ref.shape[-1] - 1)

        i1, _, i3 = torch.meshgrid(torch.arange(bsz, device=self.device), torch.arange(n_max, device=self.device),
                                   torch.arange(npts, device=self.device))
        ref_pred = locs_ref[i1, i3, :, :, idx_y, idx_x]
        ref_pred = ref_pred * self.ref_scale
        ref_wts = wts_ref[i1, i3, :, idx_y, idx_x]
        ref_wts = torch.softmax(ref_wts, 3)
        ref_dist = torch.sum( (ref_pred - torch.unsqueeze(labels, -1))**2, dim=-2)
        ref_loss_all = torch.sum(ref_wts * ref_dist, dim=-1)
        ref_loss_sel = torch.where(valid_lbl, ref_loss_all, torch.zeros_like(ref_loss_all))
        ref_loss = ref_loss_sel.sum(axis=-1)

        # downweight refine loss if the animal detection is not working.
        ref_loss = (ref_loss*loss_wt).sum(axis=-1)

        tot_loss = wt_loss  + joint_loss + ref_loss
        return tot_loss / n_classes


    def create_targets(self, inputs):
        target_dict = {'locs':inputs['locs']}
        if 'mask' in inputs.keys():
            target_dict['mask'] = inputs['mask']
        target_dict['occ'] = inputs['occ']
        if self.hmap_loss:
            nn = inputs['locs'].numpy()
            joints = np.concatenate([nn,nn[...,0:1]>-1000],axis=-1)
            hmaps = []
            for jj in joints:
                hmaps.append(self.heatmap_gen(jj/4))
            hmap = np.stack(hmaps)
            # hmap = PoseTools.create_label_images(inputs['locs'],self.conf.imsz,4,1.5)
            target_dict['hmap'] = torch.tensor(hmap).float().to(self.device)
        return target_dict

    def get_joint_pred(self,preds):
        n_max = self.conf.max_n_animals
        n_min = self.conf.min_n_animals
        # all outputs are tensors on self.device. 
        # locs_joint: (bsz, n_classes, 2, k_joint, n_y_j, n_x_j), Joint location predictions per grid cell
        # logits_joint: (bsz, k_joint, n_y_j, n_x_j), Joint detection confidence scores
        # locs_ref: (bsz, n_classes, 2, k_ref, n_y_r, n_x_r), Refined location predictions
        # logits_ref: (bsz, n_classes, k_ref, n_y_r, n_x_r), Refined detection confidence scores
        # occ_out: (bsz, n_classes, k_joint, n_y_j, n_x_j), Occlusion predictions
        # dist_pred: (bsz, n_classes, k_joint, n_y_j, n_x_j) or None, Distance uncertainty predictions
        locs_joint, logits_joint, locs_ref, logits_ref, occ_out,dist_pred = preds
        bsz = locs_joint.shape[0]
        n_classes = locs_joint.shape[1]
        n_x_j = locs_joint.shape[-1]; n_y_j = locs_joint.shape[-2]
        n_x_r = locs_ref.shape[-1]; n_y_r = locs_ref.shape[-2]
        locs_offset = self.offset
        k_ref = locs_ref.shape[-3]
        k_joint = locs_joint.shape[-3]
        ll_joint_flat = logits_joint.reshape([-1,k_joint*n_x_j*n_y_j])

        # to view the locs_ref
        # xx, yy = np.meshgrid(np.arange(locs_ref.shape[-1]), np.arange(locs_ref.shape[-2]))
        # pt.show_stack(tn(locs_ref[0, 9, :, 0]) - np.stack([xx, yy]), 1, 2, 'jet')

        #overlaid on input image imn
        # ff(); imshow(imn,'gray'); imshow(cv2.resize(tn(locs_ref[0,9,0,0])-xx,imn.shape[::-1]),alpha=0.8)
        # ff(); imshow(imn,'gray'); imshow(cv2.resize(tn(locs_ref[0,9,1,0])-yy,imn.shape[::-1]),alpha=0.8)

        if not self.hmap_loss:
            locs_ref = locs_ref * self.ref_scale



        if hasattr(self.conf,'mdn_joint_thres'):
            joint_thres = self.conf.mdn_joint_thres
        else:
            joint_thres = -3. # sigmoid thresh of 0.05

        preds_ref = torch.full([bsz,n_max, n_classes,2], torch.nan, device=self.device)
        conf_ref = torch.full([bsz,n_max,n_classes], -100., device=self.device)
        preds_joint = torch.full([bsz,n_max, n_classes,2], torch.nan, device=self.device)
        pred_occ = torch.full([bsz,n_max, n_classes], torch.nan, device=self.device)
        conf_joint = torch.full([bsz,n_max], -100., device=self.device)
        if dist_pred is not None:
            dist_joint = torch.full([bsz,n_max,n_classes], torch.nan, device=self.device)
        else:
            dist_joint = None
        match_dist_factor = self.conf.multi_match_dist_factor
        assert ll_joint_flat.shape[1] >= n_min, f'The max number of animals with image size {self.conf.imsz} is {ll_joint_flat.shape[1]} while the minimum animals set is {n_min}'
        top_k_factor = self.top_k_factor

        k_sz = 9 if (self.offset<16) else 3
        p_sz = (k_sz-1)//2
        k = np.clip(n_max * 5, n_min, ll_joint_flat.shape[1])
        # cur_wt_batch was only using max_pool for k_joint_i = 0, so only compute that one. 
        # possibly k_joint is always 1
        max_pool_batch = F.max_pool2d(logits_joint[:,:1,...], kernel_size=k_sz, stride=1, padding=p_sz) # (bsz, 1, n_y_j, n_x_j)
        cur_wt_batch = torch.where(max_pool_batch[:,0] == logits_joint[:,0], logits_joint[:,0], -100) # (bsz, n_y_j, n_x_j)
        ids_batch = cur_wt_batch.reshape(bsz, -1).topk(k, dim=1)[1]  # (bsz, k)

        cls_idx = torch.arange(n_classes, device=self.device)
        patch_offset_y, patch_offset_x = torch.meshgrid(torch.arange(-1, 2, device=self.device),
                                        torch.arange(-1, 2, device=self.device), indexing='ij')
        patch_offset_y = patch_offset_y.flatten()  # (n_patch,)
        patch_offset_x = patch_offset_x.flatten()  # (n_patch,)
        n_patch = len(patch_offset_y)

        # --- Batch-refine all candidates for all frames at once ---
        # Unravel all candidate indices: ids_batch is (bsz, k)
        # For k_joint=1, idx_k is always 0
        ids_flat = ids_batch.flatten()  # (bsz*k,)
        idx_all = torch.stack(unravel_index(ids_flat, [k_joint, n_y_j, n_x_j]))  # (3, bsz*k)
        idx_k = idx_all[0].reshape(bsz, k)   # (bsz, k)
        idx_y = idx_all[1].reshape(bsz, k)   # (bsz, k)
        idx_x = idx_all[2].reshape(bsz, k)   # (bsz, k)

        # Batch index for advanced indexing
        batch_idx = torch.arange(bsz, device=self.device)[:, None].expand(-1, k)  # (bsz, k)

        # Joint predictions at all candidate locations
        # locs_joint is (bsz, n_classes, 2, k_joint, n_y_j, n_x_j)
        # Advanced indices batch_idx, idx_k, idx_y, idx_x are (bsz, k), : fills n_classes and 2
        all_joint_locs = locs_joint[batch_idx, :, :, idx_k, idx_y, idx_x]  # (bsz, k, n_classes, 2)

        # Confidence at all candidate locations: logits_joint is (bsz, k_joint, n_y_j, n_x_j)
        all_joint_conf = logits_joint[batch_idx, idx_k, idx_y, idx_x]  # (bsz, k)

        # Confidence threshold mask
        all_above_thresh = ll_joint_flat[batch_idx, ids_batch] >= joint_thres  # (bsz, k)

        if not self.hmap_loss:
            # Ref map coordinates for all candidates
            rpred_all = all_joint_locs * self.offset / self.ref_scale  # (bsz, k, n_classes, 2)
            mm_all = torch.round(rpred_all).long()  # (bsz, k, n_classes, 2)
            isout = (mm_all[..., 0] >= n_x_r) | (mm_all[..., 1] >= n_y_r) | \
                    (mm_all[..., 0] < 0) | (mm_all[..., 1] < 0)  # (bsz, k, n_classes)

            # Fallback locations for out-of-bounds classes
            all_ref_locs_out = all_joint_locs * locs_offset  # (bsz, k, n_classes, 2)

            # Clamped ref coordinates for in-bounds refinement
            mm_x_clamped = torch.clamp(mm_all[..., 0], 1, n_x_r - 2)  # (bsz, k, n_classes)
            mm_y_clamped = torch.clamp(mm_all[..., 1], 1, n_y_r - 2)  # (bsz, k, n_classes)

            # Compute ref refinement for all (bsz, k, n_classes) at once
            mm_y_patch = mm_y_clamped[:, :, :, None] + patch_offset_y  # (bsz, k, n_classes, n_patch)
            mm_x_patch = mm_x_clamped[:, :, :, None] + patch_offset_x  # (bsz, k, n_classes, n_patch)

            # Best ref component at each (batch, candidate, class) location
            b_exp = batch_idx[:, :, None]    # (bsz, k, 1)
            c_exp = cls_idx[None, None, :]   # (1, 1, n_classes)
            pt_selex_all = logits_ref[b_exp, c_exp, :, mm_y_clamped, mm_x_clamped].argmax(dim=-1)  # (bsz, k, n_classes)

            # Gather 3x3 patches from locs_ref for all candidates
            # locs_ref is (bsz, n_classes, 2, k_ref, n_y_r, n_x_r)
            b_patch = batch_idx[:, :, None, None]      # (bsz, k, 1, 1)
            c_patch = cls_idx[None, None, :, None]      # (1, 1, n_classes, 1)
            pt_patch = pt_selex_all[:, :, :, None]      # (bsz, k, n_classes, 1)
            patches = locs_ref[b_patch, c_patch, :, pt_patch, mm_y_patch, mm_x_patch]  # (bsz, k, n_classes, n_patch, 2)
            all_ref_locs_in = patches.mean(dim=-2)  # (bsz, k, n_classes, 2)

            # Ref confidence for in-bounds
            all_ref_conf_in = logits_ref[b_exp, c_exp, pt_selex_all, mm_y_clamped, mm_x_clamped]  # (bsz, k, n_classes)

            # Combine in/out: use ref for in-bounds, joint fallback for out-of-bounds
            all_cur_ref = torch.where(isout.unsqueeze(-1), all_ref_locs_out, all_ref_locs_in)  # (bsz, k, n_classes, 2)
            all_cur_ref_conf = torch.where(isout, all_joint_conf.unsqueeze(-1).expand(-1, -1, n_classes), all_ref_conf_in)  # (bsz, k, n_classes)

        # Also pre-extract occ and dist for all candidates
        all_joint_preds = all_joint_locs * locs_offset  # (bsz, k, n_classes, 2)
        if dist_pred is not None:
            # dist_pred is (bsz, n_classes, k_joint, n_y_j, n_x_j)
            all_dist = dist_pred[batch_idx, :, idx_k, idx_y, idx_x]  # (bsz, k, n_classes)
        if self.conf.predict_occluded:
            # occ_out is (bsz, n_classes, k_joint, n_y_j, n_x_j)
            all_occ = occ_out[batch_idx, :, idx_k, idx_y, idx_x]  # (bsz, k, n_classes)

        # --- Sequential NMS selection (cheap lookups) ---
        for ndx in range(bsz):
            done_count = 0
            for ci in range(k):
                if not all_above_thresh[ndx, ci] and done_count >= n_min:
                    break

                cur_ref = all_cur_ref[ndx, ci]  # (n_classes, 2)
                if torch.all(cur_ref[:,0]>n_x_r*self.ref_scale) or torch.all(cur_ref[:,1]>n_y_r*self.ref_scale) or torch.all(cur_ref<0):
                    # if the ref prediction is out of bounds, skip NMS since the joint prediction is the fallback and is not expected to be accurate. This also avoids the issue where the ref prediction for all classes are out of bounds and are same, which causes them to suppress each other in NMS.
                    continue

                # NMS on refined predictions
                cur_sz = torch.mean(cur_ref.max(dim=-2)[0] - cur_ref.min(dim=-2)[0])
                nms_dist = cur_sz * match_dist_factor

                dprev = torch.norm(preds_ref[ndx, ...] - cur_ref[None, ...], dim=-1).mean(-1)
                if (not torch.all(torch.isnan(dprev))) and (nanmin(dprev) < nms_dist):
                    continue

                preds_ref[ndx, done_count, ...] = cur_ref
                conf_ref[ndx, done_count, :] = all_cur_ref_conf[ndx, ci]
                preds_joint[ndx, done_count, ...] = all_joint_preds[ndx, ci]
                if dist_pred is not None:
                    dist_joint[ndx, done_count, :] = all_dist[ndx, ci]
                if self.conf.predict_occluded:
                    pred_occ[ndx, done_count, ...] = all_occ[ndx, ci]
                conf_joint[ndx, done_count] = all_joint_conf[ndx, ci]

                done_count += 1
                if done_count >= n_max:
                    break

        preds_joint = preds_joint.detach().cpu().numpy().copy()
        conf_joint = conf_joint.detach().cpu().numpy().copy()
        pred_occ = pred_occ.detach().cpu().numpy().copy()

        if self.hmap_loss:
            preds_ref, conf_ref = self.get_hmap_preds(locs_ref,n_max)
            preds_ref = preds_ref.detach().cpu().numpy().copy()
            conf_ref = conf_ref.detach().cpu().numpy().copy()
            preds_ref, conf_ref = self.match_ref_to_joint(preds_ref,preds_joint,conf_ref,conf_joint)
        else:
            preds_ref = preds_ref.detach().cpu().numpy().copy()
            conf_ref = conf_ref.detach().cpu().numpy().copy()

        if dist_pred is not None:
            dist_joint = dist_joint.detach().cpu().numpy().copy()


        return {'ref':preds_ref,'joint':preds_joint,'conf_joint':conf_joint,'conf_ref':conf_ref,'pred_occ':pred_occ,'conf_dist':dist_joint}

    def get_hmap_preds(self,locs_ref,n_max):
        h_thresh = 0.1
        all_pts = torch.ones([locs_ref.shape[0],n_max,locs_ref.shape[1],2],device=self.device) * np.nan
        all_sc = torch.ones([locs_ref.shape[0],n_max,locs_ref.shape[1]],device=self.device) * -1
        for a in range(locs_ref.shape[0]):
            for ndx in range(locs_ref.shape[1]):
                ll = locs_ref[a, ndx].clone()
                ll_nms = torch.ones_like(ll) < 0.5
                ll_nms[1:-1, 1:-1] = (ll[1:-1, 1:-1] > ll[:-2, 1:-1]) & \
                                     (ll[1:-1, 1:-1] > ll[2:, 1:-1]) & \
                                     (ll[1:-1, 1:-1] > ll[1:-1, :-2]) & \
                                     (ll[1:-1, 1:-1] > ll[1:-1, 2:])
                ll[~ll_nms] = 0
                scr, pts = ll.view(-1).topk(n_max)
                scr = scr.detach()
                pts = pts.float()
                drop = scr < h_thresh
                scr[drop] = -1
                pts = torch.stack([pts % ll.shape[1], pts // ll.shape[1]], dim=-1).float()
                ll1 = locs_ref[a, ndx].clone()
                H,W = ll1.shape
                for ixx,pp in enumerate(pts):
                    py = int(pp[1])
                    px = int(pp[0])
                    if ll1[py,min(W-1,px+1)] > ll1[py,max(0,px-1)]:
                        pp[0] += 0.25
                    else:
                        pp[0] -= 0.25
                    if ll1[min(H-1,py+1),px] > ll1[max(0,py-1),px]:
                        pp[1] += 0.25
                    else:
                        pp[1] -= 0.25
                    pts[ixx,:] = pp

                pts[drop,:] = torch.nan
                all_pts[a,:,ndx,...] = pts*4
                all_sc[a,:,ndx] = scr
        return all_pts,all_sc

    def match_ref_to_joint(self,preds_ref,preds_joint,conf_ref,conf_joint):
        n_max = self.conf.max_n_animals
        n_min = self.conf.min_n_animals
        n_classes = preds_ref.shape[2]
        out_ref = np.ones_like(preds_ref) * np.nan
        out_scr = np.ones_like(conf_ref) * -1

        for aa in range(preds_ref.shape[0]):
            cur_r = preds_ref[aa]
            cur_j = preds_joint[aa]
            cur_sz = np.sqrt(np.prod(cur_j.max(axis=-2)-cur_j.min(axis=-2),axis=-1))
            dd = np.linalg.norm(cur_r[None,:]-cur_j[:,None,:],axis=-1)/cur_sz[:,None,None]
            dd[cur_sz<(self.min_hmap_sz*4),...] = 100
            dd[np.isnan(dd)] = 100
            dd[dd>0.5] = 100
            for cls in range(n_classes):
                # do hungarian match using dd
                curd = dd[...,cls]
                jid,rid = linear_sum_assignment(curd)
                for ii in range(n_max):
                    if curd[jid[ii],rid[ii]]>10:
                        out_ref[aa,jid[ii],cls,:] = preds_joint[aa,jid[ii],cls,:]
                        out_scr[aa,jid[ii],cls] = -1
                    else:
                        out_ref[aa,jid[ii],cls,:] = preds_ref[aa,rid[ii],cls,:]
                        out_scr[aa,jid[ii],cls] = conf_ref[aa,rid[ii],cls]


        return out_ref,out_scr

    def get_joint_pred_up(self,preds,up_sample=8):
        n_max = self.conf.max_n_animals
        n_min = self.conf.min_n_animals
        locs_joint, logits_joint_in, locs_ref, logits_ref, occ_out = preds
        bsz = locs_joint.shape[0]
        n_classes = locs_joint.shape[1]

        l_sh = logits_joint_in.shape
        n_sh = (l_sh[2]*up_sample,l_sh[3]*up_sample)
        logits_joint = torch.nn.functional.interpolate(logits_joint_in,size=n_sh,mode='bicubic')

        # Do nms on logits_joint to reduce the number of candidates
        min_logit = logits_joint.min()
        l_pad = torch.nn.functional.pad(logits_joint, [1, 1, 1, 1], value=min_logit)
        lx1 = l_pad[:, :, 1:-1, 0:-2]
        lx2 = l_pad[:, :, 1:-1, 2:]
        ly2 = l_pad[:, :, 2:, 1:-1]
        ly1 = l_pad[:, :, 0:-2, 1:-1]
        l_nms = (logits_joint > lx1) & (logits_joint > lx2) & (logits_joint > ly1) & (logits_joint > ly2)
        logits_debug = logits_joint.clone()
        logits_joint[~l_nms] = min_logit

        n_x_j = locs_joint.shape[-1]; n_y_j = locs_joint.shape[-2]
        n_x_r = locs_ref.shape[-1]; n_y_r = locs_ref.shape[-2]
        locs_offset = self.offset
        k_ref = locs_ref.shape[-3]
        k_joint = locs_joint.shape[-3]
        ll_joint_flat = logits_joint.reshape([-1,k_joint*n_sh[0]*n_sh[1]])
        locs_ref = locs_ref * self.ref_scale

        preds_ref = torch.ones([bsz,n_max, n_classes,2],device=self.device) * np.nan
        conf_ref = torch.ones([bsz,n_max,n_classes],device=self.device)
        preds_joint = torch.ones([bsz,n_max, n_classes,2],device=self.device) * np.nan
        pred_occ = torch.ones([bsz,n_max, n_classes],device=self.device) * np.nan
        conf_joint = torch.ones([bsz,n_max],device=self.device)
        match_dist_factor = self.conf.multi_match_dist_factor
        assert ll_joint_flat.shape[1] > n_min, f'The max number of animals with image size {self.conf.imsz} is {ll_joint_flat.shape[1]} while the minimum animals set is {n_min}'

        k = np.clip(n_max*5,n_min,ll_joint_flat.shape[1])
        for ndx in range(bsz):
            # n_preds = np.count_nonzero(ll_joint_flat[ndx,:]>0)
            # n_preds = np.clip(n_preds,n_min,np.inf)
            ids = ll_joint_flat[ndx,:].topk(k)[1]
            done_count = 0
            cur_n = 0
            while (done_count < n_max) and (cur_n<len(ids)):
                sel_ex = ids[cur_n]
                cur_n += 1

                if (ll_joint_flat[ndx,sel_ex] < 0) and (done_count >= n_min):
                    break

                idx = unravel_index(sel_ex, [k_joint,n_sh[0], n_sh[1]])
                idx = list(idx)
                idx[1] = torch.round(torch.true_divide(idx[1],up_sample)).int()
                idx[2] = torch.round(torch.true_divide(idx[2],up_sample)).int()
                curp = locs_joint[ndx,...,idx[0],idx[1],idx[2]] * locs_offset
                dprev = torch.norm(preds_joint[ndx,...]-curp[None,...],dim=-1).mean(-1)

                # Find the animal size as the mean length of the bounding box
                cur_sz =  torch.mean(curp.max(axis=-2)[0]-curp.min(axis=-2)[0])
                nms_dist = cur_sz * match_dist_factor
                if ( not torch.all(torch.isnan(dprev))) and (nanmin(dprev) < nms_dist):
                    continue
                preds_joint[ndx,done_count,...] = locs_joint[ndx,...,idx[0],idx[1],idx[2]] * locs_offset
                if self.conf.predict_occluded:
                    pred_occ[ndx,done_count,...] = occ_out[ndx,...,idx[0],idx[1],idx[2]]
                conf_joint[ndx,done_count] = logits_joint[ndx,idx[0],idx[1],idx[2]]
                for cls in range(n_classes):
                    rpred = locs_joint[ndx, cls, :, idx[0], idx[1], idx[2]] * self.offset/self.ref_scale
                    mm = torch.round(rpred).int()
                    mm_y = torch.clamp(mm[1],0,n_y_r-1)
                    mm_x = torch.clamp(mm[0],0,n_x_r-1)
                    pt_selex = logits_ref[ndx,cls,:,mm_y,mm_x].argmax()
                    cur_pred = locs_ref[ndx,cls,:,pt_selex,mm_y,mm_x]
                    preds_ref[ndx,done_count,cls,:] = cur_pred
                    conf_ref[ndx,done_count,cls] = logits_ref[ndx,cls,pt_selex,mm_y,mm_x]

                done_count += 1

        preds_ref = preds_ref.detach().cpu().numpy().copy()
        preds_joint = preds_joint.detach().cpu().numpy().copy()
        conf_ref = conf_ref.detach().cpu().numpy().copy()
        conf_joint = conf_joint.detach().cpu().numpy().copy()
        pred_occ = pred_occ.detach().cpu().numpy().copy()


        return {'ref':preds_ref,'joint':preds_joint,'conf_joint':conf_joint,'conf_ref':conf_ref,'pred_occ':pred_occ}

    def compute_dist(self, output, labels):
        locs = labels['locs'].numpy().copy()
        locs[locs<-1000] = np.nan
        is_valid_nan = np.any(np.invert(np.isnan(locs)),(-1,-2))
        is_valid_low = np.any(locs>-10000,(-1,-2))
        is_valid = is_valid_low & is_valid_nan
        pp = self.get_joint_pred(output)['ref']
        dd_all = np.linalg.norm(locs[:,np.newaxis,...]-pp[:,:,np.newaxis,...],axis=-1)
        dd = np.nanmean(dd_all,axis=-1)
        mm = np.nanmin(dd,axis=1) # closest prediction to each label
        mean_d = np.mean(mm[is_valid])

        return mean_d


    def match_preds(self,locs,olocs,match_dist_factor):
        # Match predictions with offseted predictions
        # Prefix o mean offset predictions
        # To match the predictions, we first find the distances between predictions. If this distances is smaller than 10% (or so) of the average side size of the predictions bounding-box then we merge them.

        matched = {}
        hsz = self.offset // 2
        conf = self.conf

        # Initialize all the arrays.
        olocs_orig = olocs['ref'] + hsz
        locs_orig = locs['ref']
        valid_locs = ~np.all(np.isnan(locs_orig),axis=(2,3))
        valid_olocs = ~np.all(np.isnan(olocs_orig),axis=(2,3))
        cur_pred = np.ones_like(olocs_orig) * np.nan
        cur_joint_conf = np.ones_like(olocs_orig[..., 0]) * -100
        cur_ref_conf = np.ones_like(olocs_orig[..., 0]) * -100
        cur_occ_pred = np.ones_like(olocs_orig[..., 0]) * np.nan
        dd = olocs_orig[:, :, np.newaxis, ...] - locs_orig[:, np.newaxis, ...]
        dd = np.linalg.norm(dd, axis=-1).mean(-1)
        # dd has offset predictions along axis 1 and normal predictions along axis 2

        # Bounding box sizes to compare the distances between predictions too.
        bb = locs_orig.max(axis=-2) - locs_orig.min(axis=-2)
        bb_sz = (bb[...,0]+bb[...,1])/2 # Ideally should be geometric mean but algebraic is better behaved.
        obb = olocs_orig.max(axis=-2) - olocs_orig.min(axis=-2)
        obb_sz = (obb[...,0]+obb[...,1])/2

        conf_margin = 4
        # Average both predictions if the confidences of the predictions are withing this of each other. Else pick the dominant one.

        # match predictions from offset pred and normal preds
        for b in range(dd.shape[0]):
            # loop over examples
            done_offset = np.zeros(dd.shape[1])
            done_locs = np.zeros(dd.shape[1])
            mpred = []
            for ix in range(dd.shape[1]):

                if not valid_locs[b,ix]: continue
                if np.all(np.isnan(dd[b, :, ix])):
                    # no predictions at all in  offset predictions
                    mpred.append((locs_orig[b,ix],locs['conf_joint'][b,ix],locs['pred_occ'][b,ix]))
                    done_locs[ix] = 1
                    continue

                olocs_ndx = np.nanargmin(dd[b, :, ix])
                # Find the closest one in offset prediction.

                bb_avg = (bb_sz[b,ix]+obb_sz[b,olocs_ndx])/2
                if dd[b, olocs_ndx, ix] < bb_avg*match_dist_factor:

                    # Select the one with higher confidence unless they both are close.
                    if locs['conf_joint'][b, ix] < olocs['conf_joint'][b, olocs_ndx] - conf_margin:
                        cc = olocs_orig[b, olocs_ndx, ...]
                        oo = olocs['pred_occ'][b, olocs_ndx, ...]
                    elif locs['conf_joint'][b, ix] - conf_margin > olocs['conf_joint'][b, olocs_ndx]:
                        cc = locs_orig[b, ix, ...]
                        oo = locs['pred_occ'][b, ix, ...]
                    else:
                        cc = (olocs_orig[b, olocs_ndx, ...] + locs_orig[b, ix, ...]) / 2
                        oo = (olocs['pred_occ'][b, olocs_ndx, ...] + locs['pred_occ'][b, ix, ...]) / 2

                    # code below is for selecting based on ref confidences.
                    # cc = np.ones([conf.n_classes,2])*np.nan
                    # for cls in range(conf.n_classes):
                    #     if olocs['conf_ref'][b,olocs_ndx,cls] > locs['conf_ref'][b,ix,cls]:
                    #         cc[cls,:] = olocs_orig[b,olocs_ndx,cls,:]
                    #     else:
                    #         cc[cls,:] = locs_orig[b,ix,cls,...]

                    done_offset[olocs_ndx] = 1
                    done_locs[ix] = 1
                    mconf = max(olocs['conf_joint'][b, olocs_ndx], locs['conf_joint'][b, ix])
                    # print(f'Matched {ix} with {olocs_ndx}')
                else:
                    cc = locs_orig[b, ix, ...]
                    oo = locs['pred_occ'][b, ix]
                    done_locs[ix] = 1
                    mconf = locs['conf_joint'][b, ix]
                mpred.append((cc, mconf, oo))

            for ix in np.where(done_offset < 0.5)[0]:
                if not valid_olocs[b,ix]:
                    continue
                cc = olocs_orig[b, ix, ...]
                oo = olocs['pred_occ'][b, ix]
                mconf = olocs['conf_joint'][b, ix]
                mpred.append((cc, mconf, oo))

            pconf = np.array([m[1] for m in mpred])
            ord = np.flip(np.argsort(pconf))[:conf.max_n_animals]
            if len(ord) > conf.min_n_animals:
                neg_ndx = np.where(pconf[ord[conf.min_n_animals:]] < 0)[0]
                if neg_ndx.size > 0:
                    ord = ord[:(conf.min_n_animals + neg_ndx[0])]

            bpred = [mpred[ix][0] for ix in ord]
            bpred = np.array(bpred)
            opred = [mpred[ix][2] for ix in ord]
            opred = np.array(opred)
            npred = bpred.shape[0]
            if npred > 0:
                cur_pred[b, :npred, ...] = bpred
                cur_occ_pred[b, :npred, ...] = opred
                cur_joint_conf[b, :npred, ...] = pconf[ord, None]

        matched['ref'] = cur_pred
        return matched, cur_joint_conf, cur_occ_pred

    def set_version(self,model_file):
        # Set the GRONe version.
        # version 1 has k_j = 4
        # version 2 has k_j = 1 and k_r = 3
        # version 3 has k_j = 1 and k_r = 1
        # The Pose_multi_mdn_joint_torch constructor assumes version 3.
        # This method looks for evidence the named model_file is actually an older version, 
        # and if it determines that it is, it sets .version, .k_j, and .k_r appropriately.
        # Also sets .do_dist_pred to False in some circumstances.
        ckpt = torch.load(model_file, map_location=torch.device('cpu'))
        if 'model_state_params' not in ckpt:
            return        
        model_state_params = ckpt['model_state_params']
        if 'module.wts_joint.conv_out.weight' not in model_state_params:
            return
        if 'module.wts_ref.conv_out.weight' not in model_state_params:
            return
        k_j = model_state_params['module.wts_joint.conv_out.weight'].shape[0]
        k_r = model_state_params['module.wts_ref.conv_out.weight'].shape[0]//self.conf.n_classes
        if k_r==3:
            self.version = 2
        elif k_j==4:
            self.version = 1
        self.k_j = k_j
        self.k_r = k_r
        if 'module.dist_pred.conv_out.weight' not in model_state_params:
            self.do_dist_pred = False


    def get_pred_fn_2pass(self, model_file=None,max_n=None,imsz=None):
        if max_n is not None:
            self.conf.max_n_animals = max_n
        if imsz is not None:
            self.conf.imsz = imsz
        model = self.create_model()
        model = torch.nn.DataParallel(model)

        if model_file is None:
            latest_model_file = self.get_latest_model_file()
        else:
            latest_model_file = model_file

        self.restore(latest_model_file,model)
        model.to(self.device)
        model.eval()
        self.model = model
        conf = self.conf
        # conf.batch_size = 1

        # TODO: Change this to multi_match_dist_factor
        match_dist_factor = self.conf.get('multi_match_dist_factor',0.2)

        def pred_fn(ims_in, retrawpred=False):
            locs_sz = (conf.batch_size, conf.n_classes, 2)
            locs_dummy = np.zeros(locs_sz)
            ims_in, _ = PoseTools.preprocess_ims(ims_in,locs_dummy,conf,False,conf.rescale)
            ret_dict = {}
            ret_dict['locs'] = []
            ret_dict['conf'] = []
            ret_dict['occ'] = []
            if retrawpred:
                ret_dict['preds'] = [[],[]]
                ret_dict['raw_locs'] = [[],[]]

            for ndx, ims in enumerate(ims_in):
                # do prediction on half grid cell size offset images. o is for offset
                hsz = self.offset//2
                ims = torch.tensor(ims[None]).to(self.device).permute([0,3,1,2])/255.
                oims = torch.nn.functional.pad(ims, [0, hsz,0, hsz])[:,:, hsz:, hsz:]
                with torch.no_grad():
                    preds = model({'images':ims})
                    opreds = model({'images':oims})
                    locs = self.get_joint_pred(preds)
                    olocs = self.get_joint_pred(opreds)


                matched, cur_joint_conf, cur_occ_pred = self.match_preds(locs,olocs,match_dist_factor)
                ret_dict['locs'].append(matched['ref'][0] * conf.rescale)
                ret_dict['conf'].append(1/(1+np.exp(-cur_joint_conf[0])))
                if self.conf.predict_occluded:
                    ret_dict['occ'].append(cur_occ_pred[0])
                else:
                    ret_dict['occ'].append(np.ones_like(cur_occ_pred[0])*np.nan)

                if retrawpred:
                    ret_dict['preds'][0].append(preds)
                    ret_dict['preds'][1].append(opreds)
                    ret_dict['raw_locs'][0].append(locs)
                    ret_dict['raw_locs'][1].append(olocs)
            ret_dict['locs'] = np.array(ret_dict['locs'] )
            ret_dict['conf'] = np.array(ret_dict['conf'])
            ret_dict['occ'] = np.array(ret_dict['occ'])
            return ret_dict

        def close_fn():
            torch.cuda.empty_cache()

        return pred_fn, close_fn, latest_model_file


    def convert_output(self, preds):
        if not self.conf.use_openvino:
            return preds
        else:
            cc = [torch.tensor(preds[x]) for x in self.model.outputs]
            cc.extend([None,]*(6-len(cc)))
            return cc

    def run_model(self,ims):
        if ims.shape[1] == 1:
            ims = torch.tile(ims,[1,3,1,1])
        if self.conf.use_openvino:
            return self.model(ims)
        else:
            return self.model({'images':ims})

    def combine_flip(self,locs,locs_flip,flip_coords=False):
        conf = self.conf
        flip_matches = conf.flipLandmarkMatches
        out_locs = locs.clone()
        flocs = torch.flip(locs_flip,[-1])
        if flip_coords:
            flocs[:,:,0] = flocs.shape[-1]-flocs[:,:,0]
        for ndx in range(conf.n_classes):
            if str(ndx) in flip_matches:
                jj = flip_matches[str(ndx)]
                out_locs[:,ndx] = (locs[:,ndx] + flocs[:,jj])/2
            else:
                out_locs[:,ndx] = (locs[:,ndx]+flocs[:,ndx])/2
        return out_locs

    def merge_flip(self,locs,flip_locs,x_sz,conf_flip,dpred,dpred_flip):
        conf = self.conf
        match_dist_factor = 0.25 #self.conf.multi_match_dist_factor

        flip_matches = conf.flipLandmarkMatches
        out_locs = locs.copy()
        fl = flip_locs.copy()
        if dpred is not None:
            dpred_fl = dpred_flip.copy()
        for ndx in range(conf.n_classes):
            if str(ndx) in flip_matches:
                jj = flip_matches[str(ndx)]
                fl[:,ndx] = flip_locs[:,jj]
                if dpred is not None:
                    dpred_fl[:,ndx] = dpred_flip[:,jj]
        fl[...,0] = x_sz-fl[...,0]
        v1 = ~np.all(np.isnan(locs[...,0]),axis=-1)
        nv1 = np.sum(v1)
        v2 = ~np.all(np.isnan(fl[...,0]),axis=-1)
        done_count = nv1
        matched = np.zeros(locs.shape[0])
        if dpred is not None:
            dpred_out = dpred.copy()
        else:
            dpred_out = None
        for ndx in np.where(v2)[0]:
            curp = fl[ndx]
            dprev = np.nanmean(np.linalg.norm(locs[v1, ...] - curp[None, ...], axis=-1),axis=-1)
            # Find the animal size as the mean length of the bounding box
            cur_sz = np.mean(np.nanmax(curp,axis=-2) - np.nanmin(curp,axis=-2))
            nms_dist = cur_sz * match_dist_factor
            if np.nanmin(dprev) < nms_dist:
                lndx = np.argmin(dprev)
                out_locs[lndx] = np.nanmean([locs[lndx], curp],axis=0)
                matched[lndx] = 1
                if dpred is not None:
                    dpred_out[lndx] = np.nanmean([dpred[lndx], dpred_fl[ndx]],axis=0)
            elif (done_count < conf.max_n_animals) and (conf_flip[ndx] > 0):
                out_locs[done_count] = curp
                if dpred is not None:
                    dpred_out[done_count] = dpred_fl[ndx]
                done_count += 1
        # to_del = np.where( (matched < 0.5)&v1)[0]
        # out_locs[to_del] = np.nan

        return out_locs,dpred_out


    def get_pred_fn_fast(self, model_file=None,max_n=None,imsz=None,do_split_preproc=False):
        if max_n is not None:
            self.conf.max_n_animals = max_n
        if imsz is not None:
            self.conf.imsz = imsz

        if model_file is None:
            latest_model_file = self.get_latest_model_file()
        else:
            latest_model_file = model_file


        model = self.create_model()
        model = torch.nn.DataParallel(model)


        model,_ = self.restore(latest_model_file,model)
        if not self.conf.use_openvino:
            model.to(self.device)
            model.eval()

        self.model = model
        conf = self.conf
        # conf.batch_size = 1
        match_dist_factor = self.conf.get('multi_match_dist_factor',0.2)

        def preproc_fn(ims_in):
            locs_sz = (conf.batch_size, conf.n_classes, 2)
            locs_dummy = np.zeros(locs_sz)
            ims_in, _ = PoseTools.preprocess_ims(ims_in,locs_dummy,conf,False,conf.rescale)
            if conf.mdn_backbone in ['swin','vit']:
                pad1 = int(np.ceil(conf.imsz[0]/conf.rescale/32))*32 - ims_in.shape[1]
                pad2 = int(np.ceil(conf.imsz[1]/conf.rescale/32))*32 - ims_in.shape[2]
            else:
                # Pad to multiple of 32
                pad1 = int(np.ceil(ims_in.shape[1]/32)*32 - ims_in.shape[1])
                pad2 = int(np.ceil(ims_in.shape[2]/32)*32 - ims_in.shape[2])
            if pad1 > 0 or pad2 > 0:
                ims_in = np.pad(ims_in, [[0,0],[0,pad1],[0,pad2],[0,0]], mode='constant', constant_values=0)
            return ims_in

        def infer_fn(ims_in, retrawpred=False):
            ret_dict = {}
            ret_dict['locs'] = []
            ret_dict['locs_joint'] = []
            ret_dict['conf'] = []
            ret_dict['occ'] = []
            ret_dict['conf_joint'] = []
            if retrawpred:
                ret_dict['preds'] = []
                ret_dict['raw_locs'] = []

            with torch.no_grad():
                for ndx in range(len(ims_in)):
                    # Convert to tensor
                    ims = torch.tensor(ims_in[ndx:ndx+1]).to(self.device).permute([0,3,1,2])/255.
                    preds = self.run_model(ims)
                    preds = self.convert_output(preds) # only does something if using openvino
                    locs = self.get_joint_pred(preds)
                    if self.conf.flip_test:
                        ims_flip = torch.flip(ims,[3])
                        preds_flip = self.run_model(ims_flip)
                        preds_flip = self.convert_output(preds_flip)

                        # pred0 = self.combine_flip(preds[0],preds_flip[0],True)
                        # pred1 = (preds[1]+ torch.flip(preds_flip[1],[-1]))/2
                        # pred2 = self.combine_flip(preds[2],preds_flip[2],True)
                        # comb_preds = (pred0,pred1,pred2) + preds[3:]
                        # locs = self.get_joint_pred(comb_preds)

                        locs_flip = self.get_joint_pred(preds_flip)
                        for ndx in range(locs['ref'].shape[0]):
                            if locs['conf_dist'] is not None:
                                d1 = locs['conf_dist'][ndx]
                                d2 = locs_flip['conf_dist'][ndx]
                            else:
                                d1 = None
                                d2 = None
                            new_locs, new_dpred = self.merge_flip(locs['ref'][ndx],locs_flip['ref'][ndx],ims.shape[-1],locs_flip['conf_joint'][ndx],d1,d2)

                            locs['ref'][ndx] = new_locs
                            if locs['conf_dist'] is not None:
                                locs['conf_dist'][ndx] = new_dpred

                    if locs['conf_dist'] is not None:
                        pp = locs['ref'][0]
                        cur_joint_conf = locs['conf_dist'][0]
                        ss = np.max(pp, axis=-2) - np.min(pp, axis=-2)
                        sz = np.sqrt(np.prod(ss, axis=-1))[..., None]
                        pred_out = np.count_nonzero(cur_joint_conf > sz,axis=1)
                        sel = pred_out>(conf.n_classes/3)
                        locs['ref'][0][sel] = np.nan
                        locs['joint'][0][sel] = np.nan
                        locs['conf_joint'][0][sel] = -100
                        locs['conf_ref'][0][sel] = -100
                        locs['conf_dist'][0][sel] = np.nan
                        locs['pred_occ'][0][sel]  = np.nan

                    ret_dict['locs'].append(locs['ref'][0] * conf.rescale)
                    ret_dict['locs_joint'].append(locs['joint'][0] * conf.rescale)
                    ret_dict['conf_joint'].append(locs['conf_joint'][0])

                    if locs['conf_dist'] is None:
                        conf_ref = locs['conf_ref']
                        pred_conf = conf_ref
                        ret_dict['conf'].append(pred_conf[0])
                    else:
                        # confidence is computed as the ratio of distance uncertainty to the bounding box size
                        cur_joint_conf = locs['conf_dist'][0]
                        ss = np.max(locs['ref'][0],axis=-2) - np.min(locs['ref'][0],axis=-2)
                        sz = np.sqrt(np.prod(ss,axis=-1))[...,None]
                        cur_joint_conf = 1-np.clip(cur_joint_conf/sz/2,0,1)
                        ret_dict['conf'].append(cur_joint_conf) #np.clip(cur_joint_conf, 0, 25))
                    #
                    if self.conf.predict_occluded:
                        ret_dict['occ'].append(locs['pred_occ'][0])
                    else:
                        ret_dict['occ'].append(np.ones_like(locs['ref'][0][..., 0]) * np.nan)

                    if retrawpred:
                        ret_dict['preds'].append(preds)
                        ret_dict['raw_locs'].append(locs)
            ret_dict['locs'] = np.array(ret_dict['locs'])
            ret_dict['locs_joint'] = np.array(ret_dict['locs_joint'])
            ret_dict['conf'] = np.array(ret_dict['conf'])
            ret_dict['occ'] = np.array(ret_dict['occ'])
            ret_dict['conf_joint'] = np.array(ret_dict['conf_joint'])
            return ret_dict

        def pred_fn(ims_in, retrawpred=False):
            return infer_fn(preproc_fn(ims_in), retrawpred=retrawpred)

        def close_fn():
            del self.model
            torch.cuda.empty_cache()

        if do_split_preproc:
            return preproc_fn, infer_fn, close_fn, latest_model_file
        else:
            return pred_fn, close_fn, latest_model_file


    def get_pred_fn(self,model_file,**kwargs):
        if model_file is None:
            latest_model_file = self.get_latest_model_file()
        else:
            latest_model_file = model_file
        self.set_version(latest_model_file)
        return self.get_pred_fn_fast(model_file,**kwargs)
        # return self.get_pred_fn_2pass(model_file,**kwargs)
