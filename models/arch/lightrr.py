"""LightRR: A Lightweight Network for Single Image Reflection Removal (CVPR 2026).

U-Net of Asymmetric Frequency Mamba (AFM) blocks, with wavelet-based
downsampling (WDD) and upsampling (WSU).

  9.50 M params, 9.62 GFLOPs @ 224x224
"""

import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
from functools import partial
from typing import Callable
from timm.models.layers import DropPath
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from einops import repeat
from models.arch.torch_wavelets import DWT_2D, IDWT_2D

dwt = DWT_2D('haar')
if torch.cuda.is_available():
    dwt = dwt.cuda()
idwt = IDWT_2D('haar')
if torch.cuda.is_available():
    idwt = idwt.cuda()
NEG_INF = -1000000


class CrossBandChannelAttention(nn.Module):
    """Restormer-style (MDTA) channel cross-attention between DWT bands.

    Query: the LL band after the selective scan. Keys/values: the LH/HL/HH
    bands. Attention is computed over channels (C/heads x C/heads per head),
    so its cost grows linearly with the number of pixels. The result is added
    to LL through a zero-initialised per-channel scale, so every block starts
    out behaving like the baseline AFM block.
    """
    def __init__(self, channels, num_heads=1, bias=False):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        self.q_dwconv = nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                                  groups=channels, bias=bias)
        # Grouped 1x1: each channel's LH/HL/HH responses -> one key and one value.
        self.kv = nn.Conv2d(channels * 3, channels * 2, kernel_size=1,
                            groups=channels, bias=bias)
        self.kv_dwconv = nn.Conv2d(channels * 2, channels * 2, kernel_size=3, padding=1,
                                   groups=channels * 2, bias=bias)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, ll, lh, hl, hh):
        b, c, h, w = ll.shape
        q = self.q_dwconv(ll)

        # Interleave per channel ([lh_0, hl_0, hh_0, lh_1, ...]) for the grouped conv;
        # output channels come out as [k_0, v_0, k_1, v_1, ...].
        hf = torch.stack([lh, hl, hh], dim=2).reshape(b, c * 3, h, w)
        kv = self.kv_dwconv(self.kv(hf)).reshape(b, c, 2, h, w)
        k, v = kv[:, :, 0], kv[:, :, 1]

        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = torch.softmax(q @ k.transpose(-2, -1) * self.temperature, dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return ll + self.gamma * out

class AFM_LowFrequencySSM(nn.Module):
    """Paper: low-frequency Mamba/SSM branch inside the AFM block.

    The DWT high-frequency bands bypass the selective scan and are restored
    with IDWT; only the LL component is modeled by the four-direction SSM.
    """
    def __init__(
            self,
            d_model,    # #token维度
            d_state=16,
            d_conv=3,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            cross_band=False,
            wavelet_first=False,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.wavelet_first = wavelet_first
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        
        # 小波操作
        self.dwt = DWT_2D(wave='haar')
        self.idwt = IDWT_2D(wave='haar')
        # dwt后 所以要 * 4
        self.d_state = d_state
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.DWT_d_inner = self.d_inner
        # Wavelet-first: the depthwise conv only sees the expanded LL band.
        self.dwt_dwconv_dim = self.d_inner if wavelet_first else self.d_inner * 4
        
        self.DWConv2d = nn.Conv2d(
            in_channels=self.dwt_dwconv_dim,
            out_channels=self.dwt_dwconv_dim,
            groups=self.dwt_dwconv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.DWT_d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.DWT_d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.DWT_d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.DWT_d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.DWT_d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.DWT_d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.DWT_d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.DWT_d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.DWT_d_inner, copies=4, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.DWT_d_inner, copies=4, merge=True)  # (K=4, D, N)

        self.selective_scan = selective_scan_fn

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

        if wavelet_first:
            # High-frequency bands stay at width d_model: depthwise 3x3, then one
            # d_model -> d_model projection shared by LH/HL/HH.
            self.hf_dwconv = nn.Conv2d(
                3 * self.d_model, 3 * self.d_model, kernel_size=d_conv,
                padding=(d_conv - 1) // 2, groups=3 * self.d_model, bias=conv_bias,
                **factory_kwargs)
            self.hf_proj = nn.Conv2d(self.d_model, self.d_model, kernel_size=1,
                                     bias=bias, **factory_kwargs)

        # Optional LL-query / high-frequency key-value channel attention.
        # Wavelet-first applies it after the LL output projection (width d_model).
        self.cross_band_attn = None
        if cross_band:
            cba_dim = self.d_model if wavelet_first else self.d_inner
            self.cross_band_attn = CrossBandChannelAttention(
                cba_dim, num_heads=max(1, cba_dim // 64))

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)   # 正向的展开，然后transpose是转置之后展开，然后stack到一起
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) # (1, 4, 192, 3136)  filp继续反转，然后和原来的cat到一起。这样就实现了四个方向的特征，最后就可以一起扫描

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L) # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L) # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1) # (k * d)
        out_y = self.selective_scan(
            xs, dts,    # torch.Size([1, 8192, 196]), torch.Size([1, 8192, 196])
            As, Bs, Cs, Ds, z=None, # torch.Size([8192, 4]), torch.Size([1, 4, 4, 196]), torch.Size([1, 4, 4, 196]), torch.Size([2048])
            delta_bias=dt_projs_bias,   # torch.Size([8192])
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L) # L=196
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward_wavelet_first(self, x: torch.Tensor):
        """DWT first, then expand/scan/gate/project only the LL band at half resolution."""
        B, H, W, C = x.shape
        h, w = H // 2, W // 2

        coeffs = self.dwt(x.permute(0, 3, 1, 2).contiguous())  # [B, 4C, h, w]: LL, LH, HL, HH
        x_ll, x_hf = coeffs[:, :C], coeffs[:, C:]

        # Low frequency: projection -> DWConv -> 4-direction SSM -> gate -> projection.
        xz = self.in_proj(x_ll.permute(0, 2, 3, 1).contiguous())
        x_ll, z = xz.chunk(2, dim=-1)
        x_ll = self.act(self.DWConv2d(x_ll.permute(0, 3, 1, 2).contiguous()))
        y1_ll, y2_ll, y3_ll, y4_ll = self.forward_core(x_ll)
        y_ll = (y1_ll + y2_ll + y3_ll + y4_ll).view(B, -1, h, w)
        y_ll = self.out_norm(y_ll.permute(0, 2, 3, 1).contiguous()) * F.silu(z)
        y_ll = self.out_proj(y_ll).permute(0, 3, 1, 2).contiguous()  # [B, C, h, w]

        # High frequency: depthwise conv + shared channel mixing, no expansion.
        x_hf = self.act(self.hf_dwconv(x_hf))
        x_hf = self.hf_proj(x_hf.view(B * 3, C, h, w)).view(B, 3 * C, h, w)

        if self.cross_band_attn is not None:
            y_ll = self.cross_band_attn(y_ll, *torch.split(x_hf, C, dim=1))

        out = self.idwt(torch.cat([y_ll, x_hf], dim=1)).permute(0, 2, 3, 1).contiguous()
        if self.dropout is not None:
            out = self.dropout(out)
        return out

    def forward(self, x: torch.Tensor, **kwargs):
        if self.wavelet_first:
            return self.forward_wavelet_first(x)

        B, H, W, C = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        B, H, W, C2 = x.shape

        x = x.permute(0, 3, 1, 2).contiguous()
        # DWT2D
        x = self.dwt(x)    # 
        x = self.act(self.DWConv2d(x))    # DWConv
        x_ll, x_lh, x_hl, x_hh = torch.split(x, x.shape[1] // 4, dim=1)
        y1_ll, y2_ll, y3_ll, y4_ll = self.forward_core(x_ll)
        assert y1_ll.dtype == torch.float32
        y_ll = y1_ll + y2_ll + y3_ll + y4_ll
        # 将y_ll从(B, C, L)重塑为(B, C, H, W)以匹配其他高频部分的维度
        y_ll = y_ll.view(B, -1, H // 2, W // 2)
        if self.cross_band_attn is not None:
            y_ll = self.cross_band_attn(y_ll, x_lh, x_hl, x_hh)
        
        # iDWT2D
        y = self.idwt(torch.cat([y_ll, x_lh, x_hl, x_hh], dim=1))
        yb, yc, yh, yw = y.shape
        assert yb == B
        assert yc == C2
        assert yh == H
        assert yw == W
        
        y = y.permute(0, 2, 3, 1).contiguous().view(B, H, W, -1)
        
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out
    

class AFMBlock(nn.Module):
    """Paper: Asymmetric Frequency Mamba (AFM) block."""
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            expand: float = 2.,
            is_light_sr: bool = False,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        # AFM's asymmetric frequency state-space operator.
        self.self_attention = AFM_LowFrequencySSM(
            d_model=hidden_dim, d_state=d_state, expand=expand,
            dropout=attn_drop_rate, **kwargs)
        # self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state,expand=expand,dropout=attn_drop_rate, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.skip_scale= nn.Parameter(torch.ones(hidden_dim))
        
    def forward(self, input):
        # x [B,C,H,W]
        B, C, H, W = input.shape
        input = input.permute(0, 2, 3, 1).contiguous()  # [B,H,W,C]
        x = self.ln_1(input)
        x = input * self.skip_scale + self.drop_path(self.self_attention(x))
        x = x.permute(0, 3, 1, 2).contiguous()
        return x

class AFMStage(nn.Module):
    """ The Basic MambaIR Layer in one Residual State Space Group
    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """
    def __init__(self,
                 dim,
                 num_blocks,
                 drop_path=0.,
                 d_state=16,
                 mlp_ratio=2.,
                 use_checkpoint=False,
                 cross_band=False,
                 wavelet_first=False):

        super().__init__()
        self.dim = dim
        self.num_blocks = num_blocks
        self.mlp_ratio=mlp_ratio
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(AFMBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=nn.LayerNorm,
                attn_drop_rate=0,
                d_state=d_state,
                expand=self.mlp_ratio,
                cross_band=cross_band,
                wavelet_first=wavelet_first))

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        return x


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of a [B, C, H, W] tensor."""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """NAFNet block (Chen et al., ECCV 2022): gated depthwise conv + simplified channel attention + gated FFN.

    beta/gamma start at zero, so each block starts as an identity mapping.
    """
    def __init__(self, c, dw_expand=2, ffn_expand=2):
        super().__init__()
        dw_channel = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw_channel, kernel_size=1)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, kernel_size=3, padding=1, groups=dw_channel)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, kernel_size=1)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, kernel_size=1),
        )
        self.sg = SimpleGate()

        ffn_channel = ffn_expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, kernel_size=1)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, kernel_size=1)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta

        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class NAFStage(nn.Module):
    """Stack of NAFBlocks; drop-in replacement for an AFMStage (same [B, C, H, W] in/out)."""
    def __init__(self, dim, num_blocks):
        super().__init__()
        self.blocks = nn.ModuleList([NAFBlock(dim) for _ in range(num_blocks)])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x
       
##########################################################################
## Resizing modules
class WDD(nn.Module):
    """Paper: Wavelet Decomposition Downsampling (WDD)."""
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        C = x.shape[1]
        coeffs1 = dwt(x)
        ll_1 = coeffs1[:, :C, :, :]
        hf_1 = coeffs1[:, C:, :, :] 
        return self.body(ll_1), ll_1, hf_1
        # return ll_1, hf_1

class WSU(nn.Module):
    """Paper: Wavelet Synthesis Upsampling (WSU)."""
    def __init__(self, n_feat):
        super().__init__()
        self.reduce = nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False)
        # self.body = nn.Conv2d(n_feat, n_feat, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self,y_l, x_l, x_h):
        ll = self.reduce(torch.cat([y_l, x_l], dim=1))
        x = idwt(torch.cat([ll, x_h], dim=1))
        return x

class CrossChannelAtt(nn.Module):
    def __init__(self, channels, num_heads):
        super(CrossChannelAtt, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        self.q = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.q_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)

        self.kv = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False)
        self.kv_conv = nn.Conv2d(channels * 2, channels * 2, kernel_size=3, padding=1, groups=channels * 2, bias=False)

        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, q, kv):
        b, c, h, w = q.shape
        q = self.q_conv(self.q(q))
        k, v = self.kv_conv(self.kv(kv)).chunk(2, dim=1)

        q = q.reshape(b, self.num_heads, -1, h * w)
        k = k.reshape(b, self.num_heads, -1, h * w)
        v = v.reshape(b, self.num_heads, -1, h * w)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)

        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1).contiguous()) * self.temperature, dim=-1)
        out = self.project_out(torch.matmul(attn, v).reshape(b, -1, h, w))
        return out

class CrossScaleFusion(nn.Module):
    """Paper: cross-scale fusion/attention between decoder and LL features."""
    def __init__(self, dim, num_blocks, num_heads=8, drop_path=0., mlp_ratio=2., use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(CrossChannelAtt(dim, num_heads=num_heads))
        
        self.alpha = nn.Parameter(torch.ones(num_blocks))
        self.beta = nn.Parameter(torch.zeros(num_blocks))

    def forward(self, q, kv):
        for i, blk in enumerate(self.blocks):
            if self.use_checkpoint:
                kv = torch.utils.checkpoint.checkpoint(blk, q, kv) + kv*self.alpha[i] + q*self.beta[i]
            else:
                kv = blk(q, kv) + kv*self.alpha[i] + q*self.beta[i]
        return kv



class LightRR(nn.Module):
    def __init__(self, 
                 inp_chs=3, 
                 out_chs=3, 
                 num_dims=[32, 64, 128, 256], 
                 num_blocks=[2, 3, 3, 4], 
                 mlp_ratio=2.0,
                 pre_num_dims=[64, 128, 256, 512], 
                 d_state=16,
                 bias=False,
                 drop_path_rate=0.0,
                 cross_band=False,
                 wavelet_first=False,
                 hybrid_naf=False,):
        super().__init__()
        
        self.embeddings = nn.ModuleList([
            nn.Conv2d(pre_num_dims[0], num_dims[0], kernel_size=3, padding=1, bias=bias),
            nn.Conv2d(pre_num_dims[1], num_dims[1], kernel_size=3, padding=1, bias=bias),
            nn.Conv2d(pre_num_dims[2], num_dims[2], kernel_size=3, padding=1, bias=bias),
            nn.Conv2d(pre_num_dims[3], num_dims[3], kernel_size=3, padding=1, bias=bias),
        ])
        self.img_tokenizer = nn.Conv2d(inp_chs, num_dims[0], kernel_size=3, padding=1, bias=bias)
        # Drop Path Rate参数设置：从0线性增长到drop_path_rate
        # 为每个block分配不同的drop path rate，前面的block使用较小的drop rate，后面的block使用较大的drop rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_blocks))]
        dps = [dpr[sum(num_blocks[:i]):sum(num_blocks[:i + 1])] for i in range(len(num_blocks))]

        def stage(dim, depth, drop_path, local=False):
            # hybrid_naf: high-resolution ("local") stages use NAFBlocks instead of AFM blocks.
            if hybrid_naf and local:
                return NAFStage(dim, depth)
            return AFMStage(dim, depth, drop_path=drop_path, d_state=d_state, mlp_ratio=mlp_ratio,
                            cross_band=cross_band, wavelet_first=wavelet_first)

        self.encoders = nn.ModuleList([
            stage(num_dims[0], num_blocks[0], dps[0], local=True),   # 224x224
            stage(num_dims[1], num_blocks[1], dps[1], local=True),   # 112x112
            stage(num_dims[2], num_blocks[2], dps[2]),               # 56x56
            stage(num_dims[3], num_blocks[3], dps[3]),               # 28x28
            ])

        # Skip-path refinement of the LL features before CrossScaleFusion.
        # hybrid_naf: one NAFBlock per scale instead of a full AFM stage.
        middler_depths = [1, 1, 1] if hybrid_naf else [num_blocks[2], num_blocks[1], num_blocks[0]]
        self.middlers = nn.ModuleList([
            # Paper ablation/alternative: no extra bottleneck AFM stage.
            #            drop_path=dpr[sum(num_blocks[:3]):sum(num_blocks[:4])],
            #            d_state=d_state, mlp_ratio=mlp_ratio),
            stage(num_dims[2], middler_depths[0], dps[2], local=True),  # 28x28
            stage(num_dims[1], middler_depths[1], dps[1], local=True),  # 56x56
            stage(num_dims[0], middler_depths[2], dps[0], local=True),  # 112x112
            ])
        
        self.ups = nn.ModuleList([WSU(num_ch) for num_ch in num_dims[1:][::-1]])
        self.reduces = nn.ModuleList([nn.Conv2d(num_dims[i], num_dims[i - 1], kernel_size=1, bias=bias)
                                      for i in reversed(range(1, len(num_dims)))])
        self.downs = nn.ModuleList([WDD(num_ch) for num_ch in num_dims[:-1]])

        self.restormer_attentions = nn.ModuleList([
            CrossScaleFusion(num_dims[2], 1, num_heads=4),
            CrossScaleFusion(num_dims[1], 1, num_heads=2),
            CrossScaleFusion(num_dims[0], 1, num_heads=1),
        ])

        self.decoders = nn.ModuleList([
            stage(num_dims[3], num_blocks[3], dps[3]),               # 28x28
            stage(num_dims[2], num_blocks[2], dps[2]),               # 56x56
            stage(num_dims[1], num_blocks[1], dps[1], local=True),   # 112x112
            # Unused in decode_from_features. Restore for checkpoints with decoders.3.* keys.
            # AFMStage(num_dims[0]*2, num_blocks[0],
            #            drop_path=dpr[sum(num_blocks[:0]):sum(num_blocks[:1])],
            #            d_state=d_state, mlp_ratio=mlp_ratio, cross_band=cross_band),
            ])
                
        self.output_t_s = nn.ModuleList([
            nn.Conv2d(num_dims[3], out_chs, kernel_size=3, padding=1, bias=bias),
            nn.Conv2d(num_dims[2], out_chs, kernel_size=3, padding=1, bias=bias),
            nn.Conv2d(num_dims[1], out_chs, kernel_size=3, padding=1, bias=bias),
            nn.Conv2d(num_dims[0] * 2, out_chs, kernel_size=3, padding=1, bias=bias),
            ])
    
    def forward_encoder(self, x_embedding):
        x = x_embedding
        encoder_feats = []
        HF_feats = []
        LL_feats = []

        for i in range(len(self.encoders)):
            x = self.encoders[i](x)
            encoder_feats.append(x)
            if i < len(self.encoders) - 1:
                x, ll, hf = self.downs[i](x)
                HF_feats.append(hf)
                LL_feats.append(ll)
        return encoder_feats[::-1], HF_feats[::-1], LL_feats[::-1]

    def encode_student(self, inp_img):
        """Deployment-time encoder path."""
        return self.forward_encoder(self.img_tokenizer(inp_img))

    def forward_vgg(self, feats_x=None):
        if feats_x is None:
            feats_x = [
                torch.ones(1, 64, 224, 224).cuda(),
                torch.ones(1, 128, 112, 112).cuda(),
                torch.ones(1, 256, 56, 56).cuda(),
                torch.ones(1, 512, 28, 28).cuda(),
            ]

        encoder_feats = []
        HF_feats = []
        LL_feats = []

        for i in range(len(self.encoders)):
            x = self.embeddings[i](feats_x[i])
            encoder_feats.append(x)
            if i < len(self.encoders) - 1:
                x, ll, hf = self.downs[i](x)
                HF_feats.append(hf)
                LL_feats.append(ll)
        return encoder_feats[::-1], HF_feats[::-1], LL_feats[::-1]
    
    def forward_swin(self, feats_x=None):
        if feats_x is None:
            assert False, "feats_x is None"
            feats_x = [
                torch.ones(1, 32, 224, 224).cuda(),
                torch.ones(1, 64, 112, 112).cuda(),
                torch.ones(1, 128, 56, 56).cuda(),
                torch.ones(1, 256, 28, 28).cuda(),
            ]

        encoder_feats = []
        HF_feats = []
        LL_feats = []

        for i in range(len(self.encoders)):
            x = feats_x[i]
            encoder_feats.append(x)
            if i < len(self.encoders) - 1:
                x, ll, hf = self.downs[i](x)
                HF_feats.append(hf)
                LL_feats.append(ll)
        return encoder_feats[::-1], HF_feats[::-1], LL_feats[::-1]

    def encode_teacher(self, vgg_features):
        """Map selected VGG features to the LightRR encoder feature spaces."""
        return self.forward_vgg(vgg_features)

    def forward(self, inp_img, isVgg='None', feats_x=None):
        if isVgg.lower() == 'vgg':
            features = self.encode_teacher(feats_x)
        elif isVgg.lower() == 'swin':
            features = self.forward_swin(feats_x)
        else:
            features = self.encode_student(inp_img)
        return self.decode_from_features(features, inp_img)

    def decode_from_features(self, features, inp_img):
        encoder_feats, HF_feats, LL_feats = features
        
        output_ts = []
        
        y = self.decoders[0](encoder_feats[0])  # 28
        output_ts.append(self.output_t_s[0](y)) # 28
        y = self.reduces[0](y)
        att_out = self.restormer_attentions[0](y, self.middlers[0](LL_feats[0]))   # 28
        x = self.ups[0](y, att_out, HF_feats[0])
        
        y = self.decoders[1](x)
        output_ts.append(self.output_t_s[1](y))
        y = self.reduces[1](y)
        att_out = self.restormer_attentions[1](y, self.middlers[1](LL_feats[1]))   # 56
        x = self.ups[1](y, att_out, HF_feats[1])

        y = self.decoders[2](x)
        output_ts.append(self.output_t_s[2](y))
        y = self.reduces[2](y)
        att_out = self.restormer_attentions[2](y, self.middlers[2](LL_feats[2]))   # 112
        x = self.ups[2](y, att_out, HF_feats[2])
        
        x = torch.cat([x, encoder_feats[-1]], dim=1)
        # x = self.decoders[3](x)
        output_ts.append(self.output_t_s[3](x)+inp_img)
        return output_ts, encoder_feats
