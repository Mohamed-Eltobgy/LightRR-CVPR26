from models.arch.lightrr import LightRR


def LightRR_9M():
    """Main model from the paper: 9.50 M params / 9.62 GFLOPs @ 224x224."""
    return LightRR(
        num_dims=[32, 64, 128, 256],
        num_blocks=[2, 3, 3, 4],
        mlp_ratio=2.0,
        pre_num_dims=[64, 128, 256, 512],
        d_state=16,
    )


def LightRR_9M_CBA():
    """LightRR_9M with cross-band channel attention (LL query, LH/HL/HH key/value) in every AFM block."""
    return LightRR(
        num_dims=[32, 64, 128, 256],
        num_blocks=[2, 3, 3, 4],
        mlp_ratio=2.0,
        pre_num_dims=[64, 128, 256, 512],
        d_state=16,
        cross_band=True,
    )


def LightRR_9M_WF():
    """Approach 1: wavelet-first AFM blocks (DWT before projection; only LL is expanded and scanned)."""
    return LightRR(
        num_dims=[32, 64, 128, 256],
        num_blocks=[2, 3, 3, 4],
        mlp_ratio=2.0,
        pre_num_dims=[64, 128, 256, 512],
        d_state=16,
        wavelet_first=True,
    )


def LightRR_9M_NAF():
    """Approach 2: NAFBlocks in the 224/112 stages and one NAFBlock per skip middler; original AFM elsewhere."""
    return LightRR(
        num_dims=[32, 64, 128, 256],
        num_blocks=[2, 3, 3, 4],
        mlp_ratio=2.0,
        pre_num_dims=[64, 128, 256, 512],
        d_state=16,
        hybrid_naf=True,
    )


def LightRR_9M_WF_NAF():
    """Approaches 1 + 2: hybrid NAF stages with wavelet-first AFM blocks in the 56/28 stages."""
    return LightRR(
        num_dims=[32, 64, 128, 256],
        num_blocks=[2, 3, 3, 4],
        mlp_ratio=2.0,
        pre_num_dims=[64, 128, 256, 512],
        d_state=16,
        wavelet_first=True,
        hybrid_naf=True,
    )
