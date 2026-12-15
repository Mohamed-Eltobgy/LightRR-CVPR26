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
