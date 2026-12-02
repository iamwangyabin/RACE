"""Vision Transformer (ViT) in PyTorch
A PyTorch implement of Vision Transformers as described in:
'An Image Is Worth 16 x 16 Words: Transformers for Image Recognition at Scale'
    - https://arxiv.org/abs/2010.11929
`How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers`
    - https://arxiv.org/abs/2106.10270
The official jax code is released and available at https://github.com/google-research/vision_transformer
Acknowledgments:
* The paper authors for releasing code and weights, thanks!
* I fixed my class token impl based on Phil Wang's https://github.com/lucidrains/vit-pytorch ... check it out
for some einops/einsum fun
* Simple transformer style inspired by Andrej Karpathy's https://github.com/karpathy/minGPT
* Bert reference code checks against Huggingface Transformers and Tensorflow Bert
Hacked together by / Copyright 2020, Ross Wightman
# ------------------------------------------
# Modification:
# Earlier continual-learning modifications
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------
"""

import logging
import math
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.layers import Mlp, PatchEmbed, trunc_normal_
    from timm.models import named_apply
    from timm.models._hub import download_cached_file
except ImportError:  # timm 0.6
    from timm.models.helpers import named_apply
    from timm.models.hub import download_cached_file
    from timm.models.layers import Mlp, PatchEmbed, trunc_normal_


_logger = logging.getLogger(__name__)
WEIGHTS_URL = "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz"


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = (
            self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """ViT with the parameter names used by the published RACE checkpoints."""

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        num_classes=2,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
    ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.patch_embed.num_patches + 1, embed_dim) * 0.02
        )
        self.blocks = nn.Sequential(
            *(Block(embed_dim, num_heads, mlp_ratio, norm_layer) for _ in range(depth))
        )
        self.norm = norm_layer(embed_dim)
        self.fc = nn.Linear(embed_dim, num_classes)

        trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        named_apply(init_weights_vit_timm, self)

    def tokens(self, images):
        patches = self.patch_embed(images)
        tokens = torch.cat((self.cls_token.expand(patches.size(0), -1, -1), patches), dim=1)
        return tokens + self.pos_embed[:, : tokens.size(1)]

    def forward(self, images):
        return self.fc(self.norm(self.blocks(self.tokens(images)))[:, 0])


def init_weights_vit_timm(module: nn.Module, name: str = ""):
    """ViT weight initialization, original timm impl (for reproducibility)"""
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, "init_weights"):
        module.init_weights()


@torch.no_grad()
def _load_weights(model: VisionTransformer, checkpoint_path: str, prefix: str = ""):
    """Load weights from .npz checkpoints for official Google Brain Flax implementation"""
    import numpy as np

    def _n2p(w, t=True):
        if w.ndim == 4 and w.shape[0] == w.shape[1] == w.shape[2] == 1:
            w = w.flatten()
        if t:
            if w.ndim == 4:
                w = w.transpose([3, 2, 0, 1])
            elif w.ndim == 3:
                w = w.transpose([2, 0, 1])
            elif w.ndim == 2:
                w = w.transpose([1, 0])
        return torch.from_numpy(w)

    with np.load(checkpoint_path) as w:
        if not prefix and "opt/target/embedding/kernel" in w:
            prefix = "opt/target/"

        embed_conv_w = _n2p(w[f"{prefix}embedding/kernel"])
        model.patch_embed.proj.weight.copy_(embed_conv_w)
        model.patch_embed.proj.bias.copy_(_n2p(w[f"{prefix}embedding/bias"]))
        model.cls_token.copy_(_n2p(w[f"{prefix}cls"], t=False))
        pos_embed_w = _n2p(w[f"{prefix}Transformer/posembed_input/pos_embedding"], t=False)
        if pos_embed_w.shape != model.pos_embed.shape:
            pos_embed_w = resize_pos_embed(  # resize pos embedding when different size from pretrained weights
                pos_embed_w,
                model.pos_embed,
                getattr(model, "num_prefix_tokens", 1),
                model.patch_embed.grid_size,
            )
        model.pos_embed.copy_(pos_embed_w)
        model.norm.weight.copy_(_n2p(w[f"{prefix}Transformer/encoder_norm/scale"]))
        model.norm.bias.copy_(_n2p(w[f"{prefix}Transformer/encoder_norm/bias"]))
        if (
            isinstance(model.fc, nn.Linear)
            and model.fc.bias.shape[0] == w[f"{prefix}head/bias"].shape[-1]
        ):
            model.fc.weight.copy_(_n2p(w[f"{prefix}head/kernel"]))
            model.fc.bias.copy_(_n2p(w[f"{prefix}head/bias"]))
        for i, block in enumerate(model.blocks.children()):
            block_prefix = f"{prefix}Transformer/encoderblock_{i}/"
            mha_prefix = block_prefix + "MultiHeadDotProductAttention_1/"
            block.norm1.weight.copy_(_n2p(w[f"{block_prefix}LayerNorm_0/scale"]))
            block.norm1.bias.copy_(_n2p(w[f"{block_prefix}LayerNorm_0/bias"]))
            block.attn.qkv.weight.copy_(
                torch.cat(
                    [
                        _n2p(w[f"{mha_prefix}{n}/kernel"], t=False).flatten(1).T
                        for n in ("query", "key", "value")
                    ]
                )
            )
            block.attn.qkv.bias.copy_(
                torch.cat(
                    [
                        _n2p(w[f"{mha_prefix}{n}/bias"], t=False).reshape(-1)
                        for n in ("query", "key", "value")
                    ]
                )
            )
            block.attn.proj.weight.copy_(_n2p(w[f"{mha_prefix}out/kernel"]).flatten(1))
            block.attn.proj.bias.copy_(_n2p(w[f"{mha_prefix}out/bias"]))
            for r in range(2):
                getattr(block.mlp, f"fc{r + 1}").weight.copy_(
                    _n2p(w[f"{block_prefix}MlpBlock_3/Dense_{r}/kernel"])
                )
                getattr(block.mlp, f"fc{r + 1}").bias.copy_(
                    _n2p(w[f"{block_prefix}MlpBlock_3/Dense_{r}/bias"])
                )
            block.norm2.weight.copy_(_n2p(w[f"{block_prefix}LayerNorm_2/scale"]))
            block.norm2.bias.copy_(_n2p(w[f"{block_prefix}LayerNorm_2/bias"]))


def resize_pos_embed(posemb, posemb_new, num_prefix_tokens=1, gs_new=()):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    _logger.info("Resized position embedding: %s to %s", posemb.shape, posemb_new.shape)
    posemb_prefix = posemb[:, :num_prefix_tokens]
    posemb_grid = posemb[0, num_prefix_tokens:]
    gs_old = int(math.sqrt(len(posemb_grid)))
    if not len(gs_new):
        gs_new = [math.isqrt(posemb_new.shape[1] - num_prefix_tokens)] * 2
    assert len(gs_new) >= 2
    _logger.info("Position embedding grid-size from %s to %s", [gs_old, gs_old], gs_new)
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=gs_new, mode="bicubic", align_corners=False)
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_new[0] * gs_new[1], -1)
    posemb = torch.cat([posemb_prefix, posemb_grid], dim=1)
    return posemb


def vit_base_patch16_224(pretrained=True, num_classes=2):
    model = VisionTransformer(num_classes=num_classes)
    if pretrained:
        candidates = (
            Path("checkpoints/ViT-B_16.npz"),
            Path.home() / ".cache/torch/hub/checkpoints/ViT-B_16.npz",
        )
        weights = next((path for path in candidates if path.is_file()), None)
        if weights is None:
            weights = download_cached_file(WEIGHTS_URL)
        _load_weights(model, weights)
    return model
