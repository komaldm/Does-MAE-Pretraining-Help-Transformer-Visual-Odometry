
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tsformer_model import VisionTransformer

SIZES = {"tiny": (192, 3), "small": (384, 6), "base": (768, 12)}   # embed dim, heads (depth 12)
DEIT_URLS = {
    "tiny": "https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth",
    "small": "https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth",
    "base": "https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth",
}
VARIANTS = ("scratch", "deit", "imagenet_mae", "kitti_mae")
NEW_PARAMS = ("temporal_attn", "temporal_norm1", "temporal_fc", "time_embed", "head")


def build_tsformer(size="base", img_size=(192, 640), patch_size=16, num_frames=2,
                   attn_drop=0.1, drop_path=0.1):
    dim, heads = SIZES[size]
    return VisionTransformer(img_size=tuple(img_size), num_classes=6 * (num_frames - 1),
                             patch_size=patch_size, embed_dim=dim, depth=12, num_heads=heads,
                             mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                             drop_rate=0., attn_drop_rate=attn_drop, drop_path_rate=drop_path,
                             num_frames=num_frames, attention_type="divided_space_time")


def _sincos_1d(dim, pos):
    omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2.0))
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_2d(dim, grid_h, grid_w):
    """(1, 1 + grid_h*grid_w, dim) fixed MAE position embedding, zero vector for the CLS slot."""
    xs, ys = np.meshgrid(np.arange(grid_w, dtype=np.float64), np.arange(grid_h, dtype=np.float64))
    emb = np.concatenate([_sincos_1d(dim // 2, xs), _sincos_1d(dim // 2, ys)], axis=1)
    emb = np.concatenate([np.zeros([1, dim]), emb], axis=0)
    return torch.from_numpy(emb).float().unsqueeze(0)


def resize_pos_embed_2d(pos, grid_h, grid_w):
    """Learned (1, 1 + g*g, D) position embedding -> (1, 1 + grid_h*grid_w, D), 2-D bicubic."""
    cls, grid = pos[:, :1], pos[:, 1:]
    g = int(round(grid.shape[1] ** 0.5))
    grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(grid_h, grid_w), mode="bicubic", align_corners=False)
    return torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)], dim=1)


def read_checkpoint(path_or_url):
    if str(path_or_url).startswith("http"):
        ckpt = torch.hub.load_state_dict_from_url(path_or_url, map_location="cpu")
    else:
        # Meta checkpoints store an argparse Namespace, so weights_only=True cannot open them.
        ckpt = torch.load(path_or_url, map_location="cpu", weights_only=False)
    meta = {}
    if isinstance(ckpt, dict) and "encoder" in ckpt:          # our mae_encoder_best.pth
        sd, meta = ckpt["encoder"], ckpt.get("config", {})
    elif isinstance(ckpt, dict) and "model" in ckpt:          # Meta MAE / DeiT
        sd = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    return sd, meta


def load_encoder(model, sd, pos_mode):
    """Copy a plain ViT encoder state dict into TSformer-VO. Returns the set of loaded keys."""
    grid_h, grid_w = model.patch_embed.img_size[0] // model.patch_embed.patch_size[0], \
        model.patch_embed.img_size[1] // model.patch_embed.patch_size[1]
    dim = model.embed_dim
    enc = {k: v for k, v in sd.items()
           if k.startswith(("patch_embed.", "blocks.", "norm.")) or k in ("cls_token", "pos_embed")}
    if not any(k.startswith("blocks.") for k in enc):
        raise ValueError("checkpoint holds no ViT encoder blocks (keys like blocks.0.attn.qkv.weight)")

    if pos_mode == "sincos":
        enc["pos_embed"] = sincos_2d(dim, grid_h, grid_w)
    elif "pos_embed" in enc:
        enc["pos_embed"] = resize_pos_embed_2d(enc["pos_embed"].float(), grid_h, grid_w)
    for k in list(enc):
        if k.startswith("blocks.") and ".attn." in k:
            enc[k.replace(".attn.", ".temporal_attn.")] = enc[k].clone()
        if k.startswith("blocks.") and ".norm1." in k:
            enc[k.replace(".norm1.", ".temporal_norm1.")] = enc[k].clone()

    target = model.state_dict()
    unknown = sorted(k for k in enc if k not in target)
    wrong = sorted(f"{k}: {tuple(enc[k].shape)} vs {tuple(target[k].shape)}"
                   for k in enc if k in target and enc[k].shape != target[k].shape)
    if unknown or wrong:
        raise ValueError(f"checkpoint does not match the model (model size?)\n"
                         f"  unknown keys: {unknown[:6]}\n  shape mismatch: {wrong[:6]}")
    missing, _ = model.load_state_dict(enc, strict=False)
    not_new = [k for k in missing if not any(n in k for n in NEW_PARAMS)]
    if not_new:
        raise ValueError(f"encoder weights missing from checkpoint: {not_new[:6]}")
    for blk in model.blocks:
        nn.init.zeros_(blk.temporal_fc.weight)
        nn.init.zeros_(blk.temporal_fc.bias)
    return {k for k in enc if not any(n in k for n in NEW_PARAMS)}


def build_vo_model(variant, size="base", img_size=(192, 640), patch_size=16, num_frames=2,
                   init_path=None, attn_drop=0.1, drop_path=0.1, verbose=True, matched_init=False):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    model = build_tsformer(size, img_size, patch_size, num_frames, attn_drop, drop_path)
    if variant == "scratch":
        if matched_init:
            gh = model.patch_embed.img_size[0] // model.patch_embed.patch_size[0]
            gw = model.patch_embed.img_size[1] // model.patch_embed.patch_size[1]
            with torch.no_grad():
                model.pos_embed.copy_(sincos_2d(model.embed_dim, gh, gw))
            model.pos_embed.requires_grad_(False)
            for blk in model.blocks:
                nn.init.zeros_(blk.temporal_fc.weight)
                nn.init.zeros_(blk.temporal_fc.bias)
        if verbose:
            print("[init] scratch: random encoder weights" + (" | fixed sin-cos positions and zero temporal_fc, "
                  "as in the MAE variant" if matched_init else " | repo default initialization"))
        return model, set()

    if variant == "deit":
        sd, meta = read_checkpoint(init_path or DEIT_URLS[size])
        loaded = load_encoder(model, sd, pos_mode="resize")
    else:
        if not init_path:
            raise ValueError(f"--init_path is required for variant {variant}")
        sd, meta = read_checkpoint(init_path)
        if meta.get("size") and meta["size"] != size:
            raise ValueError(f"{init_path} holds a ViT-{meta['size']} encoder, model size is {size}")
        loaded = load_encoder(model, sd, pos_mode="sincos")
        model.pos_embed.requires_grad_(False)       # fixed sin-cos, as during MAE pretraining
    if verbose:
        n = sum(model.state_dict()[k].numel() for k in loaded)
        print(f"[init] {variant}: loaded {len(loaded)} tensors ({n / 1e6:.1f}M values) from "
              f"{init_path or DEIT_URLS[size]}; temporal_fc zero-initialized")
    return model, loaded


def param_groups(model, pretrained_keys, weight_decay, layer_decay):
    """AdamW groups. Pretrained encoder weights get layer-wise decayed learning rates
    (patch embedding smallest, last block largest); new weights (temporal parts, time
    embedding, head) and the final norm train at the full rate. No weight decay on biases,
    norms, cls/pos/time embeddings."""
    depth = len(model.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim == 1 or name in ("cls_token", "pos_embed", "time_embed")
        if name in pretrained_keys:
            if name.startswith(("patch_embed", "cls_token", "pos_embed")):
                layer = 0
            elif name.startswith("blocks."):
                layer = int(name.split(".")[1]) + 1
            else:
                layer = depth + 1
            scale = layer_decay ** (depth + 1 - layer)
        else:
            scale = 1.0
        key = (round(scale, 8), no_wd)
        g = groups.setdefault(key, {"params": [], "lr_scale": scale,
                                    "weight_decay": 0.0 if no_wd else weight_decay})
        g["params"].append(p)
    return list(groups.values())
