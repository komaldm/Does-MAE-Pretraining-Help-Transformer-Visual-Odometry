
import torch
import torch.nn as nn
from einops import rearrange


def drop_path(x, drop_prob=0.0, training=False):
    """Stochastic depth: drop the whole residual branch for a random subset of samples."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Attention(nn.Module):
    """Multi-head self-attention."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    """Divided space-time block: temporal attention (same patch across the T frames), then
    spatial attention (all patches of one frame, plus the CLS token), then the MLP."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_scale=None, drop=0.0,
                 attn_drop=0.0, drop_path=0.1, act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        # spatial attention
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, qkv_bias, qk_scale, attn_drop, drop)
        # temporal attention
        self.temporal_norm1 = norm_layer(dim)
        self.temporal_attn = Attention(dim, num_heads, qkv_bias, qk_scale, attn_drop, drop)
        self.temporal_fc = nn.Linear(dim, dim)
        # feed-forward
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x, B, T, W):
        H = ((x.size(1) - 1) // T) // W

        # temporal: each patch position attends over the T frames
        xt = rearrange(x[:, 1:, :], "b (h w t) m -> (b h w) t m", b=B, h=H, w=W, t=T)
        res_temporal = self.drop_path(self.temporal_attn(self.temporal_norm1(xt)))
        res_temporal = rearrange(res_temporal, "(b h w) t m -> b (h w t) m", b=B, h=H, w=W, t=T)
        xt = x[:, 1:, :] + self.temporal_fc(res_temporal)

        # spatial: each frame attends over its own patches, with a copy of the CLS token
        init_cls_token = x[:, 0, :].unsqueeze(1)
        cls_token = rearrange(init_cls_token.repeat(1, T, 1), "b t m -> (b t) m", b=B, t=T).unsqueeze(1)
        xs = rearrange(xt, "b (h w t) m -> (b t) (h w) m", b=B, h=H, w=W, t=T)
        res_spatial = self.drop_path(self.attn(self.norm1(torch.cat((cls_token, xs), 1))))
        cls_token = torch.mean(rearrange(res_spatial[:, 0, :], "(b t) m -> b t m", b=B, t=T), 1, True)
        res = rearrange(res_spatial[:, 1:, :], "(b t) (h w) m -> b (h w t) m", b=B, h=H, w=W, t=T)

        # residual + MLP
        x = torch.cat((init_cls_token, xt), 1) + torch.cat((cls_token, res), 1)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    """Every frame -> non-overlapping patch_size x patch_size patches -> embed_dim vectors."""

    def __init__(self, img_size=(192, 640), patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        patch_size = (patch_size, patch_size)
        self.img_size = tuple(img_size)
        self.patch_size = patch_size
        self.num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        T = x.shape[2]
        x = self.proj(rearrange(x, "b c t h w -> (b t) c h w"))
        W = x.size(-1)
        return x.flatten(2).transpose(1, 2), T, W


class VisionTransformer(nn.Module):
    """TSformer-VO: patch embedding + position and time embeddings + divided space-time blocks;
    the CLS token goes through the final norm and a linear head ((Nf - 1) * 6 pose values)."""

    def __init__(self, img_size=(192, 640), patch_size=16, in_chans=3, num_classes=6, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=False, qk_scale=None, drop_rate=0.0,
                 attn_drop_rate=0.0, drop_path_rate=0.1, norm_layer=nn.LayerNorm, num_frames=2,
                 attention_type="divided_space_time"):
        super().__init__()
        if attention_type != "divided_space_time":
            raise ValueError("this implementation supports attention_type='divided_space_time' only")
        self.attention_type = attention_type
        self.depth, self.num_classes = depth, num_classes
        self.num_features = self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.time_embed = nn.Parameter(torch.zeros(1, num_frames, embed_dim))
        self.time_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]   # stochastic depth per block
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias, qk_scale, drop_rate, attn_drop_rate, dpr[i],
                  norm_layer=norm_layer) for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        nn.init.trunc_normal_(self.pos_embed, std=0.02, a=-2.0, b=2.0)
        nn.init.trunc_normal_(self.cls_token, std=0.02, a=-2.0, b=2.0)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02, a=-2.0, b=2.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        B = x.shape[0]
        x, T, W = self.patch_embed(x)                                   # (B*T, N, D)
        if x.size(1) + 1 != self.pos_embed.size(1) or T != self.time_embed.size(1):
            raise ValueError(f"input gives {x.size(1)} patches x {T} frames; the model was built for "
                             f"{self.pos_embed.size(1) - 1} patches x {self.time_embed.size(1)} frames")
        x = torch.cat((self.cls_token.expand(x.size(0), -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        cls_tokens = x[:B, 0, :].unsqueeze(1)
        x = rearrange(x[:, 1:], "(b t) n m -> (b n) t m", b=B, t=T)
        x = self.time_drop(x + self.time_embed)
        x = torch.cat((cls_tokens, rearrange(x, "(b n) t m -> b (n t) m", b=B, t=T)), dim=1)

        for blk in self.blocks:
            x = blk(x, B, T, W)
        return self.norm(x)[:, 0]

    def forward(self, x):
        return self.head(self.forward_features(x))
