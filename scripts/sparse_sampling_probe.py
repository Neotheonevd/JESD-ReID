"""Replay the existing attention projections with a sparse shared sample bank."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


KERNEL_SIZE = 4
STRIDE = 2


def sparse_forward(fusion, rgb, nir, tir, spatial_size, *, offset_predictor=None):
    """Retain every query and use a smaller, cooperatively sampled key/value bank."""
    height, width = spatial_size
    batch, count, channels = rgb.shape
    if count != height * width or min(height, width) < KERNEL_SIZE:
        raise ValueError(f"Cannot sample a {height}×{width} grid from {count} tokens")
    maps = [tokens.transpose(1, 2).reshape(batch, channels, height, width)
            for tokens in (rgb, nir, tir)]
    offset_predictor = fusion.offset_conv if offset_predictor is None else offset_predictor
    dense_offsets = offset_predictor(torch.cat(maps, dim=1))
    offsets = F.avg_pool2d(dense_offsets, KERNEL_SIZE, STRIDE)
    sample_height, sample_width = offsets.shape[-2:]

    def centers(samples, ref_size):
        index = torch.arange(samples, device=rgb.device, dtype=rgb.dtype)
        return 2 * (index * STRIDE + KERNEL_SIZE // 2) / (ref_size - 1) - 1

    y, x = torch.meshgrid(centers(sample_height, height), centers(sample_width, width), indexing="ij")
    reference = torch.stack((y, x), dim=-1)
    locations = reference + (offsets.tanh() * fusion.max_offset).permute(0, 2, 3, 1)
    grid = locations.flip(-1).clamp(-1, 1)
    sampled = [F.grid_sample(tokens, grid, mode="bilinear", padding_mode="border", align_corners=True)
               for tokens in maps]
    bank = torch.cat([tokens.flatten(2) for tokens in sampled], dim=2).unsqueeze(2)
    key = fusion.proj_k(bank).flatten(2)
    value = fusion.proj_v(bank).flatten(2)

    results = []
    for name, tokens in zip(("rgb", "nir", "tir"), maps):
        query = fusion.proj_q[name](tokens).flatten(2)
        with torch.autocast(device_type=query.device.type, enabled=False):
            logits = query.float().transpose(1, 2) @ key.float() * fusion.scale
            attention = fusion.attn_drop(logits.softmax(dim=-1))
            update = attention @ value.float().transpose(1, 2)
        update = update.to(query.dtype).transpose(1, 2).reshape_as(tokens)
        update = fusion.proj_drop(fusion.proj_out[name](update))
        results.append(fusion.output_proj((tokens + update).flatten(2).transpose(1, 2)))
    return tuple(results)


class RoleGridFusion(nn.Module):
    """Predict sparse grids from common and specific tokens separately."""

    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion
        self.specific_offset_conv = deepcopy(fusion.offset_conv)
        self.roles = None

    @property
    def offset_conv(self):
        return self.fusion.offset_conv

    @property
    def max_offset(self):
        return self.fusion.max_offset

    @max_offset.setter
    def max_offset(self, value):
        self.fusion.max_offset = value

    def capture_roles(self, _, inputs, output):
        names = ("rgb", "nir", "tir")
        common = tuple(output.common_reconstruction[name] for name in names)
        specific = tuple(output.specific_residual[name] for name in names)
        self.roles = (common, specific)

    def forward(self, rgb, nir, tir, spatial_size):
        if self.roles is None:
            raise RuntimeError("Role-specific sampling requires a decomposition from the same forward pass")
        common, specific = self.roles
        self.roles = None
        common_refined = sparse_forward(self.fusion, *common, spatial_size)
        specific_refined = sparse_forward(self.fusion, *specific, spatial_size,
                                          offset_predictor=self.specific_offset_conv)
        return tuple(base + .5 * ((c_ref - c) + (s_ref - s)) for base, c_ref, c, s_ref, s in
                     zip((rgb, nir, tir), common_refined, common, specific_refined, specific))
