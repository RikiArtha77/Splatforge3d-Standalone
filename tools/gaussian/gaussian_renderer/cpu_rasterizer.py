"""
CPU version of diff_gaussian_rasterization, used by SplatForge's slow mode.

Same interface and same image formation as the CUDA rasterizer (near culling,
EWA 2D covariance, alpha clamp to 0.99, front-to-back compositing, stop at
T < 0.0001), but written as plain PyTorch so autograd provides the gradients.

Instead of walking tiles, every Gaussian is expanded into pixel fragments and
the per-pixel compositing is done in one vectorised pass over all fragments.

Only depends on torch and numpy: the 3D viewer loads this file directly.
"""

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn


NEAR_PLANE = 0.2
SCREEN_VARIANCE = 0.3
ALPHA_MAX = 0.99
ALPHA_MIN = 1.0 / 255.0
LOG_T_MIN = math.log(0.0001)

# Fragments are generated in batches of about this many, to bound peak memory
FRAGMENT_BATCH = 4_000_000

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
         -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
         0.3731763325901154, -0.4570457994644658, 1.445305721320277,
         -0.5900435899266435)


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool
    antialiasing: bool


def _quaternion_to_matrix(q):
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], dim=1).view(-1, 3, 3)


def _colors_from_sh(shs, points, campos, degree):
    """Same evaluation order and sign convention as computeColorFromSH."""

    result = SH_C0 * shs[:, 0]

    if degree > 0:
        direction = points - campos
        direction = direction / direction.norm(dim=1, keepdim=True)
        x = direction[:, 0, None]
        y = direction[:, 1, None]
        z = direction[:, 2, None]

        result = result - SH_C1 * y * shs[:, 1] + SH_C1 * z * shs[:, 2] - SH_C1 * x * shs[:, 3]

        if degree > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z

            result = (
                result
                + SH_C2[0] * xy * shs[:, 4]
                + SH_C2[1] * yz * shs[:, 5]
                + SH_C2[2] * (2 * zz - xx - yy) * shs[:, 6]
                + SH_C2[3] * xz * shs[:, 7]
                + SH_C2[4] * (xx - yy) * shs[:, 8]
            )

            if degree > 2:
                result = (
                    result
                    + SH_C3[0] * y * (3 * xx - yy) * shs[:, 9]
                    + SH_C3[1] * xy * z * shs[:, 10]
                    + SH_C3[2] * y * (4 * zz - xx - yy) * shs[:, 11]
                    + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * shs[:, 12]
                    + SH_C3[4] * x * (4 * zz - xx - yy) * shs[:, 13]
                    + SH_C3[5] * z * (xx - yy) * shs[:, 14]
                    + SH_C3[6] * x * (xx - 3 * yy) * shs[:, 15]
                )

    return (result + 0.5).clamp_min(0.0)


def _stable_pixel_order(pixels, pixel_count):
    """
    Stable sort by pixel id, keeping the depth order of each pixel's fragments.
    NumPy radix-sorts 16-bit keys, far faster than a comparison sort here.
    """

    array = pixels.numpy()
    order = np.argsort((array & 0xFFFF).astype(np.uint16), kind="stable")

    if pixel_count > 0x10000:
        high = (array >> 16).astype(np.uint16)
        order = order[np.argsort(high[order], kind="stable")]

    return torch.from_numpy(order)


class GaussianRasterizer(nn.Module):

    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def forward(self, means3D, means2D, opacities, shs=None, colors_precomp=None,
                scales=None, rotations=None, cov3D_precomp=None):

        if (shs is None) == (colors_precomp is None):
            raise ValueError("Provide exactly one of SHs or precomputed colors.")
        if (scales is None or rotations is None) == (cov3D_precomp is None):
            raise ValueError("Provide exactly one of scale/rotation or precomputed 3D covariance.")

        settings = self.raster_settings
        width, height = settings.image_width, settings.image_height
        count = means3D.shape[0]
        focal_x = width / (2 * settings.tanfovx)
        focal_y = height / (2 * settings.tanfovy)

        radii = torch.zeros(count, dtype=means3D.dtype, device=means3D.device)

        # Row-vector matrices, as stored by the camera classes
        view = settings.viewmatrix
        rotation = view[:3, :3]
        points_view = means3D @ rotation + view[3, :3]

        visible = torch.nonzero(points_view[:, 2] > NEAR_PLANE).squeeze(1)

        if visible.numel() == 0:
            return self._empty(radii, width, height, means2D)

        points_view = points_view[visible]
        depth = points_view[:, 2]

        # =========================
        # 2D COVARIANCE
        # =========================
        limit_x, limit_y = 1.3 * settings.tanfovx, 1.3 * settings.tanfovy
        x_over_z = (points_view[:, 0] / depth).clamp(-limit_x, limit_x)
        y_over_z = (points_view[:, 1] / depth).clamp(-limit_y, limit_y)

        # World -> screen Jacobian, rows are d(pixel x) and d(pixel y)
        world_to_camera = rotation.T
        jacobian_x = (focal_x / depth)[:, None] * (
            world_to_camera[0][None] - x_over_z[:, None] * world_to_camera[2][None]
        )
        jacobian_y = (focal_y / depth)[:, None] * (
            world_to_camera[1][None] - y_over_z[:, None] * world_to_camera[2][None]
        )

        if cov3D_precomp is None:
            frame = _quaternion_to_matrix(rotations[visible])
            axes = scales[visible] * settings.scale_modifier
            projected_x = (jacobian_x[:, None] @ frame).squeeze(1) * axes
            projected_y = (jacobian_y[:, None] @ frame).squeeze(1) * axes
            cov_xx = (projected_x * projected_x).sum(1)
            cov_xy = (projected_x * projected_y).sum(1)
            cov_yy = (projected_y * projected_y).sum(1)
        else:
            c = cov3D_precomp[visible]
            sigma = torch.stack([c[:, 0], c[:, 1], c[:, 2],
                                 c[:, 1], c[:, 3], c[:, 4],
                                 c[:, 2], c[:, 4], c[:, 5]], dim=1).view(-1, 3, 3)
            sigma_x = (sigma @ jacobian_x[:, :, None]).squeeze(2)
            cov_xx = (jacobian_x * sigma_x).sum(1)
            cov_xy = (jacobian_y * sigma_x).sum(1)
            cov_yy = (jacobian_y * (sigma @ jacobian_y[:, :, None]).squeeze(2)).sum(1)

        cov_xx = cov_xx + SCREEN_VARIANCE
        cov_yy = cov_yy + SCREEN_VARIANCE
        determinant = cov_xx * cov_yy - cov_xy * cov_xy
        conic_a = cov_yy / determinant
        conic_b = -cov_xy / determinant
        conic_c = cov_xx / determinant

        # =========================
        # SCREEN POSITION
        # =========================
        homogeneous = means3D[visible] @ settings.projmatrix[:3, :] + settings.projmatrix[3, :]
        w_inverse = 1.0 / (homogeneous[:, 3] + 1e-7)
        screen_x = ((homogeneous[:, 0] * w_inverse + 1.0) * width - 1.0) * 0.5
        screen_y = ((homogeneous[:, 1] * w_inverse + 1.0) * height - 1.0) * 0.5

        # means2D is an all-zero offset: its .grad drives densification
        screen_x = screen_x + means2D[visible, 0]
        screen_y = screen_y + means2D[visible, 1]

        opacity = opacities[visible].squeeze(1)

        # =========================
        # CULLING + DEPTH ORDER
        # =========================
        with torch.no_grad():
            mid = 0.5 * (cov_xx + cov_yy)
            spread = torch.sqrt((mid * mid - determinant).clamp_min(0.1))
            radius = torch.ceil(3.0 * torch.sqrt(torch.max(mid + spread, mid - spread)))

            # Beyond this many sigmas alpha is below ALPHA_MIN, nothing to draw
            sigmas = torch.sqrt((2.0 * torch.log((255.0 * opacity).clamp_min(1.0))).clamp_min(0.0))
            reach_x = sigmas * torch.sqrt(cov_xx)
            reach_y = sigmas * torch.sqrt(cov_yy)

            min_x = torch.ceil(screen_x - reach_x).clamp_min(0)
            max_x = torch.floor(screen_x + reach_x).clamp_max(width - 1)
            min_y = torch.ceil(screen_y - reach_y).clamp_min(0)
            max_y = torch.floor(screen_y + reach_y).clamp_max(height - 1)

            on_screen = (
                (screen_x + radius >= 0) & (screen_x - radius <= width - 1)
                & (screen_y + radius >= 0) & (screen_y - radius <= height - 1)
            )
            has_pixels = on_screen & (max_x >= min_x) & (max_y >= min_y) & (sigmas > 0)

            radii[visible[on_screen]] = radius[on_screen]

            drawn = torch.nonzero(has_pixels).squeeze(1)

            if drawn.numel() == 0:
                return self._empty(radii, width, height, means2D)

            drawn = drawn[torch.argsort(depth[drawn])]

        screen_x, screen_y = screen_x[drawn], screen_y[drawn]
        conic_a, conic_b, conic_c = conic_a[drawn], conic_b[drawn], conic_c[drawn]
        opacity = opacity[drawn]
        depth = depth[drawn].detach()
        source = visible[drawn]

        # =========================
        # FRAGMENTS (no gradients)
        # =========================
        with torch.no_grad():
            first_x = min_x[drawn].long()
            first_y = min_y[drawn].long()
            span_x = max_x[drawn].long() - first_x + 1
            span_y = max_y[drawn].long() - first_y + 1

            gaussian_ids, pixels, fragment_alpha = self._fragments(
                screen_x.detach(), screen_y.detach(),
                conic_a.detach(), conic_b.detach(), conic_c.detach(),
                opacity.detach(), first_x, first_y, span_x, span_y, width,
            )

            if gaussian_ids.numel() == 0:
                return self._empty(radii, width, height, means2D)

            order = _stable_pixel_order(pixels, width * height)
            gaussian_ids = gaussian_ids[order].long()
            pixels = pixels[order].long()

            keep = self._occlusion_mask(fragment_alpha[order], pixels)
            gaussian_ids, pixels = gaussian_ids[keep], pixels[keep]

            group, starts = self._pixel_groups(pixels)

        # =========================
        # COMPOSITE (differentiable)
        # =========================
        alpha = self._alpha(
            screen_x, screen_y, conic_a, conic_b, conic_c, opacity,
            gaussian_ids, pixels, width,
        )

        # Summing logs in float64: float32 loses all precision over millions
        # of fragments, and the running sum never resets between pixels
        log_transmission = torch.log1p(-alpha)
        running = torch.cumsum(log_transmission.double(), dim=0)
        before = torch.cat([running.new_zeros(1), running[:-1]])
        before_pixel = before - before[starts][group]
        weight = alpha * torch.exp(before_pixel).float()

        if colors_precomp is not None:
            colors = colors_precomp[source]
        else:
            colors = _colors_from_sh(
                shs[source], means3D[source], settings.campos, settings.sh_degree
            )

        pixel_total = width * height
        accumulated = torch.zeros(pixel_total, 3, dtype=alpha.dtype)
        accumulated = accumulated.index_add(0, pixels, weight[:, None] * colors[gaussian_ids])

        log_final = torch.zeros(pixel_total, dtype=alpha.dtype)
        log_final = log_final.index_add(0, pixels, log_transmission)
        accumulated = accumulated + torch.exp(log_final)[:, None] * settings.bg[None]

        inverse_depth = torch.zeros(pixel_total, dtype=alpha.dtype)
        inverse_depth = inverse_depth.index_add(0, pixels, weight / depth[gaussian_ids])

        image = accumulated.reshape(height, width, 3).permute(2, 0, 1)

        return image, radii, inverse_depth.reshape(1, height, width)

    def _empty(self, radii, width, height, means2D):
        """Nothing in view: background only, still connected to the autograd graph."""
        image = self.raster_settings.bg[:, None, None].repeat(1, height, width).to(means2D.dtype)
        depth = torch.zeros(1, height, width, dtype=means2D.dtype, device=means2D.device)
        return image + 0.0 * means2D.sum(), radii, depth

    @staticmethod
    def _alpha(x, y, a, b, c, opacity, gaussian_ids, pixels, width):
        dx = x[gaussian_ids] - (pixels % width).to(x.dtype)
        dy = y[gaussian_ids] - (pixels // width).to(x.dtype)
        power = -0.5 * (a[gaussian_ids] * dx * dx + c[gaussian_ids] * dy * dy) - b[gaussian_ids] * dx * dy
        return (opacity[gaussian_ids] * torch.exp(power)).clamp_max(ALPHA_MAX)

    @classmethod
    def _fragments(cls, x, y, a, b, c, opacity, first_x, first_y, span_x, span_y, width):
        """Expands Gaussians (front to back) into the pixels they cover."""

        areas = span_x * span_y
        ids, pixel_ids, alphas = [], [], []

        start = 0
        total = areas.shape[0]
        cumulative = torch.cumsum(areas, dim=0)

        while start < total:
            done_before = cumulative[start - 1] if start else 0
            stop = int(torch.searchsorted(cumulative, done_before + FRAGMENT_BATCH, right=True))
            stop = min(max(stop, start + 1), total)

            batch = torch.arange(start, stop)
            counts = areas[batch]
            owner = torch.repeat_interleave(batch, counts)

            offsets = torch.arange(owner.shape[0]) - torch.repeat_interleave(
                torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)[:-1]]), counts
            )
            columns = span_x[owner]
            pixel = (first_y[owner] + offsets // columns) * width + first_x[owner] + offsets % columns

            alpha = cls._alpha(x, y, a, b, c, opacity, owner, pixel, width)
            keep = alpha >= ALPHA_MIN

            ids.append(owner[keep].int())
            pixel_ids.append(pixel[keep].int())
            alphas.append(alpha[keep])
            start = stop

        return torch.cat(ids), torch.cat(pixel_ids), torch.cat(alphas)

    @staticmethod
    def _pixel_groups(pixels):
        """For fragments sorted by pixel: group index per fragment, group start indices."""

        first_of_pixel = torch.ones(pixels.shape[0], dtype=torch.bool)
        first_of_pixel[1:] = pixels[1:] != pixels[:-1]
        return torch.cumsum(first_of_pixel, dim=0) - 1, torch.nonzero(first_of_pixel).squeeze(1)

    @classmethod
    def _occlusion_mask(cls, alpha, pixels):
        """Drops fragments hidden behind an already opaque pixel (T < 0.0001)."""

        group, starts = cls._pixel_groups(pixels)
        running = torch.cumsum(torch.log1p(-alpha).double(), dim=0)
        before = torch.cat([running.new_zeros(1), running[:-1]])

        return running - before[starts][group] >= LOG_T_MIN
