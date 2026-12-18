#
# SplatForge3D: snapshot Gaussian ringan untuk preview langsung di aplikasi.
#
# Berbeda dengan GaussianModel.save_ply, hanya warna dasar (SH derajat 0)
# yang ditulis dan jumlahnya dibatasi, sehingga cepat dan file kecil.
# Ditulis bergiliran ke beberapa nama: di Windows file yang sedang dibaca
# viewer tidak bisa ditimpa.
#

import os
import time

import numpy as np
import torch
from plyfile import PlyData, PlyElement


RING_SIZE = 3

_NAMES = (
    ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    + ["scale_0", "scale_1", "scale_2"]
    + ["rot_0", "rot_1", "rot_2", "rot_3"]
)


class TrainingPreview:

    def __init__(self, folder, interval, max_gaussians):
        self.folder = folder
        self.interval = interval
        self.max_gaussians = max_gaussians
        self._next = 0.0
        self._ring = 0
        os.makedirs(folder, exist_ok=True)

    def due(self):
        return time.time() >= self._next

    def save(self, gaussians, iteration):
        """Menulis snapshot dan mencetak baris [PREVIEW] yang dibaca aplikasi."""

        start = time.time()

        with torch.no_grad():
            xyz = gaussians._xyz
            opacity = gaussians._opacity
            scaling = gaussians._scaling
            rotation = gaussians._rotation
            features = gaussians._features_dc

            total = xyz.shape[0]
            if total > self.max_gaussians:
                # yang paling banyak menutup gambar: opacity x ukuran
                score = torch.sigmoid(opacity[:, 0]) * torch.exp(scaling).max(dim=1).values
                keep = torch.topk(score, self.max_gaussians).indices
                xyz, opacity, scaling, rotation, features = (
                    xyz[keep], opacity[keep], scaling[keep], rotation[keep], features[keep]
                )

            count = xyz.shape[0]
            data = torch.cat([
                xyz,
                torch.zeros_like(xyz),
                features.transpose(1, 2).flatten(start_dim=1),
                opacity,
                scaling,
                rotation,
            ], dim=1).float().cpu().numpy()

        vertices = np.ascontiguousarray(data).view([(n, "f4") for n in _NAMES]).ravel()

        self._ring = (self._ring + 1) % RING_SIZE
        path = os.path.join(self.folder, f"gaussians_{self._ring}.ply")
        temporary = path + ".tmp"

        try:
            PlyData([PlyElement.describe(vertices, "vertex")]).write(temporary)
            os.replace(temporary, path)
        except OSError:
            # viewer masih membaca file ini; lewati snapshot kali ini
            self._next = time.time() + 1.0
            return

        elapsed = time.time() - start
        # menulis snapshot tidak boleh memakan lebih dari ~10% waktu training
        self._next = time.time() + max(self.interval, 10 * elapsed)

        print(f"\n[PREVIEW] {iteration} {count} {total} {path}", flush=True)
