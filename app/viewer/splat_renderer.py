import importlib.util
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np

from core.compute import cuda_extensions_installed
from core.config import GAUSSIAN_PATH
from core.object_isolation import is_object_ply, load_object_info


# The CPU preview cannot afford as many Gaussians as a GPU can.
CPU_MAX_GAUSSIANS = 150_000


class RenderCancelled(Exception):
    pass


class OrbitCamera:
    """
    Orbit camera around `target`, using COLMAP's camera convention
    (x right, y down, z forward) so the matrices plug straight into the
    Gaussian rasterizer.
    """

    def __init__(self, target, up, position, fov_y):
        self.target = np.asarray(target, dtype=np.float64)
        self.up = _normalize(np.asarray(up, dtype=np.float64))
        self.fov_y = fov_y

        offset = np.asarray(position, dtype=np.float64) - self.target
        self.distance = max(np.linalg.norm(offset), 1e-3)

        # horizontal basis perpendicular to `up`; yaw 0 = initial position
        flat = offset - np.dot(offset, self.up) * self.up
        if np.linalg.norm(flat) < 1e-6:
            flat = _any_perpendicular(self.up)
        self.e1 = _normalize(flat)
        self.e2 = np.cross(self.up, self.e1)

        self.yaw = 0.0
        self.pitch = math.asin(np.clip(np.dot(offset / self.distance, self.up), -1, 1))

        self._initial = (self.target.copy(), self.distance, self.yaw, self.pitch)

    def reset(self):
        target, self.distance, self.yaw, self.pitch = self._initial
        self.target = target.copy()

    def apply_similarity(self, scale, rotation, translation):
        """
        The scene moved by x' = scale * rotation @ x + translation (COLMAP
        re-normalises its reconstruction while mapping): move the camera
        with it so the picture on screen stays the same.
        """
        move = lambda p: scale * rotation @ p + translation
        self.target = move(self.target)
        self.distance *= scale
        self.up, self.e1, self.e2 = rotation @ self.up, rotation @ self.e1, rotation @ self.e2

        target, distance, yaw, pitch = self._initial
        self._initial = (move(target), distance * scale, yaw, pitch)

    @property
    def position(self):
        direction = (
            math.cos(self.pitch) * (math.cos(self.yaw) * self.e1 + math.sin(self.yaw) * self.e2)
            + math.sin(self.pitch) * self.up
        )
        return self.target + self.distance * direction

    def axes(self):
        forward = _normalize(self.target - self.position)
        right = np.cross(forward, self.up)
        if np.linalg.norm(right) < 1e-6:
            right = _any_perpendicular(forward)
        right = _normalize(right)
        down = np.cross(forward, right)
        return right, down, forward

    def orbit(self, d_yaw, d_pitch):
        self.yaw += d_yaw
        limit = math.radians(89)
        self.pitch = min(max(self.pitch + d_pitch, -limit), limit)

    def pan(self, dx, dy):
        right, down, _ = self.axes()
        scale = self.distance * math.tan(self.fov_y / 2) * 2
        self.target = self.target - right * dx * scale + down * -dy * scale

    def zoom(self, factor):
        self.distance = max(self.distance * factor, 1e-3)

    def world_to_camera(self):
        right, down, forward = self.axes()
        rotation = np.stack([right, down, forward])
        w2c = np.eye(4)
        w2c[:3, :3] = rotation
        w2c[:3, 3] = -rotation @ self.position
        return w2c


def _load_cpu_rasterizer():
    # Shares its source with training; it lives with the Gaussian Splatting
    # scripts, which are plain files on disk rather than importable modules.
    path = GAUSSIAN_PATH / "gaussian_renderer" / "cpu_rasterizer.py"
    spec = importlib.util.spec_from_file_location("splatforge_cpu_rasterizer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cancellable(rasterizer_class, cancelled):
    # A full CPU frame takes over a second. _alpha runs between fragment
    # batches, so a frame nobody wants any more can stop part way through.
    class CancellableRasterizer(rasterizer_class):

        @staticmethod
        def _alpha(*args):
            if cancelled.is_set():
                raise RenderCancelled()
            return rasterizer_class._alpha(*args)

    return CancellableRasterizer


class SplatRenderer:
    """Loads a trained 3DGS point_cloud.ply and renders it on the GPU or, without one, the CPU."""

    def __init__(self):
        # torch / CUDA load lazily so the window opens instantly
        import torch

        self._lock = threading.Lock()   # render() runs off the GUI thread
        self._cancelled = threading.Event()

        if torch.cuda.is_available() and cuda_extensions_installed():
            import diff_gaussian_rasterization as rasterizer
            self.device = "cuda"
            self.Rasterizer = rasterizer.GaussianRasterizer
        else:
            rasterizer = _load_cpu_rasterizer()
            self.device = "cpu"
            self.Rasterizer = _cancellable(rasterizer.GaussianRasterizer, self._cancelled)

        self.torch = torch
        self.Settings = rasterizer.GaussianRasterizationSettings
        self.background = [0.0, 0.0, 0.0]
        self.count = 0
        self.ply_path = None
        self.cameras_json = None

    def cancel(self):
        """Asks the frame in progress to stop; only the CPU rasterizer can."""
        self._cancelled.set()

    # =========================
    # LOAD
    # =========================
    def load(self, ply_path, cameras_json=None):
        """
        Safe to call from a background thread while frames render: the
        new model replaces the old one in a single step under the lock.
        cameras_json overrides the training cameras used for the default view.
        """
        from plyfile import PlyData

        torch = self.torch
        vertex = PlyData.read(str(ply_path))["vertex"]
        names = vertex.data.dtype.names

        def stack(prefix):
            columns = sorted(
                (n for n in names if n.startswith(prefix)),
                key=lambda n: int(n.split("_")[-1])
            )
            return np.stack([np.asarray(vertex[n], dtype=np.float32) for n in columns], axis=1)

        xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
        opacity = np.asarray(vertex["opacity"], dtype=np.float32)[:, None]
        scale = stack("scale_")
        rotation = stack("rot")

        xyz_numpy = xyz
        opacity_numpy = 1 / (1 + np.exp(-opacity[:, 0]))
        features_dc = stack("f_dc_")                  # (N, 3)
        features_rest = (
            stack("f_rest_") if any(n.startswith("f_rest_") for n in names)
            else np.zeros((len(xyz), 0), dtype=np.float32)
        )

        coefficients = features_rest.shape[1] // 3 + 1
        sh_degree = int(round(math.sqrt(coefficients))) - 1

        # ply stores SH channel-major (3, K); rasterizer wants (K, 3)
        shs = np.concatenate([
            features_dc[:, None, :],
            features_rest.reshape(len(xyz), 3, coefficients - 1).transpose(0, 2, 1),
        ], axis=1)

        count = len(xyz)

        sorted_scale = np.sort(scale, axis=1)
        area = sorted_scale[:, 2] + sorted_scale[:, 1]

        if self.device == "cpu" and len(xyz) > CPU_MAX_GAUSSIANS:
            # keep the Gaussians that cover the most: opacity x largest area
            coverage = opacity[:, 0] + 2 * area
            keep = np.argpartition(-coverage, CPU_MAX_GAUSSIANS)[:CPU_MAX_GAUSSIANS]
            xyz, opacity, scale, rotation, shs, area = (
                xyz[keep], opacity[keep], scale[keep], rotation[keep], shs[keep], area[keep]
            )

        # Largest first, so any prefix is a usable level of detail: dropping
        # the smallest Gaussians hardly shows, unlike dropping random ones.
        order = np.argsort(-area)
        xyz, opacity, scale, rotation, shs = (
            xyz[order], opacity[order], scale[order], rotation[order], shs[order]
        )

        tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.device)

        # uploaded before taking the lock, so a frame in progress is not held up;
        # same activations as GaussianModel
        with torch.no_grad():
            xyz_tensor = tensor(xyz)
            opacity_tensor = torch.sigmoid(tensor(opacity))
            scales_tensor = torch.exp(tensor(scale))
            rotations_tensor = torch.nn.functional.normalize(tensor(rotation))
            shs_tensor = tensor(shs)
            means2d_tensor = torch.zeros_like(xyz_tensor)

        with self._lock:
            self._xyz_numpy = xyz_numpy
            self._opacity_numpy = opacity_numpy
            self.sh_degree = sh_degree
            self.count = count
            self.ply_path = Path(ply_path)
            self.cameras_json = Path(cameras_json) if cameras_json else None
            self.xyz = xyz_tensor
            self.opacity = opacity_tensor
            self.scales = scales_tensor
            self.rotations = rotations_tensor
            self.shs = shs_tensor
            self.means2d = means2d_tensor

    # =========================
    # DEFAULT VIEW
    # =========================
    def default_camera(self):
        """
        Start from the first training camera (cameras.json next to the
        ply's output folder) and orbit around the point the cameras look at.
        """

        cameras = self._load_training_cameras()

        info = load_object_info(self.ply_path) if self.ply_path and is_object_ply(self.ply_path) else None
        if info is not None:
            return self._object_camera(info, cameras)

        points = self._xyz_numpy[self._opacity_numpy > 0.5]
        if len(points) < 100:
            points = self._xyz_numpy
        center = np.median(points, axis=0)

        if cameras:
            positions = np.array([c["position"] for c in cameras])
            rotations = np.array([c["rotation"] for c in cameras])  # camera-to-world
            forwards = rotations[:, :, 2]

            focus = _closest_point_to_rays(positions, forwards)
            spread = np.linalg.norm(positions - positions.mean(axis=0), axis=1).max()
            if focus is None or np.linalg.norm(focus - positions.mean(axis=0)) > 10 * max(spread, 1e-3):
                focus = center

            # orbit target on the first camera's view ray, so the reset view
            # is exactly the first video frame (no roll, same direction)
            first = cameras[0]
            position, forward, up = positions[0], forwards[0], -rotations[0][:, 1]
            depth = np.dot(focus - position, forward)
            if depth <= 1e-3:
                depth = max(np.dot(center - position, forward), spread, 1.0)

            fov_y = 2 * math.atan(first["height"] / (2 * first["fy"]))

            return OrbitCamera(position + forward * depth, up, position, fov_y)

        extent = np.percentile(np.linalg.norm(points - center, axis=1), 90)
        return OrbitCamera(center, [0, -1, 0], center + np.array([0, 0, -3 * extent]), math.radians(60))

    def _object_camera(self, info, cameras):
        """
        Turntable around an isolated object: orbit about its center with the
        ground normal as up, starting from the first video frame's direction
        and far enough back to frame the whole object.
        """

        center, up, radius = info["center"], info["up"], max(info["radius"], 1e-3)

        if cameras:
            first = cameras[0]
            fov_y = 2 * math.atan(first["height"] / (2 * first["fy"]))
            direction = np.asarray(first["position"], dtype=np.float64) - center
        else:
            fov_y = math.radians(50)
            direction = up + _any_perpendicular(up)

        direction = _normalize(direction)
        if np.linalg.norm(direction) < 1e-6:
            direction = _any_perpendicular(up)

        distance = radius / math.sin(fov_y / 2) * 1.15

        return OrbitCamera(center, up, center + direction * distance, fov_y)

    def _load_training_cameras(self):
        if self.ply_path is None:
            return []

        # .../output/point_cloud/iteration_N/point_cloud.ply
        cameras_json = self.cameras_json or self.ply_path.parent.parent.parent / "cameras.json"
        if not cameras_json.exists():
            return []

        try:
            with open(cameras_json, encoding="utf-8") as f:
                cameras = json.load(f)
            return sorted(cameras, key=lambda c: c.get("img_name", ""))
        except (OSError, ValueError):
            return []

    # =========================
    # RENDER
    # =========================
    def render(self, camera, width, height, detail=1.0):
        """
        Returns an (height, width, 3) uint8 RGB image, drawing the largest
        `detail` fraction of the Gaussians. Raises RenderCancelled if
        cancel() stops it. Safe to call from a worker thread.
        """

        torch = self.torch

        tan_y = math.tan(camera.fov_y / 2)
        tan_x = tan_y * width / height

        world_view = camera.world_to_camera().T.astype(np.float32)
        projection = _projection(tan_x, tan_y).T.astype(np.float32)

        # One upload: on Windows every separate trip to the GPU costs milliseconds
        uniforms = torch.from_numpy(np.concatenate([
            world_view.ravel(),
            (world_view @ projection).ravel(),
            camera.position.astype(np.float32),
            np.asarray(self.background, dtype=np.float32),
        ])).to(self.device)

        self._cancelled.clear()

        with self._lock, torch.no_grad():
            # built inside the lock: sh_degree must belong to the same model as shs
            settings = self.Settings(
                image_height=height,
                image_width=width,
                tanfovx=tan_x,
                tanfovy=tan_y,
                bg=uniforms[35:38],
                scale_modifier=1.0,
                viewmatrix=uniforms[:16].view(4, 4),
                projmatrix=uniforms[16:32].view(4, 4),
                sh_degree=self.sh_degree,
                campos=uniforms[32:35],
                prefiltered=False,
                debug=False,
                antialiasing=False,
            )

            count = max(int(self.xyz.shape[0] * detail), 1)
            result = self.Rasterizer(raster_settings=settings)(
                means3D=self.xyz[:count],
                means2D=self.means2d[:count],
                opacities=self.opacity[:count],
                shs=self.shs[:count],
                scales=self.scales[:count],
                rotations=self.rotations[:count],
            )
            image = result[0] if isinstance(result, tuple) else result
            image = (image.clamp(0, 1) * 255).byte().permute(1, 2, 0).contiguous()

        return image.cpu().numpy()


# =========================
# MATH HELPERS
# =========================
def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _any_perpendicular(v):
    helper = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    return _normalize(np.cross(v, helper))


def _projection(tan_x, tan_y, znear=0.01, zfar=1000.0):
    # same as utils.graphics_utils.getProjectionMatrix
    top, right = tan_y * znear, tan_x * znear
    p = np.zeros((4, 4))
    p[0, 0] = znear / right
    p[1, 1] = znear / top
    p[3, 2] = 1.0
    p[2, 2] = zfar / (zfar - znear)
    p[2, 3] = -(zfar * znear) / (zfar - znear)
    return p


def _closest_point_to_rays(origins, directions):
    # least squares point minimising the distance to every camera ray
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for origin, direction in zip(origins, directions):
        d = _normalize(direction)
        m = np.eye(3) - np.outer(d, d)
        a += m
        b += m @ origin

    if np.linalg.cond(a) > 1e6:
        return None
    return np.linalg.solve(a, b)
