"""
Isolasi objek utama dari hasil Gaussian Splatting.

Video objek biasanya direkam dengan kamera mengitari satu benda yang
diletakkan di atas meja/lantai. Hasil training ikut merekonstruksi alas,
dinding dan "floater" di sekitarnya. Modul ini menyisakan benda itu saja:

  1. Benih objek     Gaussian yang paling sering berada di tengah frame
                     di semua kamera, karena perekam selalu mengarahkan
                     kamera ke objek.
  2. Bidang alas     Bidang datar terbesar di sekitar objek (RANSAC) yang
                     seluruh kamera berada di satu sisinya. Semua yang ada
                     di bidang itu atau di baliknya dibuang.
  3. Cluster objek   Gaussian di atas alas dikelompokkan per voxel yang
                     saling bersentuhan; cluster yang memuat benih objek
                     dipertahankan, floater dan benda lain yang terpisah
                     dibuang.
  4. Bagian bawah    Bagian objek yang tipis atau menempel ke alas
                     dipertahankan bila warnanya berbeda dari warna alas.

Hanya memakai numpy + plyfile, sehingga juga berjalan di mode CPU.
Hasilnya ply Gaussian Splat standar (object.ply) yang bisa dibuka viewer
lain, ditambah object.json berisi pusat, arah atas dan radius objek untuk
kamera putar di preview.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


OBJECT_PLY_NAME = "object.ply"
OBJECT_INFO_NAME = "object.json"

# Dinaikkan setiap kali hasil isolasi berubah; object.ply dari versi lama
# dipisahkan ulang. 2: pemilihan bidang alas tidak lagi memotong objek.
ISOLATION_VERSION = 2

# Gaussian dengan opacity di atas ini dianggap permukaan nyata
OPAQUE = 0.5
# Bentuk cluster juga memakai Gaussian semi-transparan: bagian objek yang
# tipis atau jarang terlihat sering hanya tersusun dari Gaussian seperti ini
STRUCTURE_OPACITY = 0.15
# Gaussian yang hampir transparan tidak ikut disimpan
MIN_KEPT_OPACITY = 0.02

# Ukuran relatif terhadap jarak kamera ke objek (L)
VOXEL_SIZE = 0.012
PLANE_SEARCH_RADIUS = 0.6
PLANE_THRESHOLD = 0.01
OBJECT_SEARCH_RADIUS = 1.0

# Bidang alas harus memuat sebagian besar titik di sekitar objek
MIN_PLANE_SUPPORT = 0.08
# Hampir semua kamera harus berada di atas bidang alas
MIN_CAMERAS_ABOVE = 0.95
# Untuk arah-arah bidang terkuat, setiap lapisan sejajar juga dicoba sebagai
# alas: lantai bisa lebih sedikit titiknya daripada lapisan lain yang
# sejajar dengannya (misalnya saat kamera merekam dari sudut rendah)
PARALLEL_SEARCH_NORMALS = 20
# Benih baru dihitung "di bawah alas" bila sejauh ini (x PLANE_THRESHOLD) di
# baliknya: sebagian benih adalah titik alas yang kusut atau floater tepat
# di bawah kain, yang tidak berarti bidang itu memotong objek
SEED_BELOW_MARGIN = 8
MAX_HEIGHT_BINS = 4000

RANSAC_ITERATIONS = 500
RANSAC_SAMPLE = 60_000
MAX_CENTRALITY_CAMERAS = 60

# Cluster lain ikut dipertahankan bila memuat sebanyak ini dari benih cluster utama
SECONDARY_CLUSTER_VOTES = 0.25

MIN_OBJECT_GAUSSIANS = 200
MIN_CAMERAS = 6

# Model warna alas: histogram kromatisitas, titik yang lebih gelap dari
# ini dianggap bayangan di alas
COLOR_BINS = 24
SHADOW_LUMINANCE = 0.08
# bin warna yang lebih jarang dari ini bukan warna alas
GROUND_COLOR_SHARE = 0.002

SH_C0 = 0.28209479177387814

_NEIGHBOURS = np.array(
    [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)],
    dtype=np.int64,
)


class ObjectIsolationError(Exception):
    pass


@dataclass
class IsolationResult:
    path: Path
    kept: int
    total: int
    center: np.ndarray
    up: np.ndarray
    radius: float
    used_ground_plane: bool


def object_ply_for(ply_path):
    """Lokasi object.ply untuk sebuah point_cloud.ply (folder yang sama)."""
    return Path(ply_path).with_name(OBJECT_PLY_NAME)


def has_current_object(ply_path):
    """object.ply untuk ply ini ada dan dibuat oleh algoritma isolasi terbaru."""
    object_ply = object_ply_for(ply_path)
    if not object_ply.exists():
        return False
    info = load_object_info(object_ply)
    return info is not None and info["version"] >= ISOLATION_VERSION


def is_object_ply(ply_path):
    return Path(ply_path).name == OBJECT_PLY_NAME


def full_scene_ply_for(object_ply):
    """ply asal sebuah object.ply."""
    info = load_object_info(object_ply)
    return Path(object_ply).with_name(info["source"] if info else "point_cloud.ply")


def load_object_info(ply_path):
    """object.json di samping ply, atau None."""

    info_path = Path(ply_path).with_name(OBJECT_INFO_NAME)
    if not info_path.exists():
        return None

    try:
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
        return {
            "source": info.get("source", "point_cloud.ply"),
            "version": int(info.get("version", 1)),
            "center": np.asarray(info["center"], dtype=np.float64),
            "up": np.asarray(info["up"], dtype=np.float64),
            "radius": float(info["radius"]),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


def isolate_main_object(ply_path, cameras_json=None, output_path=None, log=lambda text: None):
    """
    Menulis object.ply berisi objek utama saja dan mengembalikan
    IsolationResult. Raises ObjectIsolationError bila objek tidak dapat
    dipisahkan (misalnya rekonstruksi kamera terlalu sedikit).
    """

    from plyfile import PlyData, PlyElement

    ply_path = Path(ply_path)
    output_path = Path(output_path) if output_path else object_ply_for(ply_path)

    if cameras_json is None:
        # .../output/point_cloud/iteration_N/point_cloud.ply
        cameras_json = ply_path.parent.parent.parent / "cameras.json"

    cameras = _load_cameras(cameras_json)

    data = PlyData.read(str(ply_path))
    vertex = data["vertex"]

    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    alpha = _sigmoid(np.asarray(vertex["opacity"], dtype=np.float64))
    scale = np.exp(np.stack(
        [np.asarray(vertex[f"scale_{i}"], dtype=np.float64) for i in range(3)], axis=1
    )).max(axis=1)

    color = np.clip(np.stack(
        [np.asarray(vertex[f"f_dc_{i}"], dtype=np.float64) for i in range(3)], axis=1
    ) * SH_C0 + 0.5, 0, 1)

    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(alpha) & np.isfinite(scale)
    opaque = np.flatnonzero(finite & (alpha > OPAQUE))

    if len(opaque) < MIN_OBJECT_GAUSSIANS:
        raise ObjectIsolationError("Terlalu sedikit Gaussian untuk dianalisis.")

    camera_positions = np.array([c["position"] for c in cameras])

    # =========================
    # 1. PERKIRAAN POSISI OBJEK
    # =========================
    opaque_centrality = np.full(len(xyz), np.inf)
    opaque_centrality[opaque] = _centrality(xyz[opaque], cameras)
    seeds = opaque[opaque_centrality[opaque] <= np.percentile(opaque_centrality[opaque], 3)]
    center = np.median(xyz[seeds], axis=0)

    scene_scale = float(np.median(np.linalg.norm(camera_positions - center, axis=1)))
    if not np.isfinite(scene_scale) or scene_scale <= 0:
        raise ObjectIsolationError("Posisi kamera tidak valid.")

    voxel = VOXEL_SIZE * scene_scale
    distance = np.linalg.norm(xyz - center, axis=1)

    # =========================
    # 2. BIDANG ALAS
    # =========================
    near = opaque[distance[opaque] < PLANE_SEARCH_RADIUS * scene_scale]
    plane = _find_ground_plane(xyz[near], camera_positions, xyz[seeds], PLANE_THRESHOLD * scene_scale)

    if plane is not None:
        normal, offset, residual = plane
        height = xyz @ normal + offset
        # sedikit di atas kerutan/noise permukaan alas
        cut_high = max(2.0 * residual, 0.5 * PLANE_THRESHOLD * scene_scale)
        cut_low = 0.8 * residual
        up = normal

        # Di antara cut_low dan cut_high titik objek dan alas bercampur;
        # warnanya yang membedakan.
        # Sampel warna dari pinggiran frame, jauh dari objek, agar bagian
        # bawah objek tidak ikut dianggap warna alas.
        ground = near[np.abs(height[near]) < PLANE_THRESHOLD * scene_scale]
        ground = ground[opaque_centrality[ground] >= np.median(opaque_centrality[ground])]
        ground_like = _color_model(color[ground])(color)
        log(f"Bidang alas ditemukan ({len(ground):,} Gaussian alas).")
    else:
        height = np.full(len(xyz), np.inf)
        cut_high = cut_low = -np.inf
        ground_like = np.zeros(len(xyz), dtype=bool)
        # arah atas rata-rata kamera (COLMAP: y ke bawah)
        up = _normalize(-np.array([c["rotation"] for c in cameras])[:, :, 1].mean(axis=0))
        log("Bidang alas tidak ditemukan, hanya memisahkan cluster objek.")

    in_range = distance < OBJECT_SEARCH_RADIUS * scene_scale

    # =========================
    # 3. CLUSTER OBJEK
    # =========================
    # jelas di atas alas, atau dekat alas tapi warnanya bukan warna alas
    raised = (height > cut_high) | ((height > cut_low) & ~ground_like)

    above = np.flatnonzero(finite & (alpha > STRUCTURE_OPACITY) & raised & in_range)
    # benih hanya dari titik padat yang pasti bukan alas
    clear = (height[above] > cut_high) & (alpha[above] > OPAQUE)

    if clear.sum() < MIN_OBJECT_GAUSSIANS:
        raise ObjectIsolationError("Tidak ada objek di atas bidang alas.")

    centrality = _centrality(xyz[above], cameras)
    above_seeds = clear & (centrality <= np.percentile(centrality[clear], 5))

    keys = _voxel_keys(xyz[above], voxel)
    unique_keys, point_voxel = np.unique(keys, return_inverse=True)
    point_voxel = point_voxel.ravel()
    labels = _connected_components(unique_keys)
    point_label = labels[point_voxel]

    votes = np.bincount(point_label[above_seeds], minlength=labels.max() + 1)
    main = int(np.argmax(votes))
    chosen = np.flatnonzero(votes >= max(SECONDARY_CLUSTER_VOTES * votes[main], 1))

    object_points = above[np.isin(point_label, chosen)]
    object_voxels = unique_keys[np.isin(labels, chosen)]

    log(
        f"{labels.max() + 1} cluster di sekitar objek, "
        f"{len(chosen)} dipakai ({len(object_points):,} Gaussian permukaan)."
    )

    # =========================
    # 4. SEMUA GAUSSIAN OBJEK
    # =========================
    candidate = finite & in_range & (alpha > MIN_KEPT_OPACITY)

    # termasuk Gaussian transparan di dalam/di tepi voxel objek
    keep = candidate & raised & np.isin(_voxel_keys(xyz, voxel), _dilate(object_voxels))

    # Gaussian raksasa yang menjulur keluar objek
    extent = float(np.ptp(xyz[object_points], axis=0).max())
    keep &= scale < max(0.3 * extent, voxel)

    kept = int(keep.sum())
    if kept < MIN_OBJECT_GAUSSIANS:
        raise ObjectIsolationError("Objek yang tersisa terlalu kecil.")

    # =========================
    # SIMPAN
    # =========================
    solid = keep & (alpha > OPAQUE)
    solid_xyz = xyz[solid] if solid.sum() >= MIN_OBJECT_GAUSSIANS else xyz[keep]
    object_center = (solid_xyz.min(axis=0) + solid_xyz.max(axis=0)) / 2
    radius = float(np.percentile(np.linalg.norm(solid_xyz - object_center, axis=1), 99))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData(
        [PlyElement.describe(vertex.data[keep], "vertex")],
        text=data.text,
        byte_order=data.byte_order,
    ).write(str(output_path))

    with open(output_path.with_name(OBJECT_INFO_NAME), "w", encoding="utf-8") as f:
        json.dump({
            "source": ply_path.name,
            "center": object_center.tolist(),
            "up": up.tolist(),
            "radius": radius,
            "kept": kept,
            "total": len(xyz),
            "ground_plane": plane is not None,
            "version": ISOLATION_VERSION,
        }, f, indent=2)

    return IsolationResult(
        path=output_path,
        kept=kept,
        total=len(xyz),
        center=object_center,
        up=up,
        radius=radius,
        used_ground_plane=plane is not None,
    )


# =========================
# HELPERS
# =========================
def _load_cameras(cameras_json):

    cameras_json = Path(cameras_json)
    if not cameras_json.exists():
        raise ObjectIsolationError(f"cameras.json tidak ditemukan: {cameras_json}")

    try:
        with open(cameras_json, encoding="utf-8") as f:
            cameras = json.load(f)
    except (OSError, ValueError) as e:
        raise ObjectIsolationError(f"cameras.json tidak dapat dibaca: {e}")

    if len(cameras) < MIN_CAMERAS:
        raise ObjectIsolationError(
            f"Hanya {len(cameras)} kamera terekonstruksi, butuh minimal "
            f"{MIN_CAMERAS} untuk menemukan objek."
        )

    return sorted(cameras, key=lambda c: c.get("img_name", ""))


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _centrality(points, cameras):
    """
    Jarak rata-rata titik ke tengah frame (0 = tengah, 1 = tepi), di atas
    semua kamera. Objek yang direkam selalu berada di dekat tengah.
    """

    step = max(len(cameras) // MAX_CENTRALITY_CAMERAS, 1)
    total = np.zeros(len(points))
    count = 0

    for camera in cameras[::step]:
        local = (points - np.asarray(camera["position"])) @ np.asarray(camera["rotation"])
        depth = local[:, 2]
        safe = np.maximum(depth, 1e-6)
        u = camera["fx"] * local[:, 0] / safe / (camera["width"] / 2)
        v = camera["fy"] * local[:, 1] / safe / (camera["height"] / 2)
        d = np.minimum(np.hypot(u, v), 2.0)
        d[depth <= 0] = 2.0
        total += d
        count += 1

    return total / count


def _chromaticity_bins(colors):
    total = np.maximum(colors.sum(axis=1), 1e-6)
    chroma = colors[:, :2] / total[:, None]       # r, g (b = 1 - r - g)
    cells = np.clip((chroma * COLOR_BINS).astype(np.int64), 0, COLOR_BINS - 1)
    return cells[:, 0] * COLOR_BINS + cells[:, 1]


def _color_model(ground_colors):
    """
    Fungsi colors -> bool "warnanya seperti alas". Memakai kromatisitas,
    bukan RGB, agar bayangan di alas tetap dikenali sebagai alas.
    """

    if len(ground_colors) == 0:
        return lambda colors: np.zeros(len(colors), dtype=bool)

    histogram = np.bincount(_chromaticity_bins(ground_colors), minlength=COLOR_BINS ** 2)
    occupied = histogram.reshape(COLOR_BINS, COLOR_BINS) >= max(3, GROUND_COLOR_SHARE * len(ground_colors))

    # tetangga bin ikut, warna alas sedikit bervariasi
    grown = occupied.copy()
    grown[1:, :] |= occupied[:-1, :]
    grown[:-1, :] |= occupied[1:, :]
    grown[:, 1:] |= occupied[:, :-1]
    grown[:, :-1] |= occupied[:, 1:]
    grown = grown.ravel()

    def is_ground_colored(colors):
        dark = colors.max(axis=1) < SHADOW_LUMINANCE
        return dark | grown[_chromaticity_bins(colors)]

    return is_ground_colored


def _find_ground_plane(points, camera_positions, seed_points, threshold):
    """
    (normal, offset, residual) dengan kamera di sisi positif, atau None.

    Nilai tiap bidang = jumlah titiknya x (porsi benih objek di atasnya)^2.
    Bidang dengan titik terbanyak belum tentu alas: lapisan setinggi puncak
    objek, atau bidang miring di kain yang kusut, memotong objek sehingga
    benihnya tertinggal di bawah. Floater kecil di bawah lantai hanya sedikit
    menurunkan nilai lantai yang benar.
    """

    if len(points) < 3:
        return None

    rng = np.random.default_rng(0)

    sample = points
    if len(points) > RANSAC_SAMPLE:
        sample = points[rng.choice(len(points), RANSAC_SAMPLE, replace=False)]

    def cameras_above(normal, offset):
        return np.mean(camera_positions @ normal + offset > threshold) >= MIN_CAMERAS_ABOVE

    def seeds_below(normal, offset):
        margin = SEED_BELOW_MARGIN * threshold
        return float(np.mean(seed_points @ normal + offset < -margin))

    candidates = []

    for _ in range(RANSAC_ITERATIONS):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        offset = -normal @ a

        if np.mean(camera_positions @ normal + offset > 0) < 0.5:
            normal, offset = -normal, -offset
        if not cameras_above(normal, offset):
            continue

        count = int(np.sum(np.abs(sample @ normal + offset) < threshold))
        candidates.append((count, normal, offset))

    if not candidates:
        return None

    minimum = MIN_PLANE_SUPPORT * len(sample)

    # lapisan sejajar dari arah-arah terkuat
    candidates.sort(key=lambda c: -c[0])
    for _, normal, _ in candidates[:PARALLEL_SEARCH_NORMALS]:
        for offset in _parallel_layers(sample @ normal, threshold, minimum):
            if cameras_above(normal, offset):
                count = int(np.sum(np.abs(sample @ normal + offset) < threshold))
                candidates.append((count, normal, offset))

    candidates = [c for c in candidates if c[0] >= minimum]
    if not candidates:
        return None

    def score(candidate):
        count, normal, offset = candidate
        return count * (1 - seeds_below(normal, offset)) ** 2

    _, normal, offset = max(candidates, key=score)

    # perhalus dengan semua inlier, kecuali bila justru memotong objek
    inliers = points[np.abs(points @ normal + offset) < threshold]
    mean = inliers.mean(axis=0)
    refined = np.linalg.svd(inliers - mean, full_matrices=False)[2][2]
    if refined @ normal < 0:
        refined = -refined
    refined_offset = -refined @ mean

    if cameras_above(refined, refined_offset) and             seeds_below(refined, refined_offset) <= seeds_below(normal, offset) + 0.01:
        normal, offset = refined, refined_offset
        inliers = points[np.abs(points @ normal + offset) < threshold]

    residual = float(np.percentile(np.abs(inliers @ normal + offset), 90))
    return normal, offset, max(residual, 1e-9)


def _parallel_layers(heights, threshold, minimum):
    """Offset bidang untuk setiap puncak ketinggian setebal +-threshold."""

    low, high = np.percentile(heights, [0.5, 99.5])
    if not np.isfinite(low) or high <= low:
        return []

    width = max(threshold, (high - low) / MAX_HEIGHT_BINS)
    edges = np.arange(low, high + width, width)
    if len(edges) < 3:
        return []

    histogram = np.histogram(heights, bins=edges)[0]
    # jendela dua bin = lapisan setebal 2 x threshold, seperti hitungan inlier
    window = histogram[:-1] + histogram[1:]
    centers = edges[1:-1]

    layers = []
    for i in range(len(window)):
        left = window[i - 1] if i > 0 else -1
        right = window[i + 1] if i + 1 < len(window) else -1
        if window[i] >= minimum and window[i] >= left and window[i] > right:
            layers.append(-centers[i])
    return layers


# Voxel dikodekan menjadi satu int64 agar bisa dicari dengan np.isin
_KEY_BITS = 21
_KEY_BIAS = 1 << (_KEY_BITS - 1)


def _encode(cells):
    cells = np.clip(cells + _KEY_BIAS, 0, (1 << _KEY_BITS) - 1).astype(np.int64)
    return (cells[:, 0] << (2 * _KEY_BITS)) | (cells[:, 1] << _KEY_BITS) | cells[:, 2]


def _decode(keys):
    mask = (1 << _KEY_BITS) - 1
    return np.stack([
        (keys >> (2 * _KEY_BITS)) & mask,
        (keys >> _KEY_BITS) & mask,
        keys & mask,
    ], axis=1) - _KEY_BIAS


def _voxel_keys(points, voxel):
    return _encode(np.floor(points / voxel).astype(np.int64))


def _dilate(keys):
    """Kunci voxel ditambah semua tetangganya."""

    cells = _decode(np.unique(keys))
    return np.unique(_encode((cells[:, None, :] + _NEIGHBOURS[None, :, :]).reshape(-1, 3)))


def _connected_components(sorted_keys):
    """Label komponen untuk voxel terurut yang bersentuhan (26 tetangga)."""

    cells = _decode(sorted_keys)
    count = len(sorted_keys)

    # pasangan voxel bertetangga, dicari lewat pencarian biner
    pairs_a, pairs_b = [], []
    for offset in _NEIGHBOURS:
        if tuple(offset) <= (0, 0, 0):
            continue    # setiap pasangan cukup sekali
        neighbour = _encode(cells + offset)
        position = np.searchsorted(sorted_keys, neighbour)
        position = np.minimum(position, count - 1)
        found = sorted_keys[position] == neighbour
        pairs_a.append(np.flatnonzero(found))
        pairs_b.append(position[found])

    a = np.concatenate(pairs_a)
    b = np.concatenate(pairs_b)

    # union-find dengan perambatan label minimum sampai stabil
    labels = np.arange(count)
    while True:
        low = np.minimum(labels[a], labels[b])
        updated = labels.copy()
        np.minimum.at(updated, a, low)
        np.minimum.at(updated, b, low)
        updated = updated[updated]     # lompatan pointer mempercepat konvergensi
        if np.array_equal(updated, labels):
            break
        labels = updated

    return np.unique(labels, return_inverse=True)[1].ravel()
