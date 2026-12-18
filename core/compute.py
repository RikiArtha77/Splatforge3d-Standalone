"""
Mode komputasi aplikasi.

  Normal  butuh VGA NVIDIA (CUDA). Training dan preview berjalan di VGA.
  Lambat  hanya memakai CPU, untuk komputer/laptop tanpa VGA NVIDIA.
          Resolusi dan jumlah Gaussian dibatasi agar selesai dalam waktu wajar.

Deteksi VGA memanggil driver NVIDIA langsung, tanpa memuat torch, agar
jendela aplikasi tetap terbuka seketika.
"""

import ctypes
import importlib.util
import os
from dataclasses import dataclass, replace
from typing import Optional

from core.config import IS_FROZEN


NORMAL = "normal"
SLOW = "slow"

# PyTorch bawaan aplikasi dibangun untuk CUDA 11.8
MIN_CUDA_VERSION = 11080

CUDA_EXTENSIONS = ("diff_gaussian_rasterization", "simple_knn", "fused_ssim")


@dataclass(frozen=True)
class ComputeMode:
    key: str
    label: str
    device: str
    colmap_use_gpu: bool
    default_iterations: int
    default_save_every: int
    max_frame_size: int
    max_sift_features: int       # 0 = bawaan COLMAP
    max_train_image_side: int    # 0 = tanpa batas
    max_gaussians: int           # 0 = tanpa batas


MODES = {
    NORMAL: ComputeMode(
        key=NORMAL,
        label="Normal (VGA NVIDIA)",
        device="cuda",
        colmap_use_gpu=True,
        default_iterations=5000,
        default_save_every=2500,
        max_frame_size=1600,
        max_sift_features=0,
        max_train_image_side=1280,
        max_gaussians=0,
    ),
    SLOW: ComputeMode(
        key=SLOW,
        label="Lambat (CPU, tanpa VGA)",
        device="cpu",
        colmap_use_gpu=False,
        default_iterations=1500,
        default_save_every=500,
        max_frame_size=1000,
        max_sift_features=4096,
        max_train_image_side=360,
        max_gaussians=30000,
    ),
}


# =========================
# PRESET KUALITAS
# =========================
# Waktu training sebanding dengan jumlah piksel gambar latih x jumlah iterasi.
# Diukur pada RTX 3050 Laptop (6 GB), 95 frame: backward rasterizer memakan
# ~90% waktu per iterasi, 58 ms pada sisi 1280 px vs 89 ms pada 1585 px.
# COLMAP tetap memakai frame 1600 px, jadi akurasi kamera tidak berkurang;
# yang dibatasi hanya resolusi training.
FAST = "fast"
BALANCED = "balanced"
DETAIL = "detail"


@dataclass(frozen=True)
class QualityLevel:
    iterations: int
    train_side: int         # sisi terpanjang gambar latih (px), 0 = tanpa batas
    max_gaussians: int      # 0 = tanpa batas


@dataclass(frozen=True)
class QualityPreset:
    key: str
    label: str
    tooltip: str
    normal: QualityLevel
    slow: QualityLevel

    def level(self, mode):
        return self.slow if mode.key == SLOW else self.normal


QUALITY_PRESETS = {
    FAST: QualityPreset(
        key=FAST,
        label="Cepat",
        tooltip="Untuk mencoba video atau perangkat yang mudah panas. "
                "Kira-kira 2-3x lebih cepat dari Detail, detail halus sedikit berkurang.",
        normal=QualityLevel(iterations=3000, train_side=1024, max_gaussians=0),
        slow=QualityLevel(iterations=1000, train_side=300, max_gaussians=20000),
    ),
    BALANCED: QualityPreset(
        key=BALANCED,
        label="Seimbang (disarankan)",
        tooltip="Hasil tajam dengan waktu dan beban perangkat yang wajar. "
                "Cocok untuk sebagian besar arca.",
        normal=QualityLevel(iterations=5000, train_side=1280, max_gaussians=0),
        slow=QualityLevel(iterations=1500, train_side=360, max_gaussians=30000),
    ),
    DETAIL: QualityPreset(
        key=DETAIL,
        label="Detail",
        tooltip="Resolusi training penuh dan iterasi lebih banyak untuk hasil akhir "
                "katalog. Paling lama dan paling membebani VGA/CPU.",
        normal=QualityLevel(iterations=7000, train_side=1600, max_gaussians=0),
        slow=QualityLevel(iterations=2500, train_side=480, max_gaussians=50000),
    ),
}


def apply_quality(mode, preset):
    """ComputeMode dengan resolusi, batas Gaussian dan iterasi dari preset."""

    level = preset.level(mode)
    return replace(
        mode,
        default_iterations=level.iterations,
        default_save_every=max(100, level.iterations // 2),
        max_train_image_side=level.train_side,
        max_gaussians=level.max_gaussians,
    )


def training_schedule(iterations):
    """
    Argumen train.py yang menyesuaikan jadwal training dengan jumlah iterasi.

    Nilai bawaan Gaussian Splatting disetel untuk 30.000 iterasi. Pada run
    pendek (3.000-10.000) jadwal itu tidak pernah selesai: learning rate posisi
    hampir tidak turun (Gaussian masih "bergetar" saat disimpan), densifikasi
    berjalan sampai iterasi terakhir sehingga Gaussian baru tidak sempat
    dirapikan, dan SH derajat 3 baru aktif di iterasi 3.000. Di sini semua
    jadwal diskalakan proporsional; untuk 30.000 hasilnya sama dengan bawaan.
    """

    iterations = max(int(iterations), 100)

    def step(value):
        return max(100, int(round(value / 100.0)) * 100)

    densify_until = step(iterations * 0.5)
    densify_from = min(500, step(iterations * 0.05))
    # reset opasitas butuh waktu pulih; run sangat pendek dilewati saja
    opacity_reset = min(3000, max(1000, step(iterations * 0.2)))
    sh_interval = min(1000, max(50, iterations // 4))

    return [
        "--position_lr_max_steps", str(iterations),
        "--densify_from_iter", str(densify_from),
        "--densify_until_iter", str(densify_until),
        "--opacity_reset_interval", str(opacity_reset),
        "--sh_increase_interval", str(sh_interval),
    ]


@dataclass(frozen=True)
class GpuInfo:
    name: str
    memory_gb: float


# Alasan VGA NVIDIA tidak bisa dipakai, untuk pesan yang tepat ke pengguna
GPU_OK = ""
GPU_NO_DRIVER = "no_driver"      # tidak ada driver NVIDIA (tidak ada VGA NVIDIA)
GPU_OLD_DRIVER = "old_driver"    # driver ada, tapi terlalu lama untuk CUDA 11.8
GPU_NO_DEVICE = "no_device"      # driver ada, VGA tidak terbaca / nonaktif


@dataclass(frozen=True)
class GpuProbe:
    gpu: Optional[GpuInfo]
    issue: str = GPU_OK
    driver_cuda: int = 0         # versi CUDA yang didukung driver, mis. 12040; 0 = tidak diketahui


def _cuda_version_text(version):
    return f"{version // 1000}.{(version % 1000) // 10}"


def probe_gpu() -> GpuProbe:
    """Periksa VGA NVIDIA lewat driver, beserta alasannya bila tidak bisa dipakai."""

    try:
        cuda = ctypes.WinDLL("nvcuda.dll")
    except (OSError, AttributeError):
        return GpuProbe(None, GPU_NO_DRIVER)

    try:
        version = ctypes.c_int(0)
        if cuda.cuDriverGetVersion(ctypes.byref(version)) != 0:
            return GpuProbe(None, GPU_NO_DEVICE)
        if version.value < MIN_CUDA_VERSION:
            return GpuProbe(None, GPU_OLD_DRIVER, version.value)

        if cuda.cuInit(0) != 0:
            return GpuProbe(None, GPU_NO_DEVICE, version.value)

        count = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value < 1:
            return GpuProbe(None, GPU_NO_DEVICE, version.value)

        name = ctypes.create_string_buffer(256)
        if cuda.cuDeviceGetName(name, len(name), 0) != 0:
            return GpuProbe(None, GPU_NO_DEVICE, version.value)

        memory = ctypes.c_size_t(0)
        if cuda.cuDeviceTotalMem_v2(ctypes.byref(memory), 0) != 0:
            return GpuProbe(None, GPU_NO_DEVICE, version.value)

    except (OSError, AttributeError):
        return GpuProbe(None, GPU_NO_DEVICE)

    gpu = GpuInfo(name.value.decode(errors="replace"), memory.value / 1024 ** 3)
    return GpuProbe(gpu, GPU_OK, version.value)


def detect_gpu() -> Optional[GpuInfo]:
    """VGA NVIDIA pertama yang bisa dipakai PyTorch aplikasi ini, atau None."""

    return probe_gpu().gpu


def cuda_extensions_installed():
    """Saat dijalankan dari source, ekstensi CUDA mungkin belum dikompilasi setup.bat."""

    if IS_FROZEN:
        return True

    return all(importlib.util.find_spec(name) is not None for name in CUDA_EXTENSIONS)


def normal_mode_available(gpu):
    return gpu is not None and cuda_extensions_installed()


# =========================
# LAPORAN SISTEM
# =========================
# Ringkasan untuk pengguna: perangkat yang terdeteksi, fitur yang bisa dipakai
# dan yang dibatasi. Ditampilkan saat aplikasi pertama kali dibuka, setiap kali
# perangkat berubah (mis. driver NVIDIA baru dipasang), dan lewat menu Info Sistem.

class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def total_ram_gb():
    """RAM terpasang (GB), atau 0 bila tidak bisa dibaca."""

    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys / 1024 ** 3
    except (OSError, AttributeError):
        pass
    return 0.0


# Batas perangkat untuk saran preset kualitas
LOW_VRAM_GB = 4
DETAIL_VRAM_GB = 8
LOW_RAM_GB = 8
LOW_CPU_CORES = 4


@dataclass(frozen=True)
class SystemReport:
    key: str                  # berubah bila perangkat berubah, untuk menampilkan ulang
    normal: bool              # Mode Normal (VGA) tersedia
    title: str
    summary: str
    hardware: tuple           # baris (label, nilai)
    available: tuple          # fitur yang bisa dipakai
    limited: tuple            # fitur yang dibatasi / tidak tersedia
    advice: tuple             # saran untuk pengguna
    recommended_quality: str
    slow_reason: str          # satu kalimat untuk petunjuk di panel pengaturan


def _thousands(value):
    return f"{value:,}".replace(",", ".")


def _range(values, fmt=_thousands):
    low, high = min(values), max(values)
    return fmt(low) if low == high else f"{fmt(low)}–{fmt(high)}"


def _slow_reason(probe, extensions_ok):
    if probe.gpu is not None and not extensions_ok:
        return "Ekstensi CUDA belum dikompilasi, jalankan setup.bat untuk Mode Normal."
    if probe.issue == GPU_OLD_DRIVER:
        return (f"Driver NVIDIA terlalu lama (CUDA {_cuda_version_text(probe.driver_cuda)}), "
                "perbarui driver untuk Mode Normal.")
    if probe.issue == GPU_NO_DEVICE:
        return "Driver NVIDIA ada tetapi VGA tidak terbaca, Mode Normal tidak tersedia."
    return "VGA NVIDIA tidak terdeteksi, Mode Normal tidak tersedia."


def system_report(probe, extensions_ok, cpu_cores=None, ram_gb=None):
    from core.live_preview import TRAINING_INTERVAL_CPU, TRAINING_INTERVAL_GPU

    if cpu_cores is None:
        cpu_cores = os.cpu_count() or 0
    ram_gb = total_ram_gb() if ram_gb is None else ram_gb

    presets = QUALITY_PRESETS.values()
    normal_levels = [p.normal for p in presets]
    slow_levels = [p.slow for p in presets]
    slow_mode = MODES[SLOW]

    hardware = [
        ("Prosesor", f"{cpu_cores} thread" if cpu_cores else "tidak diketahui"),
        ("RAM", f"{ram_gb:.0f} GB" if ram_gb else "tidak diketahui"),
    ]
    if probe.gpu is not None:
        hardware.insert(0, ("VGA", f"{probe.gpu.name} ({probe.gpu.memory_gb:.0f} GB VRAM)"))
    elif probe.issue == GPU_NO_DRIVER:
        hardware.insert(0, ("VGA", "Tidak ada VGA NVIDIA / driver NVIDIA"))
    else:
        hardware.insert(0, ("VGA", "Driver NVIDIA terpasang, VGA tidak dapat dipakai"))
    if probe.driver_cuda:
        hardware.append(("Driver NVIDIA", f"mendukung CUDA {_cuda_version_text(probe.driver_cuda)}"))

    common = "Isolasi objek, Katalog arca dan viewer 3D"
    normal = probe.gpu is not None and extensions_ok
    advice = []

    if normal:
        vram = probe.gpu.memory_gb
        key = f"normal|{probe.gpu.name}|{vram:.0f}"
        title = "VGA NVIDIA terdeteksi"
        summary = (f"{probe.gpu.name} siap dipakai. Mode Normal aktif, "
                   "semua fitur SplatForge3D tersedia.")
        available = (
            "Training Gaussian Splatting di VGA (CUDA)",
            "COLMAP memakai VGA untuk ekstraksi dan pencocokan fitur",
            "Preset kualitas Cepat, Seimbang dan Detail "
            f"({_range([l.iterations for l in normal_levels])} iterasi)",
            f"Resolusi training {_range([l.train_side for l in normal_levels], str)} px, "
            "jumlah Gaussian tanpa batas",
            f"Live preview diperbarui tiap {TRAINING_INTERVAL_GPU:g} detik saat training",
            common,
            "Mode Lambat (CPU) tetap bisa dipilih bila VGA sedang dipakai aplikasi lain",
        )
        limited = ()

        if vram < LOW_VRAM_GB:
            recommended = FAST
            advice.append(f"VRAM {vram:.0f} GB tergolong kecil. Mulai dengan preset Cepat; "
                          "bila proses gagal karena memori VGA habis, pakai Mode Lambat (CPU).")
        else:
            recommended = BALANCED
            if vram >= DETAIL_VRAM_GB:
                advice.append("VRAM cukup besar, preset Detail aman dipakai untuk hasil akhir katalog.")
        advice.append("Pada laptop, colokkan charger saat training agar VGA bekerja penuh.")

    else:
        key = f"slow|{probe.issue or 'no_ext'}|{probe.driver_cuda}"
        title = "Mode CPU (Mode Lambat)"
        if probe.gpu is not None:
            reason = f"VGA {probe.gpu.name} terdeteksi, tetapi belum bisa dipakai."
        elif probe.issue == GPU_OLD_DRIVER:
            reason = "Driver VGA NVIDIA di komputer ini terlalu lama."
        elif probe.issue == GPU_NO_DEVICE:
            reason = "Driver NVIDIA terpasang, tetapi VGA-nya tidak terbaca."
        else:
            reason = "Komputer ini tidak memiliki VGA NVIDIA."
        summary = (f"{reason} SplatForge3D tetap bisa dipakai dalam Mode Lambat "
                   "yang hanya memakai CPU, dengan beberapa batasan.")
        available = (
            "Seluruh alur kerja: ekstraksi frame, COLMAP, training hingga model 3D (.ply)",
            "Preset kualitas Cepat, Seimbang dan Detail versi CPU",
            common,
        )
        limited = (
            "Mode Normal (VGA) tidak tersedia; training jauh lebih lama dibanding VGA",
            f"Resolusi training {_range([l.train_side for l in slow_levels], str)} px dan "
            f"maks. {_range([l.max_gaussians for l in slow_levels])} Gaussian, detail halus berkurang",
            f"Iterasi training {_range([l.iterations for l in slow_levels])}",
            f"Frame video maks. {slow_mode.max_frame_size} px dan "
            f"{_thousands(slow_mode.max_sift_features)} fitur per frame untuk COLMAP",
            f"Live preview diperbarui tiap {TRAINING_INTERVAL_CPU:g} detik",
        )

        if probe.gpu is not None and not extensions_ok:
            advice.append(f"VGA {probe.gpu.name} terdeteksi, tetapi ekstensi CUDA belum "
                          "dikompilasi. Jalankan setup.bat untuk mengaktifkan Mode Normal.")
        elif probe.issue == GPU_OLD_DRIVER:
            advice.append(f"Driver NVIDIA Anda hanya mendukung CUDA "
                          f"{_cuda_version_text(probe.driver_cuda)}, sedangkan Mode Normal butuh "
                          "CUDA 11.8 atau lebih baru. Perbarui driver dari nvidia.com lalu buka "
                          "ulang aplikasi.")
        elif probe.issue == GPU_NO_DEVICE:
            advice.append("Driver NVIDIA terpasang tetapi VGA tidak terbaca. Pastikan VGA tidak "
                          "dinonaktifkan di Device Manager, lalu buka ulang aplikasi.")
        else:
            advice.append("Mode Normal hanya mendukung VGA NVIDIA (GTX 10xx / RTX atau lebih baru). "
                          "VGA bawaan Intel atau AMD tidak dapat dipakai untuk training.")
            advice.append("Jika perangkat Anda punya VGA NVIDIA, pasang driver terbaru dari "
                          "nvidia.com lalu buka ulang aplikasi.")

        if (ram_gb and ram_gb < LOW_RAM_GB) or (cpu_cores and cpu_cores < LOW_CPU_CORES):
            recommended = FAST
            advice.append("Spesifikasi CPU/RAM terbatas, preset Cepat disarankan.")
        else:
            recommended = BALANCED
        advice.append("Pakai video yang pendek dan tutup aplikasi berat lain selama training "
                      "agar proses selesai lebih cepat.")

    return SystemReport(
        key=key,
        normal=normal,
        title=title,
        summary=summary,
        hardware=tuple(hardware),
        available=available,
        limited=limited,
        advice=tuple(advice),
        recommended_quality=recommended,
        slow_reason="" if normal else _slow_reason(probe, extensions_ok),
    )
