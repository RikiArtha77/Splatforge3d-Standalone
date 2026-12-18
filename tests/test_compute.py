import ctypes

import pytest

import core.compute as compute
from core.compute import (
    BALANCED,
    DETAIL,
    FAST,
    GPU_NO_DEVICE,
    GPU_NO_DRIVER,
    GPU_OK,
    GPU_OLD_DRIVER,
    MODES,
    NORMAL,
    QUALITY_PRESETS,
    SLOW,
    GpuInfo,
    GpuProbe,
    apply_quality,
    system_report,
    training_schedule,
)


def option(arguments, name):
    return int(arguments[arguments.index(name) + 1])


class TestTrainingSchedule:

    def test_30000_matches_gaussian_defaults(self):
        args = training_schedule(30000)
        assert option(args, "--position_lr_max_steps") == 30000
        assert option(args, "--densify_from_iter") == 500
        assert option(args, "--densify_until_iter") == 15000
        assert option(args, "--opacity_reset_interval") == 3000
        assert option(args, "--sh_increase_interval") == 1000

    def test_short_run_is_scaled(self):
        args = training_schedule(3000)
        assert option(args, "--densify_until_iter") == 1500
        assert option(args, "--densify_from_iter") == 200
        assert option(args, "--opacity_reset_interval") == 1000
        assert option(args, "--sh_increase_interval") == 750

    def test_tiny_value_is_clamped(self):
        assert option(training_schedule(10), "--position_lr_max_steps") == 100


class TestQualityPresets:

    @pytest.mark.parametrize("preset_key", [FAST, BALANCED, DETAIL])
    @pytest.mark.parametrize("mode_key", [NORMAL, SLOW])
    def test_apply_quality(self, preset_key, mode_key):
        preset = QUALITY_PRESETS[preset_key]
        mode = apply_quality(MODES[mode_key], preset)
        level = preset.level(MODES[mode_key])

        assert mode.key == mode_key
        assert mode.default_iterations == level.iterations
        assert mode.default_save_every == level.iterations // 2
        assert mode.max_train_image_side == level.train_side
        assert mode.max_gaussians == level.max_gaussians

    def test_level_uses_slow_values_for_cpu(self):
        preset = QUALITY_PRESETS[BALANCED]
        assert preset.level(MODES[SLOW]) is preset.slow
        assert preset.level(MODES[NORMAL]) is preset.normal


# =========================================================
# Deteksi VGA (driver NVIDIA palsu)
# =========================================================

class FakeCuda:
    """Meniru fungsi nvcuda.dll yang dipanggil probe_gpu."""

    def __init__(self, version=12040, fail=None, count=1):
        self.version = version
        self.fail = fail or set()
        self.count = count

    def _result(self, name):
        return 1 if name in self.fail else 0

    def cuDriverGetVersion(self, ref):
        ref._obj.value = self.version
        return self._result("version")

    def cuInit(self, flags):
        return self._result("init")

    def cuDeviceGetCount(self, ref):
        ref._obj.value = self.count
        return self._result("count")

    def cuDeviceGetName(self, buffer, size, device):
        buffer.value = b"NVIDIA GeForce RTX 3050 Laptop GPU"
        return self._result("name")

    def cuDeviceTotalMem_v2(self, ref, device):
        ref._obj.value = 6 * 1024 ** 3
        return self._result("memory")


@pytest.fixture
def driver(monkeypatch):
    def install(cuda):
        def fake_windll(name):
            if cuda is None:
                raise OSError("nvcuda.dll tidak ada")
            return cuda
        monkeypatch.setattr(ctypes, "WinDLL", fake_windll, raising=False)
    return install


class TestProbeGpu:

    def test_working_gpu(self, driver):
        driver(FakeCuda())

        probe = compute.probe_gpu()

        assert probe.issue == GPU_OK
        assert probe.gpu.name == "NVIDIA GeForce RTX 3050 Laptop GPU"
        assert probe.gpu.memory_gb == pytest.approx(6)
        assert probe.driver_cuda == 12040
        assert compute.detect_gpu() == probe.gpu

    def test_no_driver(self, driver):
        driver(None)
        assert compute.probe_gpu() == GpuProbe(None, GPU_NO_DRIVER)

    def test_old_driver(self, driver):
        driver(FakeCuda(version=10020))
        assert compute.probe_gpu() == GpuProbe(None, GPU_OLD_DRIVER, 10020)

    @pytest.mark.parametrize("cuda", [
        FakeCuda(fail={"version"}),
        FakeCuda(fail={"init"}),
        FakeCuda(count=0),
        FakeCuda(fail={"name"}),
        FakeCuda(fail={"memory"}),
    ])
    def test_device_not_usable(self, driver, cuda):
        driver(cuda)
        probe = compute.probe_gpu()
        assert probe.gpu is None
        assert probe.issue == GPU_NO_DEVICE

    def test_cuda_version_text(self):
        assert compute._cuda_version_text(11080) == "11.8"
        assert compute._cuda_version_text(12040) == "12.4"


class TestNormalModeAvailable:

    def test_needs_gpu(self):
        assert not compute.normal_mode_available(None)

    def test_frozen_build_has_extensions(self, monkeypatch):
        monkeypatch.setattr(compute, "IS_FROZEN", True)
        assert compute.cuda_extensions_installed()
        assert compute.normal_mode_available(GpuInfo("RTX", 6))

    def test_source_checks_extensions(self, monkeypatch):
        monkeypatch.setattr(compute, "IS_FROZEN", False)
        monkeypatch.setattr(compute.importlib.util, "find_spec", lambda name: None)
        assert not compute.cuda_extensions_installed()

    def test_total_ram_is_number(self):
        assert compute.total_ram_gb() >= 0


# =========================================================
# Laporan sistem
# =========================================================

def gpu_probe(vram=6.0):
    return GpuProbe(GpuInfo("RTX Uji", vram), GPU_OK, 12040)


class TestSystemReport:

    def test_normal_mode(self):
        report = system_report(gpu_probe(6), True, cpu_cores=16, ram_gb=16)

        assert report.normal
        assert report.title == "VGA NVIDIA terdeteksi"
        assert report.recommended_quality == BALANCED
        assert report.limited == ()
        assert report.slow_reason == ""
        assert ("VGA", "RTX Uji (6 GB VRAM)") in report.hardware
        assert ("Driver NVIDIA", "mendukung CUDA 12.4") in report.hardware

    def test_small_vram_recommends_fast(self):
        report = system_report(gpu_probe(2), True, cpu_cores=8, ram_gb=16)
        assert report.recommended_quality == FAST

    def test_big_vram_mentions_detail(self):
        report = system_report(gpu_probe(12), True, cpu_cores=8, ram_gb=32)
        assert any("preset Detail aman" in line for line in report.advice)

    def test_key_changes_with_hardware(self):
        a = system_report(gpu_probe(6), True, cpu_cores=8, ram_gb=16)
        b = system_report(gpu_probe(12), True, cpu_cores=8, ram_gb=16)
        assert a.key != b.key

    @pytest.mark.parametrize("probe, extensions, reason, advice", [
        (gpu_probe(), False, "Ekstensi CUDA belum dikompilasi", "setup.bat"),
        (GpuProbe(None, GPU_OLD_DRIVER, 10020), True, "CUDA 10.2", "Perbarui driver"),
        (GpuProbe(None, GPU_NO_DEVICE, 12040), True, "VGA tidak terbaca", "Device Manager"),
        (GpuProbe(None, GPU_NO_DRIVER), True, "tidak terdeteksi", "Intel atau AMD"),
    ])
    def test_slow_mode_reasons(self, probe, extensions, reason, advice):
        report = system_report(probe, extensions, cpu_cores=8, ram_gb=16)

        assert not report.normal
        assert report.title == "Mode CPU (Mode Lambat)"
        assert reason in report.slow_reason
        assert any(advice in line for line in report.advice)
        assert report.limited
        assert report.recommended_quality == BALANCED

    @pytest.mark.parametrize("cores, ram", [(2, 16), (8, 4)])
    def test_weak_cpu_recommends_fast(self, cores, ram):
        report = system_report(GpuProbe(None, GPU_NO_DRIVER), True, cpu_cores=cores, ram_gb=ram)
        assert report.recommended_quality == FAST

    def test_unknown_hardware(self, monkeypatch):
        monkeypatch.setattr(compute.os, "cpu_count", lambda: None)
        monkeypatch.setattr(compute, "total_ram_gb", lambda: 0.0)

        report = system_report(GpuProbe(None, GPU_NO_DRIVER), True)

        assert ("Prosesor", "tidak diketahui") in report.hardware
        assert ("RAM", "tidak diketahui") in report.hardware

    def test_ranges(self):
        assert compute._range([1000, 3000]) == "1.000–3.000"
        assert compute._range([5, 5]) == "5"
