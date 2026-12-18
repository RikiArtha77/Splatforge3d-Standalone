"""
Pembagian progress bar 0-100 per tahap pipeline.

Setiap tahap mendapat potongan sebanding dengan perkiraan lamanya, sehingga
persentase di layar kira-kira sejalan dengan waktu. Sebelumnya COLMAP diberi
45% padahal hanya ~15% dari waktu proses, lalu bar "macet" lama di training.

Angka di bawah diukur dari pipeline.log nyata (Mode Normal, RTX 3050 Laptop,
~100 frame, 5000 iterasi). VGA lain mengubah lamanya, tetapi perbandingan
antartahap tetap mirip karena COLMAP dan training sama-sama memakai VGA.
"""

from core.compute import SLOW


FRAMES = "frames"
FEATURES = "features"
MATCHING = "matching"
MAPPER = "mapper"
UNDISTORT = "undistort"
TRAINING = "training"
OBJECT = "object"

ORDER = (FRAMES, FEATURES, MATCHING, MAPPER, UNDISTORT, TRAINING, OBJECT)

# Perkiraan detik tiap tahap persiapan (untuk ~100 frame)
PREP_SECONDS = {
    "normal": {FRAMES: 7, FEATURES: 6, MATCHING: 55, MAPPER: 35, UNDISTORT: 13},
    # SIFT dan matching di CPU jauh lebih lambat daripada di VGA
    SLOW: {FRAMES: 7, FEATURES: 25, MATCHING: 180, MAPPER: 45, UNDISTORT: 10},
}

# Detik per iterasi training pada sisi gambar acuan; berskala dengan jumlah piksel
SECONDS_PER_ITERATION = {
    "normal": (0.085, 1280),
    SLOW: (0.6, 360),
}
UNLIMITED_SIDE = 1600       # train.py mengecilkan gambar > 1,6K ke 1,6K
OBJECT_SECONDS = 3


def estimate_seconds(mode, iterations, isolate_object=True):
    """{tahap: perkiraan detik} untuk mode dan jumlah iterasi ini."""

    key = SLOW if mode.key == SLOW else "normal"
    seconds = dict(PREP_SECONDS[key])

    per_iteration, reference_side = SECONDS_PER_ITERATION[key]
    side = mode.max_train_image_side or UNLIMITED_SIDE
    seconds[TRAINING] = max(int(iterations), 1) * per_iteration * (side / reference_side) ** 2

    if isolate_object:
        seconds[OBJECT] = OBJECT_SECONDS

    return seconds


def stage_plan(mode, iterations, isolate_object=True):
    """
    {tahap: (awal, akhir)} dalam persen. Setiap tahap minimal 1%, batasnya
    bilangan bulat dan tahap terakhir selalu berakhir di 100.
    """

    seconds = estimate_seconds(mode, iterations, isolate_object)
    stages = [name for name in ORDER if name in seconds]
    total = sum(seconds.values())

    ends, running = [], 0.0
    for name in stages:
        running += seconds[name]
        ends.append(round(running / total * 100))

    count = len(stages)
    for i in range(count):
        low = (ends[i - 1] if i else 0) + 1
        high = 100 - (count - 1 - i)
        ends[i] = min(max(ends[i], low), high)
    ends[-1] = 100

    plan, start = {}, 0
    for name, end in zip(stages, ends):
        plan[name] = (start, end)
        start = end

    return plan


def tracker_stages(plan):
    """Tahap ringkas untuk StageTracker: [(label, awal, akhir)]."""

    stages = [
        ("Frame", *plan[FRAMES]),
        ("COLMAP", plan[FEATURES][0], plan[UNDISTORT][1]),
        ("Training", *plan[TRAINING]),
    ]
    if OBJECT in plan:
        stages.append(("Objek", *plan[OBJECT]))
    return stages
