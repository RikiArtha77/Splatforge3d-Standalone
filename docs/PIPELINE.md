# SplatForge3D — Cara Kerja Framework dan Pipeline

Dokumen ini menjelaskan cara SplatForge3D mengubah **sebuah video** menjadi
**model 3D Gaussian Splatting** (`.ply`): lapisan kodenya, urutan eksekusi,
detail setiap tahap, dan cara aplikasi dibangun serta di-update.

> Versi aplikasi saat dokumen ini ditulis: `1.1.0` (`core/version.py`).
> Angka dan konstanta di bawah diambil langsung dari kode. Jika kode berubah,
> sumber kebenarannya tetap kode.

---

## Daftar Isi

1. [Gambaran Umum](#1-gambaran-umum)
   - [1.1 Alur Pipeline Langkah demi Langkah](#11-alur-pipeline-langkah-demi-langkah)
   - [1.2 Kenapa urutannya harus seperti ini](#12-kenapa-urutannya-harus-seperti-ini)
   - [1.3 Siapa yang menjalankan setiap langkah di kode](#13-siapa-yang-menjalankan-setiap-langkah-di-kode)
2. [Arsitektur Berlapis](#2-arsitektur-berlapis)
3. [Struktur Folder](#3-struktur-folder)
4. [Alur Eksekusi dari Tombol "Mulai Proses"](#4-alur-eksekusi-dari-tombol-mulai-proses)
5. [Folder Proyek (Output)](#5-folder-proyek-output)
6. [Tahap 1 — FFmpeg: Ekstraksi Frame](#6-tahap-1--ffmpeg-ekstraksi-frame)
7. [Tahap 2 — COLMAP: Rekonstruksi Kamera](#7-tahap-2--colmap-rekonstruksi-kamera)
8. [Tahap 3 — Training Gaussian Splatting](#8-tahap-3--training-gaussian-splatting)
9. [Tahap 4 — Isolasi Objek Utama](#9-tahap-4--isolasi-objek-utama)
10. [Mode Komputasi dan Preset Kualitas](#10-mode-komputasi-dan-preset-kualitas)
11. [Progress, Status, dan Log](#11-progress-status-dan-log)
12. [Preview Langsung (Live Preview)](#12-preview-langsung-live-preview)
13. [Pembatalan dan Penanganan Error](#13-pembatalan-dan-penanganan-error)
14. [Viewer 3D](#14-viewer-3d)
15. [Katalog: Arca Nusantara dan Koleksi Saya](#15-katalog-arca-nusantara-dan-koleksi-saya)
16. [Build, Installer, dan Update Otomatis](#16-build-installer-dan-update-otomatis)
17. [Modifikasi terhadap Gaussian Splatting Asli](#17-modifikasi-terhadap-gaussian-splatting-asli)
18. [Menjalankan dari Source](#18-menjalankan-dari-source)
19. [Ringkasan Konstanta Penting](#19-ringkasan-konstanta-penting)

---

## 1. Gambaran Umum

SplatForge3D adalah aplikasi desktop Windows (PyQt6) yang membungkus tiga
alat rekonstruksi 3D menjadi satu proses otomatis:

```
 Video (.mp4/.mov/...)
   │
   ▼
 ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐   ┌──────────────────┐
 │ 1. FFmpeg    │──▶│ 2. COLMAP (SfM)  │──▶│ 3. Gaussian        │──▶│ 4. Isolasi objek │
 │ frame tajam  │   │ pose kamera +    │   │    Splatting train │   │ (opsional)       │
 │ input/*.png  │   │ titik sparse     │   │ point_cloud.ply    │   │ object.ply       │
 └──────────────┘   └──────────────────┘   └────────────────────┘   └──────────────────┘
                                                                              │
                                                                              ▼
                                                                 Viewer 3D di aplikasi
```

| Tahap | Alat | Input | Output |
|---|---|---|---|
| Ekstraksi frame | `tools/ffmpeg/ffmpeg.exe` | video | `input/frame_00001.png`, ... |
| Structure-from-Motion | `tools/colmap/colmap.exe` | frame | pose kamera + titik 3D sparse, gambar ter-*undistort* |
| Training | `tools/gaussian/train.py` (PyTorch) | gambar + model COLMAP | `output/point_cloud/iteration_N/point_cloud.ply` |
| Isolasi objek | `core/object_isolation.py` (numpy) | `point_cloud.ply` + `cameras.json` | `object.ply` + `object.json` |

Aplikasi juga punya dua fitur di luar pipeline: **katalog** dan **update
otomatis** dari GitHub Releases. Katalog terdiri atas dua bagian:

- **Arca Nusantara**: galeri model 3D resmi bawaan aplikasi, hanya dapat
  diubah developer.
- **Koleksi Saya**: model 3D milik pengguna sendiri, yang bisa ditambahkan
  langsung dari hasil proses lalu dibuka lagi kapan saja.

### 1.1 Alur Pipeline Langkah demi Langkah

Berikut rantai lengkapnya, dari video sampai model 3D. Setiap kotak adalah satu
langkah. Panah menunjukkan **data apa yang diserahkan** ke langkah berikutnya.

```
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │  VIDEO  (arca.mp4, misalnya 60 detik, 1080p)                                │
 └─────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
 ╔═════════════════════════════════════════════════════════════════════════════╗
 ║  TAHAP 1 · FFmpeg — "Video dipecah menjadi foto"                            ║
 ╠═════════════════════════════════════════════════════════════════════════════╣
 ║  1a. Decode video, ambil kandidat frame 3× lebih rapat dari FPS             ║
 ║      (FPS 2 → 6 kandidat/detik), kecilkan ke sisi maks 1600 px              ║
 ║  1b. Buat salinan abu-abu 640 px, ukur ketajaman tiap kandidat              ║
 ║      (variance of Laplacian)                                                ║
 ║  1c. Dari tiap 3 kandidat, simpan 1 yang paling tajam                       ║
 ╚═════════════════════════════════════════════════════════════════════════════╝
        │   input/frame_00001.png … frame_00120.png   (±120 foto tajam)
        ▼
 ╔═════════════════════════════════════════════════════════════════════════════╗
 ║  TAHAP 2 · COLMAP — "Dari foto, cari posisi kamera dan bentuk kasar 3D"     ║
 ╠═════════════════════════════════════════════════════════════════════════════╣
 ║  2a. feature_extractor   cari titik khas (SIFT) di setiap foto              ║
 ║                          → database.db: ribuan keypoint per foto            ║
 ║  2b. matcher             cocokkan titik khas antar-foto                     ║
 ║      (exhaustive ≤150    → database.db: pasangan foto + titik yang sama     ║
 ║       foto, sequential                                                      ║
 ║       bila lebih)                                                           ║
 ║  2c. mapper (SfM)        triangulasi: hitung posisi & arah setiap kamera    ║
 ║                          + koordinat 3D titik yang cocok, lalu bundle       ║
 ║                          adjustment                                         ║
 ║                          → distorted/sparse/0/ (kamera OPENCV berdistorsi)  ║
 ║  2d. image_undistorter   luruskan distorsi lensa, ubah kamera ke PINHOLE    ║
 ║                          → images/*.png  +  sparse/0/                       ║
 ╚═════════════════════════════════════════════════════════════════════════════╝
        │   images/          foto yang sudah lurus
        │   sparse/0/cameras.bin   intrinsik kamera (fx, fy, cx, cy)
        │   sparse/0/images.bin    pose tiap foto (rotasi + posisi)
        │   sparse/0/points3D.bin  awan titik sparse (±10–50 ribu titik berwarna)
        ▼
 ╔═════════════════════════════════════════════════════════════════════════════╗
 ║  TAHAP 3 · Gaussian Splatting (train.py) — "Titik kasar dilatih jadi 3D"    ║
 ╠═════════════════════════════════════════════════════════════════════════════╣
 ║  3a. Inisialisasi   setiap titik points3D.bin menjadi satu Gaussian         ║
 ║                     (posisi, warna, ukuran dari jarak ke tetangga)          ║
 ║  3b. Loop N iterasi (bawaan 5.000):                                         ║
 ║        pilih 1 foto acak → render Gaussian dari pose kamera foto itu        ║
 ║        → bandingkan dengan foto asli (L1 + SSIM) → backward → update        ║
 ║  3c. Densifikasi    Gaussian di area kurang detail di-clone / di-split,     ║
 ║                     yang transparan atau terlalu besar dibuang              ║
 ║  3d. Simpan         setiap "Simpan tiap" iterasi dan di iterasi terakhir    ║
 ╚═════════════════════════════════════════════════════════════════════════════╝
        │   output/point_cloud/iteration_5000/point_cloud.ply
        │        (ratusan ribu Gaussian: posisi, skala, rotasi, opasitas, warna SH)
        │   output/cameras.json   (pose kamera dalam format JSON)
        ▼
 ╔═════════════════════════════════════════════════════════════════════════════╗
 ║  TAHAP 4 · Isolasi objek (opsional) — "Buang lantai, dinding, noise"        ║
 ╠═════════════════════════════════════════════════════════════════════════════╣
 ║  4a. Benih objek    Gaussian yang paling sering di tengah frame kamera      ║
 ║  4b. Bidang alas    cari lantai/meja dengan RANSAC, buang yang di bawahnya  ║
 ║  4c. Cluster        kelompokkan per voxel, simpan cluster yang memuat benih ║
 ║  4d. Bagian bawah   pertahankan bagian objek yang warnanya beda dari alas   ║
 ╚═════════════════════════════════════════════════════════════════════════════╝
        │   output/point_cloud/iteration_5000/object.ply  +  object.json
        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │  VIEWER 3D  — model dirender (GPU/CPU), bisa diputar, digeser, di-zoom      │
 └─────────────────────────────────────────────────────────────────────────────┘
```

> Angka contoh (60 detik, ±120 foto, 5.000 iterasi) hanya ilustrasi. Jumlah
> foto = durasi × FPS, dan jumlah titik/Gaussian tergantung isi video.

### 1.2 Kenapa urutannya harus seperti ini

Setiap alat membutuhkan sesuatu yang hanya bisa dihasilkan alat sebelumnya:

| Serah-terima | Yang diserahkan | Kenapa dibutuhkan |
|---|---|---|
| **Video → FFmpeg** | file video | COLMAP dan Gaussian Splatting hanya bekerja dengan **gambar diam**, bukan video. |
| **FFmpeg → COLMAP** | foto tajam `input/*.png` | COLMAP mencari titik yang sama di banyak foto. Foto blur membuat titik khas tidak terdeteksi dan matching gagal. Karena itu FFmpeg memilih frame paling tajam. |
| **COLMAP → Gaussian** | foto lurus + **pose kamera** + **awan titik sparse** | Gaussian Splatting tidak bisa menebak dari mana setiap foto diambil. Ia perlu pose kamera agar bisa merender dari sudut yang sama lalu membandingkannya dengan foto asli. Awan titik sparse menjadi titik awal Gaussian. Rasterizer-nya juga hanya menerima kamera PINHOLE, sehingga langkah undistort wajib. |
| **Gaussian → Isolasi** | `point_cloud.ply` + `cameras.json` | Hasil training memuat seluruh scene. Isolasi memakai posisi kamera untuk menebak benda yang menjadi fokus perekaman. |
| **Isolasi → Viewer** | `object.ply` + `object.json` | `object.json` berisi pusat, arah atas, dan radius objek untuk kamera putar (*turntable*) di viewer. |

### 1.3 Siapa yang menjalankan setiap langkah di kode

```
core/pipeline.py : Pipeline.run()
   │
   ├─▶ services/ffmpeg_service.py : FFmpegService.extract_frames()        → ffmpeg.exe
   │
   ├─▶ services/colmap_service.py : ColmapService.run_colmap()
   │        ├─ feature_extractor                                          → colmap.exe
   │        ├─ exhaustive_matcher / sequential_matcher                    → colmap.exe
   │        ├─ mapper  (+ _best_model() memilih model terbaik)            → colmap.exe
   │        └─ image_undistorter (+ pindahkan ke sparse/0/)               → colmap.exe
   │
   ├─▶ services/gs_service.py : GaussianService.train()                   → train.py
   │                                                     (atau SplatForge3DWorker.exe)
   │
   └─▶ core/object_isolation.py : isolate_main_object()                   (numpy, in-process)
```

Ketiga alat pertama dijalankan sebagai **proses terpisah** oleh
`services/process.py: ProcessRunner`. Output mereka dibaca baris per baris
untuk progress bar dan log. Isolasi objek berjalan langsung di proses aplikasi.
Detail setiap langkah ada di bagian 6–9.

---

## 2. Arsitektur Berlapis

Kode dibagi menjadi empat lapisan. Ketergantungan hanya mengalir ke bawah:
`app` → `core` → `services` → `tools`. Lapisan `core` dan `services` tidak
mengimpor PyQt, sehingga pipeline bisa dijalankan tanpa GUI.

```
┌─────────────────────────────────────────────────────────────────────────┐
│ app/          LAPISAN GUI (PyQt6)                                       │
│   main.py              entry point, mutex, QApplication                 │
│   window.py            MainWindow: form pengaturan, tombol, hasil       │
│   workers/             QThread: pipeline, isolasi, update               │
│   live_preview.py      menerima PreviewUpdate → viewer                  │
│   viewer/              SplatViewer (widget) + SplatRenderer (rasterizer)│
│   catalog_page.py      halaman Katalog: Arca Nusantara + Koleksi Saya   │
│   collection_dialog.py dialog tambah/ubah model Koleksi Saya            │
│   gaussian_worker.py   entry point SplatForge3DWorker.exe (build beku)  │
├─────────────────────────────────────────────────────────────────────────┤
│ core/         LOGIKA DOMAIN (tanpa Qt)                                  │
│   pipeline.py          orkestrator: Pipeline.run() + Reporter           │
│   compute.py           mode Normal/Lambat, preset kualitas, deteksi GPU │
│   progress.py          pembagian progress bar per tahap                 │
│   project.py           layout folder proyek                             │
│   object_isolation.py  algoritma pemisahan objek                        │
│   live_preview.py      snapshot COLMAP → ply preview                    │
│   catalog.py           katalog resmi: arca.json + pemeriksa segel       │
│   user_catalog.py      Koleksi Saya: tambah, ubah, hapus, daftar hasil  │
│   config.py, version.py                                                 │
├─────────────────────────────────────────────────────────────────────────┤
│ services/     PEMBUNGKUS ALAT EKSTERNAL                                 │
│   process.py           ProcessRunner: subprocess + streaming + cancel   │
│   ffmpeg_service.py    ekstraksi frame + seleksi frame tajam            │
│   colmap_service.py    4 perintah COLMAP + fallback GPU→CPU             │
│   gs_service.py        merakit perintah train.py, mem-parsing output    │
│   update_service.py    cek/unduh/verifikasi/pasang update               │
├─────────────────────────────────────────────────────────────────────────┤
│ tools/        BINARI & SKRIP PIHAK KETIGA                               │
│   ffmpeg/   colmap/ (+ DLL)   gaussian/ (fork graphdeco-inria, dimodif) │
└─────────────────────────────────────────────────────────────────────────┘
```

### Prinsip desain yang dipakai di seluruh kode

- **Setiap alat berat berjalan sebagai proses terpisah.** FFmpeg, COLMAP, dan
  training dijalankan lewat `subprocess`, bukan diimpor. Crash atau kehabisan
  memori di sana tidak menjatuhkan GUI, dan pembatalan cukup dengan
  `process.kill()`.
- **Komunikasi lewat stdout.** Proses anak tidak punya API ke aplikasi. Layanan
  membaca output baris per baris dan mencocokkannya dengan regex (progress
  tqdm, `Processed file [i/n]`, `Registering image #`, baris `[PREVIEW]`).
- **GUI tidak pernah menunggu.** Pipeline berjalan di `QThread`
  (`PipelineWorker`). Render 3D berjalan di thread sendiri (`_RenderWorker`).
  Data dikirim ke GUI lewat sinyal Qt.
- **Callback, bukan ketergantungan pada Qt.** `core.pipeline.Pipeline.run()`
  menerima fungsi `log_callback`, `progress_callback`, `status_callback`,
  `preview_callback`. Worker Qt hanya meneruskan `signal.emit` ke sana.

---

## 3. Struktur Folder

```
SplatForgeV2/
├── app/                  GUI (lihat bagian 2)
├── core/                 logika domain
├── services/             pembungkus alat eksternal
├── utils/                file_manager.py, logger.py (utilitas lama, tidak dipakai pipeline)
├── tools/
│   ├── ffmpeg/           ffmpeg.exe, ffprobe.exe
│   ├── colmap/           colmap.exe + seluruh DLL yang dibutuhkannya (CUDA 12 runtime, Qt6, Ceres, ...)
│   └── gaussian/         Gaussian Splatting (Inria) + modifikasi SplatForge
│       └── submodules/   diff-gaussian-rasterization, simple-knn, fused-ssim (ekstensi CUDA)
├── catalog/              arca.json, covers/, models/<id>/  (katalog resmi, hanya developer)
├── installer/            skrip Inno Setup (penuh + patch)
├── docs/                 dokumentasi (file ini + .docx)
├── main.spec             konfigurasi PyInstaller (2 exe)
├── build.py              pembuat rilis penuh / patch
├── setup.bat / run.bat   setup & jalankan dari source
└── requirements.txt      dependensi Python 3.10 (torch 2.7.1+cu118, PyQt6, ...)
```

Lokasi data yang ditulis (`core/config.py`):

| Kondisi | `WORKSPACE_DIR` |
|---|---|
| Variabel `SPLATFORGE_WORKSPACE` diisi | nilai variabel itu |
| Aplikasi terpasang (frozen) | `%USERPROFILE%\Documents\SplatForge3D` |
| Dijalankan dari source | `<repo>/workspace` |

Isi `WORKSPACE_DIR`:

| Folder | Isi |
|---|---|
| `projects/` | satu folder per proses pipeline (bagian 5) |
| `koleksi/` | model Koleksi Saya (`USER_CATALOG_DIR`, bagian 15.3) |

Sumber daya baca-saja (`tools/`, `catalog/`) dibaca dari `BASE_DIR`, yaitu
`sys._MEIPASS` pada build beku atau root repo saat dari source.

---

## 4. Alur Eksekusi dari Tombol "Mulai Proses"

```
 Pengguna                MainWindow (GUI thread)         PipelineWorker (QThread)       Proses eksternal
    │  klik Mulai             │                                 │                              │
    ├────────────────────────▶│ start_pipeline()                │                              │
    │                         │  mode = apply_quality(...)      │                              │
    │                         │  plan = stage_plan(...)         │                              │
    │                         │  live_preview.start()           │                              │
    │                         │  worker = PipelineWorker(...)   │                              │
    │                         │  sambungkan sinyal ─────────────┤                              │
    │                         │  worker.start() ───────────────▶│ run()                        │
    │                         │                                 │  Pipeline.run(...)           │
    │                         │                                 │   Project.create()           │
    │                         │                                 │   FFmpegService ────────────▶│ ffmpeg.exe
    │                         │◀── log/progress/status/preview ─┤◀─────── stdout ──────────────┤
    │                         │                                 │   ColmapService ────────────▶│ colmap.exe ×4
    │                         │◀── ... ─────────────────────────┤◀─────── stdout ──────────────┤
    │                         │                                 │   GaussianService ──────────▶│ train.py / Worker.exe
    │                         │◀── ... ─────────────────────────┤◀─────── stdout ──────────────┤
    │                         │                                 │   isolate_main_object()      │
    │                         │◀── finished_signal(ok,msg,ply) ─┤                              │
    │                         │ pipeline_finished() → show_result(ply) → viewer.load_ply()     │
```

Urutan konkret di kode:

1. **`app/window.py: MainWindow.start_pipeline()`**
   - Membaca FPS, iterasi, "simpan tiap", toggle *Objek utama saja*,
     toggle *Preview langsung*, nama folder.
   - `current_mode()` menggabungkan mode komputasi (Normal/Lambat) dengan
     preset kualitas lewat `core.compute.apply_quality()`.
   - `core.progress.stage_plan()` menghitung rentang persen setiap tahap.
   - Membuat `PipelineWorker`, menyambungkan `log_signal`, `progress_signal`,
     `status_signal`, `preview_signal`, `finished_signal`, lalu `start()`.
2. **`app/workers/pipeline_worker.py: PipelineWorker.run()`** memanggil
   `Pipeline.run()` dan menerjemahkan hasilnya ke `finished_signal`:
   - sukses → `(True, "Gaussian pipeline finished.", path_ply)`
   - `PipelineCancelled` → `(False, "Pipeline cancelled.", "")`
   - `PipelineError` → `(False, pesan_error, "")`
   - exception lain → traceback ke log + `(False, "Unexpected error: ...", "")`
3. **`core/pipeline.py: Pipeline.run()`** menjalankan tahap secara berurutan
   (bagian 6–9), mencatat semuanya ke `pipeline.log`, dan mengembalikan path
   `object.ply` (bila isolasi berhasil) atau `point_cloud.ply`.
4. **`MainWindow.pipeline_finished()`** menghentikan live preview, mengaktifkan
   kembali form, lalu `show_result()` memuat ply ke viewer. Setelah ada hasil
   di viewer, tombol **Simpan ke Koleksi** di bilah hasil aktif. Tombol ini
   menyalin model ke Koleksi Saya (bagian 15.3).

---

## 5. Folder Proyek (Output)

`core/project.py: Project.create()` membuat satu folder per proses. Layout-nya
sengaja **sama dengan output `convert.py` milik Gaussian Splatting**, sehingga
`train.py -s <root>` bisa langsung membacanya:

```
projects/<nama>/
├── input/                    frame hasil FFmpeg (frame_00001.png, ...)
├── distorted/
│   ├── database.db           database fitur & match COLMAP
│   └── sparse/0/, 1/, ...    model COLMAP mentah (kamera OPENCV, berdistorsi)
├── images/                   frame ter-undistort          ← dibaca train.py
├── sparse/0/                 model PINHOLE ter-undistort  ← dibaca train.py
│   ├── cameras.bin  images.bin  points3D.bin
├── output/
│   ├── cameras.json          pose kamera (ditulis train.py)
│   ├── cfg_args
│   └── point_cloud/
│       ├── iteration_2500/point_cloud.ply
│       └── iteration_5000/
│           ├── point_cloud.ply     scene penuh
│           ├── object.ply          objek utama saja (bila isolasi aktif)
│           └── object.json         pusat, arah atas, radius objek
├── preview/                  file sementara live preview (dihapus setelah selesai)
└── pipeline.log              log lengkap dengan cap waktu
```

**Penamaan folder:**

- Nama dari pengguna disanitasi oleh `sanitize_folder_name()`: spasi dan
  karakter selain `A-Z a-z 0-9 - _` menjadi `_`, maksimal 60 karakter, nama
  terlarang Windows (`CON`, `PRN`, `COM1`, ...) diberi akhiran `_`.
- Jika folder sudah berisi, `unique_project_dir()` memakai `_2`, `_3`, ...
  Hasil lama **tidak pernah ditimpa**.
- Jika nama kosong: `<nama_video>_<YYYYmmdd>_<HHMMSS>`.

`find_latest_ply()` mencari `point_cloud/iteration_*/point_cloud.ply` dengan
nomor iterasi terbesar.

---

## 6. Tahap 1 — FFmpeg: Ekstraksi Frame

File: `services/ffmpeg_service.py`

### 6.1 Batas resolusi

Sisi terpanjang frame dibatasi `mode.max_frame_size` (Normal: **1600 px**,
Lambat: **1000 px**) dengan filter:

```
scale='if(gte(iw,ih),min(S,iw),-2)':'if(gte(iw,ih),-2,min(S,ih))'
```

Alasannya: COLMAP jauh lebih lambat pada frame 4K, dan `train.py` mengecilkan
gambar di atas 1,6K.

### 6.2 Seleksi frame tajam (*sharp frame selection*)

Frame blur (tangan goyang, panning cepat) merusak matching COLMAP dan membuat
Gaussian lembek. Karena itu video **di-sampling 3× lebih rapat** dari FPS yang
diminta, lalu dari setiap kelompok 3 kandidat hanya yang paling tajam yang
disimpan.

```
FPS diminta = 2  →  kandidat diambil 6 fps  →  dari tiap 3 kandidat pilih 1
                    (OVERSAMPLE = 3, maksimal MAX_CANDIDATE_FPS = 30)
```

`oversample_factor(fps)`: bila `fps × 3 ≤ 30` faktornya 3; bila tidak,
`30 // fps` (minimal 1). Faktor 1 berarti ekstraksi biasa tanpa seleksi.

Implementasinya hanya **satu kali decode** dengan `-filter_complex`:

```
[0:v] fps=fps*group, split=2 [full][small];
[full]  scale(maks S)               → frame_candidates/cand_%05d.png
[small] scale(maks 640), format=gray → frame_candidates/sharpness.raw  (rawvideo gray8)
```

Lalu:

1. Ukuran raw (`WxH`) dibaca dari baris log FFmpeg `Video: rawvideo ..., WxH`.
2. `sharpness_scores()` membuka `sharpness.raw` sebagai `np.memmap` dan
   menghitung **variance of Laplacian** per frame (kernel 4-tetangga):
   `4·f(x,y) − f(x±1,y) − f(x,y±1)`. Makin besar variansnya, makin tajam.
3. `pick_sharpest(scores, group)` mengambil `argmax` per kelompok.
4. Kandidat terpilih dipindah ke `input/frame_00001.png`, ... dan folder
   kandidat dihapus.

Jika jumlah skor tidak cocok dengan jumlah kandidat (seharusnya tidak terjadi),
aplikasi kembali ke frame berjarak rata dan mencatat `[WARNING]`.

### 6.3 Validasi

Jika frame yang dihasilkan kurang dari `MIN_FRAMES = 8`, pipeline berhenti
dengan `PipelineError` (COLMAP jarang berhasil dengan frame sesedikit itu).
Rekomendasi di UI: total **60–200 frame**.

---

## 7. Tahap 2 — COLMAP: Rekonstruksi Kamera

File: `services/colmap_service.py`. Langkahnya sama dengan `convert.py`
Gaussian Splatting, tetapi dijalankan langsung dengan parameter yang disetel
untuk video objek.

### 7.1 Feature extraction

```
colmap feature_extractor
  --database_path distorted/database.db
  --image_path    input
  --ImageReader.single_camera 1        # semua frame video dari kamera yang sama
  --ImageReader.camera_model OPENCV    # fokal fx,fy + distorsi k1,k2,p1,p2
  [--SiftExtraction.max_num_features 4096]   # hanya Mode Lambat
  --FeatureExtraction.use_gpu 1|0
```

`single_camera 1` membuat COLMAP mengoptimalkan **satu** set intrinsik untuk
seluruh video, jauh lebih stabil daripada satu kamera per frame.

### 7.2 Feature matching

| Jumlah frame | Matcher | Alasan |
|---|---|---|
| ≤ 150 (`EXHAUSTIVE_MATCH_LIMIT`) | `exhaustive_matcher` | paling robust untuk objek yang dikelilingi; mencocokkan semua pasangan (O(n²)) |
| > 150 | `sequential_matcher --SequentialMatching.overlap 20` | tiap frame dicocokkan dengan 20 frame tetangganya; skalanya linear |

### 7.3 Mapper (Structure-from-Motion)

```
colmap mapper
  --database_path distorted/database.db
  --image_path    input
  --output_path   distorted/sparse
  --Mapper.ba_global_function_tolerance 0.000001
  --Mapper.ba_global_frames_ratio 1.2
  --Mapper.ba_global_points_ratio 1.2
```

Rasio `1.2` (bawaan 1.1) membuat *global bundle adjustment* dijalankan setelah
setiap +20% frame/titik, bukan +10%. Jumlah BA penuh turun sekitar separuh,
sedangkan BA terakhir tetap memperhalus semuanya, sehingga akurasinya praktis
sama.

Progress dihitung dari baris `Registering image #k (n)` → `n / jumlah_frame`.

**Pemilihan model terbaik.** Mapper bisa memecah scene menjadi beberapa model
(`sparse/0`, `sparse/1`, ...). `_best_model()` membaca 8 byte pertama
`images.bin` (jumlah gambar terdaftar, `uint64` little-endian) dan memilih model
dengan gambar terdaftar terbanyak.

- Jika < 3 frame terdaftar → `PipelineError` dengan saran perekaman
  (rekam pelan dari banyak sudut, cahaya cukup, latar bertekstur, naikkan FPS).
- Jika < 50% frame terdaftar → `[WARNING]` hasil mungkin tidak lengkap.

### 7.4 Undistortion

```
colmap image_undistorter
  --image_path  input
  --input_path  distorted/sparse/<model_terbaik>
  --output_path <root>
  --output_type COLMAP
```

Langkah ini mengubah kamera **OPENCV (berdistorsi)** menjadi **PINHOLE**, satu-
satunya model yang diterima rasterizer Gaussian Splatting. Hasilnya `images/` dan
file model di `sparse/`. Karena `train.py` membaca dari `sparse/0/`, file-file itu
dipindahkan ke `sparse/0/`. Jika `sparse/0/cameras.bin` tidak ada → error.

### 7.5 Fallback GPU → CPU

`_run_on_device()` menjalankan feature extraction dan matching dengan
`use_gpu 1` pada Mode Normal. Jika gagal (SiftGPU butuh konteks CUDA/OpenGL yang
berfungsi), perintah **diulang otomatis dengan `use_gpu 0`** dan dicatat
`[WARNING] ... failed on GPU, retrying on CPU`. Pembatalan tidak memicu retry.

---

## 8. Tahap 3 — Training Gaussian Splatting

File: `services/gs_service.py` (pembungkus) dan `tools/gaussian/train.py`
(training sebenarnya).

### 8.1 Cara train.py dijalankan

| Lingkungan | Perintah |
|---|---|
| Dari source | `python tools/gaussian/train.py ...` (`sys.executable`) |
| Aplikasi terpasang | `SplatForge3DWorker.exe ...` (di samping `SplatForge3D.exe`) |

Aplikasi terpasang tidak punya interpreter Python, sedangkan `sys.executable`
adalah exe GUI. Karena itu PyInstaller membangun exe kedua,
`app/gaussian_worker.py`, yang membawa torch dan ekstensi CUDA. Exe ini
menambahkan `tools/gaussian` ke `sys.path`, `chdir` ke sana, lalu menjalankan
`train.py` dengan `runpy.run_path(..., run_name="__main__")`. Semua argumen
diteruskan apa adanya.

### 8.2 Argumen yang dirakit `GaussianService.train()`

```
train.py
  -s <root>                       # images/ + sparse/0/
  -m <root>/output
  --iterations N
  --save_iterations s, 2s, ..., N  # dari "Simpan tiap"
  --disable_viewer                 # tanpa socket network viewer (port 6009)
  --position_lr_max_steps N        # ┐
  --densify_from_iter ...          # │ training_schedule(N)
  --densify_until_iter ...         # │ (lihat 8.3)
  --opacity_reset_interval ...     # │
  --sh_increase_interval ...       # ┘
  --test_iterations N | -1         # GPU: satu cek PSNR di akhir; CPU: tidak ada
  [--max_image_side 1280]          # batas resolusi training dari preset
  [--max_gaussians 30000]          # hanya Mode Lambat
  [--start_checkpoint path]        # bila melanjutkan
  [--preview_dir ... --preview_interval ... --preview_max_gaussians 400000]
  [--data_device cpu]              # Mode Lambat
```

Variabel lingkungan: `PYTHONUNBUFFERED=1` (output langsung terbaca),
`PYTHONIOENCODING=utf-8`, `SPLATFORGE_DEVICE=cuda|cpu`, dan pada Mode Lambat
`CUDA_VISIBLE_DEVICES=-1`.

### 8.3 Jadwal training proporsional (`core/compute.py: training_schedule`)

Nilai bawaan Gaussian Splatting disetel untuk **30.000 iterasi**. Pada run
pendek (3.000–10.000) jadwal itu tidak pernah selesai: learning rate posisi
hampir tidak turun (Gaussian masih "bergetar" saat disimpan), densifikasi
berjalan sampai iterasi terakhir, dan SH derajat 3 terlambat aktif. SplatForge
menskalakan semuanya terhadap `N`:

| Parameter | Rumus | N = 3.000 | N = 5.000 | N = 30.000 |
|---|---|---|---|---|
| `position_lr_max_steps` | `N` | 3000 | 5000 | 30000 |
| `densify_until_iter` | `step(0,5·N)` | 1500 | 2500 | 15000 |
| `densify_from_iter` | `min(500, step(0,05·N))` | 200 | 200 | 500 |
| `opacity_reset_interval` | `min(3000, max(1000, step(0,2·N)))` | 1000 | 1000 | 3000 |
| `sh_increase_interval` | `min(1000, max(50, N // 4))` | 750 | 1000 | 1000 |

`step(x)` = dibulatkan ke kelipatan 100 terdekat (pembulatan Python: 250 → 200), minimal 100. Untuk 30.000
iterasi hasilnya identik dengan bawaan Inria.

### 8.4 Yang terjadi di dalam train.py (ringkas)

1. **Inisialisasi.** `Scene` membaca `sparse/0` dan `images/`. Titik sparse
   COLMAP menjadi Gaussian awal (posisi = titik, warna = SH derajat 0, skala =
   akar rata-rata jarak kuadrat ke 3 tetangga terdekat, opasitas 0,1). Pada
   Mode Lambat titik awal di-subsample acak bila melebihi `max_gaussians`.
2. **Loop per iterasi.** Ambil satu kamera acak (tanpa pengulangan sampai
   semua terpakai) → render → loss
   `(1−λ)·L1 + λ·(1−SSIM)` dengan `λ = 0,2` → `backward()` → langkah Adam.
3. **Densifikasi** (antara `densify_from` dan `densify_until`, tiap 100
   iterasi): Gaussian dengan gradien layar besar di-*clone* (bila kecil) atau
   di-*split* (bila besar). Gaussian transparan (opasitas < 0,005) dan yang
   terlalu besar dibuang. Opasitas di-reset berkala agar floater bisa dipangkas.
4. **Derajat SH** naik satu setiap `sh_increase_interval` sampai derajat 3.
5. **Penyimpanan** pada setiap `save_iterations`:
   `output/point_cloud/iteration_<i>/point_cloud.ply`.

### 8.5 Membaca output training

`GaussianService` mem-parsing setiap baris stdout:

| Pola | Dipakai untuk |
|---|---|
| `Training progress:.*?(\d+)/(\d+)` (tqdm) | progress bar + status `Training: iteration i/N (loss x)` |
| `Loss=([\d.]+)` | angka loss di status |
| `[PREVIEW] <iter> <ditulis> <total> <path.ply>` | `PreviewUpdate(kind="gaussians")` |
| baris lain | diteruskan ke log |

Baris tqdm tidak dimasukkan ke log agar log tidak penuh. `ProcessRunner`
membuka pipe dalam mode teks, yang juga memecah pada `\r`, sehingga setiap
pembaruan tqdm/FFmpeg datang sebagai baris terpisah.

Setelah proses selesai, `find_latest_ply()` mengambil ply iterasi tertinggi.
Jika tidak ada → `PipelineError`.

### 8.6 Mode Lambat (CPU) di dalam train.py

`tools/gaussian/utils/compute_device.py` membaca `SPLATFORGE_DEVICE`. Bila
`cpu`:

| Komponen CUDA | Pengganti CPU |
|---|---|
| `diff_gaussian_rasterization` | `gaussian_renderer/cpu_rasterizer.py`: rasterizer PyTorch murni dengan pembentukan gambar yang sama (near culling, kovarians 2D EWA, alpha maks 0,99, komposit depan-ke-belakang, berhenti saat T < 0,0001). Gradien dari autograd. Alih-alih per tile, setiap Gaussian dipecah menjadi fragmen piksel dan dikomposit dalam satu langkah tervektorisasi (batch 4 juta fragmen). |
| `simple_knn.distCUDA2` | `utils/cpu_knn.py: distCPU2`: `torch.cdist` per batch (~80 MB) + `topk` 3 tetangga |
| `fused_ssim` | `ssim()` PyTorch bawaan |
| `SparseGaussianAdam` | Adam biasa |
| `torch.cuda.Event` | `WallClockEvent` (`time.perf_counter`) |

Selain itu, `GaussianModel.densify_and_prune()` **berhenti menambah Gaussian**
(clone/split) begitu jumlahnya mencapai `max_gaussians`; pemangkasan tetap
berjalan.

### 8.7 Optimasi memori VRAM (Mode Normal)

- **Gambar disimpan `uint8`** (`scene/cameras.py`), bukan float32, lalu
  dikonversi per iterasi lewat properti `original_image`. Memorinya 4× lebih
  kecil. Sebelumnya ~200 frame memenuhi VGA 6 GB dan Windows memindahkan VRAM ke
  RAM, sehingga training 30–50× lebih lambat.
- **`alpha_mask = None`** bila gambar tidak punya kanal alpha, sehingga tidak
  ada perkalian dengan mask penuh berisi angka 1 di setiap iterasi.
- **`choose_data_device()`** di `train.py`: bila total gambar (setelah dibatasi
  `max_image_side`) melebihi **35% VRAM**, gambar disimpan di RAM sistem
  (*pinned memory*) dan disalin satu per iterasi.
- **`max_image_side`** (argumen baru di `ModelParams`) membatasi sisi terpanjang
  gambar training. Akurasi kamera tidak berkurang karena COLMAP tetap memakai
  frame 1600 px; yang dibatasi hanya resolusi training.

---

## 9. Tahap 4 — Isolasi Objek Utama

File: `core/object_isolation.py`. Berjalan bila toggle **"Objek utama saja
(hapus latar)"** aktif. Hanya memakai numpy + plyfile, sehingga juga berjalan
di Mode Lambat.

Asumsinya: video direkam dengan kamera mengitari **satu benda** di atas
meja/lantai. Hasil training ikut merekonstruksi alas, dinding, dan *floater*.
Algoritma menyisakan benda itu saja.

Semua ukuran relatif terhadap **L** = median jarak kamera ke perkiraan pusat
objek, sehingga tidak bergantung pada skala sembarang dari COLMAP.

### Langkah 0 — Membaca data

- `cameras.json` (posisi, rotasi, fx, fy, ukuran) dari folder `output/`.
  Minimal `MIN_CAMERAS = 6` kamera.
- Dari ply: posisi `xyz`, `alpha = sigmoid(opacity)`,
  `scale = max(exp(scale_i))`, warna dasar `f_dc · 0,2821 + 0,5`.
- Gaussian dengan `alpha > 0,5` dianggap permukaan nyata. Minimal 200.

### Langkah 1 — Benih objek (*centrality*)

Perekam selalu mengarahkan kamera ke objek, jadi titik objek sering berada di
**tengah frame**. `_centrality()` memproyeksikan setiap titik ke (maksimal 60)
kamera dan menghitung jarak ternormalisasi ke tengah frame
(0 = tengah, 1 = tepi, 2 = di luar/di belakang kamera), lalu dirata-ratakan.

- **Benih** = 3% titik padat dengan centrality terendah.
- **Pusat awal** = median posisi benih.
- **L** = median jarak kamera ke pusat; ukuran voxel = `0,012 · L`.

### Langkah 2 — Bidang alas (RANSAC)

`_find_ground_plane()` dijalankan pada titik padat dalam radius `0,6 · L`:

1. **RANSAC 500 iterasi** pada sampel ≤ 60.000 titik. Setiap bidang dari 3
   titik acak diorientasikan agar sebagian besar kamera berada di sisi positif.
   Bidang hanya diterima bila **≥ 95% kamera berada di atasnya**.
2. **Lapisan sejajar.** Untuk 20 arah normal terkuat, setiap puncak pada
   histogram ketinggian juga dicoba sebagai alas. Lantai bisa memiliki titik
   lebih sedikit daripada lapisan lain yang sejajar dengannya (misalnya saat
   merekam dari sudut rendah).
3. Kandidat harus memuat ≥ 8% titik (`MIN_PLANE_SUPPORT`).
4. **Skor** = `jumlah_inlier × (1 − porsi_benih_di_bawah_bidang)²`. Bidang
   dengan titik terbanyak belum tentu alas: lapisan setinggi puncak objek atau
   kain kusut yang miring akan memotong objek sehingga benihnya tertinggal di
   bawah, dan skornya turun tajam. Benih baru dihitung "di bawah" bila lebih
   dari `8 × threshold` di balik bidang.
5. **Perhalusan SVD** dengan semua inlier, kecuali bila hasilnya justru memotong
   lebih banyak benih.
6. `residual` = persentil-90 jarak inlier ke bidang (ketebalan alas).

Bila bidang ditemukan, **model warna alas** dibuat dari titik alas di
pinggiran frame (centrality ≥ median, jauh dari objek): histogram
**kromatisitas** `(r, g) / (r+g+b)` 24×24 bin yang dilebarkan satu bin ke
tetangga. Kromatisitas dipakai agar bayangan pada alas tetap dikenali sebagai
alas; titik sangat gelap (`max RGB < 0,08`) juga dianggap bayangan alas.

Bila tidak ditemukan, arah atas = rata-rata sumbu "atas" kamera (COLMAP: y ke
bawah) dan hanya pemisahan cluster yang dilakukan.

### Langkah 3 — Cluster objek

- Titik dianggap **terangkat** bila `tinggi > cut_high`
  (`max(2·residual, 0,5·threshold)`), **atau** berada di zona campuran
  `tinggi > cut_low` (`0,8·residual`) dan warnanya **bukan** warna alas.
- Titik terangkat dengan `alpha > 0,15` dalam radius `1,0 · L` di-voxel-kan.
  Gaussian semi-transparan ikut dipakai karena bagian objek yang tipis sering
  hanya tersusun dari Gaussian seperti itu.
- **Connected components 26-tetangga** pada voxel: pasangan bertetangga
  dicari dengan `np.searchsorted` pada kunci voxel terurut (3×21 bit dikodekan
  ke satu `int64`), lalu label minimum dirambatkan dengan *pointer jumping*
  sampai stabil.
- Benih baru (5% centrality terendah dari titik padat yang jelas di atas alas)
  **memberi suara** pada cluster. Cluster pemenang dipertahankan, ditambah
  cluster lain yang mendapat ≥ 25% suara pemenang (objek yang terpecah).

### Langkah 4 — Semua Gaussian objek

- Ambil semua Gaussian dengan `alpha > 0,02` yang terangkat dan berada di
  voxel objek **yang didilatasi** satu voxel (Gaussian transparan di tepi ikut).
- Buang Gaussian raksasa yang menjulur keluar: `scale ≥ max(0,3 · ukuran_objek, voxel)`.
- Minimal 200 Gaussian tersisa, kalau tidak → error.

### Langkah 5 — Simpan

- `object.ply`: subset baris vertex dari ply asli, dengan format dan atribut
  yang sama (SH lengkap), sehingga bisa dibuka viewer 3DGS lain.
- `object.json`: `source`, `center` (pusat bounding box Gaussian padat),
  `up` (normal alas), `radius` (persentil-99), `kept`, `total`,
  `ground_plane`, dan `version` (`ISOLATION_VERSION = 2`).

Viewer memakai `center/up/radius` untuk **kamera turntable** di sekitar objek.
Jika `version` di `object.json` lebih lama, tombol di panel Hasil menawarkan
pemisahan ulang.

**Kegagalan tidak fatal.** Di dalam pipeline, `ObjectIsolationError` hanya
menghasilkan `[WARNING]`, lalu hasil akhir tetap `point_cloud.ply` (scene penuh).
Dari panel Hasil, isolasi juga bisa dijalankan belakangan untuk ply mana pun
lewat `IsolationWorker`, tanpa memblokir jendela.

---

## 10. Mode Komputasi dan Preset Kualitas

File: `core/compute.py`

### 10.1 Deteksi GPU

`detect_gpu()` memanggil driver NVIDIA **langsung lewat `nvcuda.dll`**
(`cuInit`, `cuDriverGetVersion`, `cuDeviceGetName`, `cuDeviceTotalMem_v2`) tanpa
memuat torch, agar jendela tetap terbuka seketika. GPU dianggap layak bila
versi driver CUDA ≥ 11.8 (`MIN_CUDA_VERSION = 11080`).

Mode Normal tersedia bila GPU terdeteksi **dan** ekstensi CUDA
(`diff_gaussian_rasterization`, `simple_knn`, `fused_ssim`) terpasang. Pada
build beku ekstensi selalu dianggap ada. Mode yang tersimpan di `QSettings`
dikoreksi ke Lambat bila Normal tidak tersedia.

### 10.2 Mode dasar

| Atribut | Normal (VGA NVIDIA) | Lambat (CPU) |
|---|---|---|
| `device` | `cuda` | `cpu` |
| COLMAP GPU | ya (fallback CPU) | tidak |
| `max_frame_size` (FFmpeg) | 1600 px | 1000 px |
| `max_sift_features` | bawaan COLMAP | 4096 |
| Batas Gaussian | tanpa batas | dari preset |

### 10.3 Preset kualitas

`apply_quality(mode, preset)` menimpa iterasi, resolusi training, dan batas
Gaussian. "Simpan tiap" diisi `max(100, iterasi // 2)`.

| Preset | Normal: iterasi / sisi training | Lambat: iterasi / sisi / maks Gaussian |
|---|---|---|
| **Cepat** | 3.000 / 1024 px | 1.000 / 300 px / 20.000 |
| **Seimbang** (bawaan) | 5.000 / 1280 px | 1.500 / 360 px / 30.000 |
| **Detail** | 7.000 / 1600 px | 2.500 / 480 px / 50.000 |

Waktu training kira-kira sebanding dengan **jumlah piksel × iterasi**. Diukur
pada RTX 3050 Laptop (6 GB, 95 frame): backward rasterizer memakan ~90% waktu
per iterasi, 58 ms pada sisi 1280 px vs 89 ms pada 1585 px.

Nilai iterasi dan "simpan tiap" di form tetap bisa diubah manual setelah preset
dipilih.

---

## 11. Progress, Status, dan Log

### 11.1 Pembagian progress bar (`core/progress.py`)

Setiap tahap mendapat potongan 0–100% **sebanding dengan perkiraan lamanya**,
sehingga persentase kira-kira sejalan dengan waktu. (Versi lama memberi COLMAP
45% padahal hanya ~15% waktu, sehingga bar "macet" lama di training.)

Perkiraan detik (±100 frame), diukur dari `pipeline.log` nyata:

| Tahap | Normal | Lambat |
|---|---|---|
| frames | 7 | 7 |
| features | 6 | 25 |
| matching | 55 | 180 |
| mapper | 35 | 45 |
| undistort | 13 | 10 |
| training | `N × 0,085 × (sisi/1280)²` | `N × 0,6 × (sisi/360)²` |
| object | 3 | 3 |

`stage_plan()` mengubahnya menjadi `{tahap: (awal%, akhir%)}` dengan jaminan
setiap tahap minimal 1% dan tahap terakhir berakhir di 100. Contoh Normal +
Seimbang (5.000 iterasi): Frame 0–1%, COLMAP 1–21%, Training 21–99%,
Objek 99–100%.

`tracker_stages()` meringkasnya menjadi 3–4 langkah untuk widget
`StageTracker`: **Frame → COLMAP → Training → Objek**.

### 11.2 Reporter (`core/pipeline.py`)

`Reporter` adalah satu-satunya jalur keluar informasi dari pipeline:

| Metode | Fungsi |
|---|---|
| `log(text)` | tulis ke `pipeline.log` dengan cap `[HH:MM:SS]` (flush tiap baris) + kirim ke GUI |
| `status(text)` | teks status singkat di bawah progress bar |
| `stage(name, (start, end))` | mulai tahap: log `===== name =====`, set rentang progress |
| `fraction(x)` | progress = `start + (end − start) · x`, dengan `x` di-clamp 0..1 |
| `preview(update)` | kirim `PreviewUpdate` bila live preview aktif |

Setiap layanan cukup memanggil `report.fraction(i / n)` tanpa perlu tahu posisi
tahapnya di bar global.

---

## 12. Preview Langsung (Live Preview)

Bila toggle **"Preview langsung saat proses"** aktif, viewer 3D menampilkan
hasil sementara dari setiap tahap:

| Tahap | Yang ditampilkan | Sumber |
|---|---|---|
| FFmpeg | mozaik 4×3 frame tersebar rata (latar viewer) | `app/live_preview.py: frame_mosaic()`, dibuat di thread worker |
| COLMAP mapper | titik 3D sparse yang makin padat seiring kamera terdaftar | `--Mapper.snapshot_path` + `SparseSnapshotWatcher` |
| Training | Gaussian yang makin tajam | `--preview_dir` → `utils/preview_utils.py: TrainingPreview` |

### 12.1 Snapshot COLMAP

- Mapper diminta menulis snapshot setiap `max(2, jumlah_frame // 12)` kamera
  terdaftar (~12 snapshot per rekonstruksi).
- `SparseSnapshotWatcher.poll()` dipanggil di setiap baris output mapper
  (dibatasi tiap 0,3 detik). Snapshot terbaru baru dibaca bila ketiga filenya
  (`cameras.bin`, `images.bin`, `points3D.bin`) sudah tidak berubah selama
  0,4 detik. Snapshot lama yang terlewati tidak ditampilkan.
- `sparse_model_to_preview()` membaca biner COLMAP dengan
  `scene/colmap_loader.py` milik Gaussian Splatting (dimuat lewat `importlib`),
  membuang titik dengan error reproyeksi ≥ 4 px, lalu menulis setiap titik
  sebagai **Gaussian bulat** (ukuran `0,004 · L`, opasitas 0,95, SH derajat 0)
  dalam format ply 3DGS, plus `cameras_<n>.json`.
- Setelah mapper selesai, model final dikonversi sekali lagi karena snapshot
  terakhir belum tentu memuat semua kamera.

### 12.2 Snapshot training

`TrainingPreview.save()` dipanggil dari loop training (iterasi pertama, lalu
setiap kali `due()`):

- Hanya warna dasar (SH derajat 0) yang ditulis, maksimal **400.000** Gaussian.
  Bila lebih, dipilih yang skor `sigmoid(opacity) × skala_maks`-nya tertinggi.
- Interval 4 detik (GPU) atau 15 detik (CPU), dan **diperpanjang otomatis**
  agar penulisan snapshot tidak memakan lebih dari ~10% waktu training
  (`next = max(interval, 10 × lama_tulis)`).
- Setelah menulis, mencetak `[PREVIEW] <iter> <ditulis> <total> <path>` ke
  stdout. `GaussianService` mengubahnya menjadi `PreviewUpdate`.

### 12.3 Ring file dan penulisan atomik

Di Windows, file yang sedang dibuka viewer tidak bisa ditimpa. Karena itu
setiap snapshot ditulis **bergiliran ke 3 nama** (`RING_SIZE = 3`, misalnya
`gaussians_0.ply`, `_1`, `_2`) melalui file `.tmp` + `os.replace`. Bila
penggantian gagal karena file sedang dibaca, snapshot itu dilewati.

### 12.4 Sisi GUI (`app/live_preview.py: LivePreviewController`)

- Update datang lebih cepat daripada ply dimuat. Controller hanya menyimpan
  **satu update tertunda** (yang terbaru). Update di tengah-tengah dibuang,
  bukan diantrekan.
- Ply dimuat di thread latar (`SplatViewer.load_ply_live`).
- **Sudut pandang pengguna dipertahankan.** COLMAP menormalisasi ulang
  koordinat rekonstruksinya selama mapping, sehingga model "berpindah".
  `_frame_change()` menghitung **transformasi similaritas (skala, rotasi,
  translasi) dengan metode Umeyama** dari posisi kamera yang sama di model lama
  dan baru, lalu `OrbitCamera.apply_similarity()` memindahkan kamera viewer
  bersama scene. Jika tidak bisa dihitung (< 3 kamera sama), sudut pandang
  di-reset.
- Error memuat ply hanya dicatat **sekali per jenis** agar log tidak banjir.
- Setelah pipeline selesai, folder `preview/` dihapus.

---

## 13. Pembatalan dan Penanganan Error

### 13.1 ProcessRunner (`services/process.py`)

Semua alat eksternal dijalankan oleh satu `ProcessRunner` milik `Pipeline`:

- `run(command, name, cwd, env)` adalah **generator** yang menghasilkan baris
  output satu per satu (stdout + stderr digabung, UTF-8, `errors="replace"`).
- Di Windows proses dibuat dengan `CREATE_NO_WINDOW` (tidak ada jendela konsol
  berkedip) dan `BELOW_NORMAL_PRIORITY_CLASS`: FFmpeg, COLMAP, dan training
  tetap memakai semua core yang menganggur, tetapi Windows mendahulukan jendela
  aplikasi, browser, dan lain-lain, sehingga komputer tetap bisa dipakai.
- 25 baris terakhir disimpan. Bila exit code ≠ 0 → `PipelineError` yang
  menyertakan baris-baris itu sebagai *Last output*.
- `cancel()` (dipanggil dari thread GUI) menyetel flag lalu `kill()` proses
  yang berjalan, dilindungi `threading.Lock`. `check_cancelled()` dipanggil
  sebelum dan sesudah setiap proses dan melempar `PipelineCancelled`.

### 13.2 Alur pembatalan

```
Tombol Batal → MainWindow.cancel_pipeline() → PipelineWorker.cancel()
  → Pipeline.cancel() → ProcessRunner.cancel() → process.kill()
  → generator run() selesai → check_cancelled() → PipelineCancelled
  → Pipeline.run: log "Pipeline cancelled by user" → raise
  → PipelineWorker: finished_signal(False, "Pipeline cancelled.", "")
```

Menutup jendela saat proses berjalan meminta konfirmasi, lalu membatalkan dan
menunggu worker maksimal 10 detik.

### 13.3 Jenis error

| Exception | Asal | Perilaku di GUI |
|---|---|---|
| `PipelineError` | alat tidak ditemukan, exit code ≠ 0, frame terlalu sedikit, COLMAP gagal, ply tidak tersimpan | dialog "Proses Gagal" + pesan + baris output terakhir |
| `PipelineCancelled` | pengguna membatalkan | status "Dibatalkan.", tanpa dialog |
| `ObjectIsolationError` | isolasi gagal | dalam pipeline: hanya `[WARNING]`, scene penuh dipakai |
| exception lain | bug | traceback ke log + dialog "Unexpected error" |

Semua error juga tertulis di `pipeline.log` (`[ERROR] ...`).

---

## 14. Viewer 3D

File: `app/viewer/splat_viewer.py`, `splat_renderer.py`, `preview_quality.py`

### 14.1 SplatRenderer

- **Backend dipilih saat runtime:** `diff_gaussian_rasterization` (CUDA) bila
  `torch.cuda.is_available()` dan ekstensinya ada; selain itu
  `cpu_rasterizer.py` yang **sama** dengan yang dipakai training Mode Lambat
  (dimuat lewat `importlib` dari `tools/gaussian`).
- `load(ply)` membaca atribut 3DGS, menyusun SH `(N, K, 3)`, menerapkan
  aktivasi yang sama dengan `GaussianModel` (sigmoid, exp, normalize), dan
  **mengurutkan Gaussian dari yang terbesar**. Dengan begitu setiap prefiks
  array adalah *level of detail* yang layak: membuang Gaussian terkecil hampir
  tidak terlihat, berbeda dengan membuang secara acak.
- Pada CPU, model dibatasi 150.000 Gaussian (yang cakupannya terbesar).
- Model baru menggantikan model lama dalam satu langkah di bawah lock, sehingga
  aman dimuat sementara frame sedang dirender.
- Frame CPU yang sudah tidak diperlukan bisa dihentikan di tengah jalan:
  `_alpha()` diperiksa di antara batch fragmen dan melempar `RenderCancelled`.

### 14.2 Kamera awal

- **Scene penuh:** mulai tepat dari kamera training pertama (frame video
  pertama, tanpa roll), dengan titik orbit = titik terdekat ke semua sinar
  pandang kamera (*least squares*).
- **object.ply:** kamera **turntable** mengelilingi `center` dengan `up` = normal
  alas, berjarak `radius / sin(fov/2) × 1,15` agar seluruh objek terlihat.

Kontrol: kiri = putar, kanan = geser, scroll = zoom, `R` = reset,
`B` = ganti latar.

### 14.3 Kualitas adaptif

Render berjalan di `_RenderWorker` (satu job sekaligus, job baru menggantikan
yang lama). Saat kamera bergerak, `_adapt_motion_quality()` mengatur
**resolusi dulu, lalu fraksi Gaussian** agar waktu frame mendekati anggaran
profil (`Lancar` / `Seimbang` / `Kualitas Tinggi`, masing-masing dengan profil GPU dan
CPU):

- terlalu lambat (< 0,8× anggaran) → turunkan piksel, lalu separuhkan detail
- cukup cepat (> 1,25×) → naikkan detail atau piksel perlahan (maks +10% per frame)
- saat kamera diam → render ulang pada resolusi `still_pixels` dengan detail penuh

---

## 15. Katalog: Arca Nusantara dan Koleksi Saya

Halaman **Katalog** (`app/catalog_page.py`) punya dua tab dengan sumber data
dan hak ubah yang berbeda:

| | Arca Nusantara (resmi) | Koleksi Saya |
|---|---|---|
| Kode data | `core/catalog.py` | `core/user_catalog.py` |
| Lokasi data | `catalog/` di `BASE_DIR` (ikut terbundel di exe) | `WORKSPACE_DIR/koleksi/` |
| Siapa yang mengubah | hanya developer, lewat source + build ulang | pengguna, langsung di aplikasi |
| Tombol di detail | tidak ada; hanya keterangan terkunci | Ubah, Hapus |
| Perlindungan | segel SHA-256 dari build (15.2) | penulisan dibatasi ke folder `koleksi/` |

### 15.1 Katalog resmi (Arca Nusantara)

```
catalog/
├── arca.json                           teks katalog (id, nama, kerajaan, tahun, lokasi, sejarah)
├── covers/<id>.jpg|.jpeg|.png          foto sampul (opsional)
└── models/<id>/
    ├── cameras.json                    sudut pandang awal
    └── point_cloud/iteration_N/
        ├── object.ply                  diprioritaskan bila ada
        ├── object.json                 info objek (kamera awal mengorbit objek)
        └── point_cloud.ply
```

- `load_catalog()` memvalidasi bahwa keenam field wajib terisi.
- `latest_iteration_ply(model_dir, accept)` memilih iterasi tertinggi; di
  dalamnya `object.ply` didahulukan daripada `point_cloud.ply`. Parameter
  `accept` menyaring file yang boleh dipakai: katalog resmi memakai
  `is_official_file`, Koleksi Saya memakai `Path.is_file`.
- Menambah arca: salin isi folder `output/` hasil pipeline ke
  `catalog/models/<id>/`, tambahkan entri di `arca.json`, lalu build ulang.
  Panduan lengkap ada di `catalog/README.md`.
- `main.spec` hanya membundel **satu ply per model** (iterasi tertinggi,
  object.ply bila ada, beserta `object.json`-nya) dan `cameras.json`, agar
  installer tidak membengkak.

### 15.2 Segel katalog resmi (hanya developer yang dapat mengubah)

Aplikasi tidak menyediakan tombol ubah/hapus untuk arca resmi. Selain itu,
isi katalog yang terpasang dikunci dengan segel yang dibuat saat build:

```
build (main.spec)                                   aplikasi terpasang (core/catalog.py)
──────────────────────────────────                  ──────────────────────────────────────────
add_catalog_file(file):                             from catalog_seal import FILES
  datas += file                                       (tidak ada → mode developer, tanpa cek)
  sealed[path] = (sha256, ukuran)
                                                    is_official_file(path):
tulis build/catalog_seal/catalog_seal.py              path tercatat di FILES?
  FILES = {"arca.json": (sha, size), ...}             ukuran sama?
                                                      ≤ 16 MB → SHA-256 sama?
modul dikompilasi ke dalam exe                        (> 16 MB, mis. .ply → cukup ukuran)
(pathex + hiddenimports "catalog_seal")
```

Akibatnya pada aplikasi terpasang:

| File di `_internal/catalog/` | Perilaku |
|---|---|
| `arca.json` diubah | `CatalogError`: "Katalog arca resmi telah diubah di luar aplikasi. Pasang ulang SplatForge3D untuk memulihkannya." |
| Foto sampul diganti/ditambah | diabaikan, sampul pengganti (motif gapura) yang tampil |
| Model `.ply` diganti dengan ukuran berbeda atau ditambah | dianggap tidak ada, tombol Lihat Model 3D nonaktif |

Hasil pemeriksaan di-cache (`lru_cache`), jadi setiap file hanya di-hash
sekali per sesi. Model `.ply` yang besar sengaja hanya dicek ukurannya agar
katalog tetap cepat dibuka (batas `FULL_HASH_LIMIT`).

Saat dijalankan dari source, modul `catalog_seal` tidak ada sehingga
`developer_mode()` bernilai `True`. Folder `catalog/` bebas diubah, dan
halaman Katalog menampilkan keterangan "Mode developer · ubah katalog resmi
lewat catalog/arca.json".

### 15.3 Koleksi Saya (model milik pengguna)

Koleksi Saya menyimpan model yang ditambahkan pengguna supaya bisa dibuka
lagi kapan saja, tanpa harus mencari folder hasil proses satu per satu.

```
WORKSPACE_DIR/koleksi/<id>/
├── koleksi.json                        nama, keterangan, dibuat (ISO), sumber
├── cover.jpg | cover.png               foto sampul (opsional)
├── cameras.json                        sudut pandang awal (disalin bila ada)
└── point_cloud/iteration_N/
    ├── object.ply | point_cloud.ply    salinan model
    └── object.json                     bila modelnya object.ply
```

Layout ini sama dengan folder `output/` pipeline, sehingga `SplatRenderer`
langsung menemukan `cameras.json` dan `object.json` untuk kamera awal
(bagian 14.2).

**Cara menambah model:**

| Dari | Langkah |
|---|---|
| Halaman Rekonstruksi 3D | tombol **Simpan ke Koleksi** di bilah hasil → dialog terisi model yang sedang tampil |
| Halaman Katalog › Koleksi Saya | tombol **+ Tambah Model** → pilih dari daftar hasil proses, atau **Pilih File .ply...** |

Dialog (`app/collection_dialog.py: CollectionDialog`) mengisi daftar pilihan
model dengan `find_pipeline_results()`. Fungsi ini memindai setiap folder di
`projects/`, mengambil `latest_iteration_ply(<proyek>/output)`, lalu
mengurutkannya dari yang terbaru. Labelnya berbentuk
`Arca_Ganesha · iterasi 5000 · objek utama`. Nama model terisi otomatis dari
nama proyek (`suggested_name()`) selama pengguna belum mengetiknya sendiri.

**`add_item(ply_path, nama, keterangan, cover)`** (dijalankan di `AddWorker`
(QThread) karena menyalin .ply bisa lama):

1. Validasi: nama tidak kosong (maks. `NAME_MAX` = 80 karakter), file ada,
   sampul berformat JPG/PNG.
2. `id` = `sanitize_folder_name(nama).lower()`, ditambah `_2`, `_3`, ... bila
   sudah dipakai.
3. `_model_layout()` mengenali layout pipeline
   `<root>/point_cloud/iteration_N/<file>.ply`; file .ply lain dianggap
   `iteration_1` dan disimpan sebagai `point_cloud.ply`.
4. Semua file disalin ke folder sementara `koleksi/.baru_<id>/`, lalu folder
   itu di-*rename* menjadi `koleksi/<id>/`. Bila gagal di tengah jalan, folder
   sementara dihapus, jadi tidak pernah ada entri setengah jadi. Folder yang
   diawali titik juga dilewati oleh `load_user_catalog()`.
5. `sumber` dicatat sebagai nama proyek (`<proyek>/output/...`), atau nama
   file untuk .ply dari luar.

**Ubah dan hapus:** `update_item()` mengganti nama/keterangan dan mengganti
atau menghapus sampul (`KEEP_COVER` berarti sampul tidak berubah).
`delete_item()` menghapus folder salinan di koleksi; folder hasil proses
aslinya tidak ikut terhapus.

**Pengaman jalur:** setiap penulisan dan penghapusan melewati `_guard()`,
yang menolak jalur di luar `USER_CATALOG_DIR` (misalnya `id` berisi `..`).
Dengan begitu, kode Koleksi Saya tidak mungkin menyentuh katalog resmi atau
folder proyek.

### 15.4 Halaman Katalog (`app/catalog_page.py`)

```
CatalogPage (QStackedWidget)
├── grid     judul "Katalog" + tab: Arca Nusantara (n) | Koleksi Saya (n)
│              Arca Nusantara: kartu arca + keterangan terkunci/mode developer
│              Koleksi Saya  : + Tambah Model, Buka Folder Koleksi,
│                              kartu model atau tampilan kosong
├── detail   sampul, info, teks panjang, Lihat Model 3D
│              resmi : keterangan "hanya dapat diubah oleh developer"
│              milik : tombol Ubah + Hapus
└── model    SplatViewer + panel info (satu viewer dipakai kedua tab)
```

- Kedua jenis item (`Arca`, `KoleksiItem`) ditampilkan oleh widget yang sama
  (`ItemCard`, `CoverView`). Perbedaan teksnya diatur `item_chip()`,
  `item_info()`, dan `item_body()`. Contohnya, arca menampilkan Lokasi, Tahun,
  dan Sejarah, sedangkan model pengguna menampilkan Ditambahkan, Sumber, dan
  Keterangan. Atribut kelas `editable` (False/True) menentukan tombol Ubah
  dan Hapus muncul atau tidak.
- `refresh_user()` memuat ulang Koleksi Saya dari disk. Fungsi ini dipanggil
  saat halaman dibuka (`showEvent`) dan setelah menambah, mengubah, atau
  menghapus, sehingga perubahan dari Explorer juga ikut terlihat.
- `CardGrid` menyusun kartu langsung saat dibuat, minimal 3 kolom, sehingga
  satu atau dua kartu tidak melebar memenuhi layar.

---

## 16. Build, Installer, dan Update Otomatis

### 16.1 PyInstaller (`main.spec`)

Menghasilkan `dist/SplatForge3D/` berisi **dua exe yang berbagi satu folder
`_internal/`**:

| Exe | Sumber | Jenis | Tugas |
|---|---|---|---|
| `SplatForge3D.exe` | `app/main.py` | windowed | GUI + pipeline + viewer |
| `SplatForge3DWorker.exe` | `app/gaussian_worker.py` | konsol (dijalankan tersembunyi) | menjalankan `train.py` |

Catatan penting:

- Yang dibundel dari `tools/gaussian` hanya file `.py` yang dibutuhkan
  `train.py` (`arguments`, `scene`, `gaussian_renderer`, `utils`,
  `lpipsPyTorch`, `train.py`), tidak termasuk source CUDA atau SIBR viewer.
- `utils` (paket level proyek) di-*exclude* agar tidak menutupi paket `utils`
  milik Gaussian Splatting.
- UPX dimatikan karena merusak DLL CUDA/torch.
- File katalog resmi dibundel lewat `add_catalog_file()`, yang sekaligus
  mencatat SHA-256 dan ukurannya. Hasilnya ditulis ke
  `build/catalog_seal/catalog_seal.py` dan ikut dikompilasi ke exe GUI
  (bagian 15.2). Karena itu, mengubah isi katalog resmi selalu memerlukan
  build ulang.
- `gaussian_worker.py` mengimpor `cv2`, `torch`, `plyfile`, dan lainnya secara
  eksplisit supaya PyInstaller membundelnya, karena `train.py` sendiri dimuat
  saat runtime dan tidak dianalisis. Ekstensi CUDA hanya diimpor bila
  `SPLATFORGE_DEVICE != "cpu"`.

### 16.2 `build.py` — dua jenis rilis

```
python build.py --notes "..."           # rilis PENUH
python build.py --patch --notes "..."   # rilis UPDATE (patch)
```

**Rilis penuh:**
1. Bersihkan `build/` dan `dist/`, jalankan PyInstaller.
2. Inno Setup (`installer/SplatForge3D.iss`) → installer lengkap di `release/`.
3. Simpan `installer/baseline.json`: SHA-256 setiap file di folder aplikasi.
4. Tulis `release/update.json`.

**Rilis patch:**
1. `APP_VERSION` harus lebih besar dari versi baseline.
2. Build ulang, bandingkan SHA-256 setiap file dengan baseline.
3. Hanya file yang **berubah** disalin ke `dist/patch/`. File yang **hilang**
   ditulis sebagai entri `[InstallDelete]` di `patch_removed.generated.iss`.
4. Inno Setup (`SplatForge3D-Patch.iss`) → `SplatForge3D-Update-<versi>.exe`.
5. `update.json` dengan `base_version` = versi baseline, `file`, `size`, `sha256`.

Semua file di `release/` diunggah ke GitHub Release dengan tag `v<versi>` di
repo `UPDATE_REPO` (harus publik).

### 16.3 Alur update di aplikasi (`services/update_service.py`)

```
2 detik setelah start (bila auto-check aktif)
  → UpdateCheckWorker: GET .../releases/latest/download/update.json   (maks 1 MB, timeout 15 dtk)
  → validasi format (versi numerik, nama file ^[\w.-]+\.exe$, sha256 64 hex)
  → versi > APP_VERSION ?  → banner/dialog update
  → patch_applies_to(versi_terpasang): base_version ≤ versi terpasang
  → UpdateDownloadWorker: unduh ke %LOCALAPPDATA%\SplatForge3D\updates\  (chunk 256 KB, bisa dibatalkan)
  → cocokkan ukuran + SHA-256 (gagal → file dihapus)
  → launch_installer: /SILENT /NORESTART /DIR=<folder instalasi> /ALLUSERS|/CURRENTUSER
  → aplikasi menutup diri
```

- Installer menunggu sampai mutex `SplatForge3DRunning` hilang. Mutex ini
  dibuat di `app/main.py` dan dilepas Windows otomatis saat proses berakhir.
  Nilainya harus sama di `core/config.py` dan `installer/common.iss`.
- Update mandiri hanya untuk aplikasi hasil installer (`unins*.exe` ada di
  folder instalasi). `/ALLUSERS` dipakai bila folder instalasi tidak bisa
  ditulis tanpa admin.
- Folder unduhan di LocalAppData hanya bisa ditulis pengguna itu sendiri,
  sehingga installer yang sudah diverifikasi tidak bisa ditukar proses milik
  pengguna lain. Sisa unduhan dihapus setiap aplikasi dibuka.
- `AppId` di `common.iss` tidak boleh diubah, karena dari situlah Windows
  mengenali update sebagai aplikasi yang sama.

---

## 17. Modifikasi terhadap Gaussian Splatting Asli

`tools/gaussian` adalah salinan repo
[graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
(lisensi non-komersial Inria, lihat `tools/gaussian/LICENSE.md`) dengan
perubahan berikut:

| File | Perubahan |
|---|---|
| `utils/compute_device.py` (baru) | `DEVICE` / `USE_CPU` dari `SPLATFORGE_DEVICE` |
| `gaussian_renderer/cpu_rasterizer.py` (baru) | rasterizer PyTorch murni, antarmuka sama dengan versi CUDA |
| `gaussian_renderer/__init__.py` | memilih rasterizer CPU/CUDA; tensor di `DEVICE` |
| `utils/cpu_knn.py` (baru) | pengganti `distCUDA2` |
| `utils/preview_utils.py` (baru) | snapshot ringan untuk live preview + baris `[PREVIEW]` |
| `train.py` | `WallClockEvent`, fused-ssim/sparse-adam opsional, `choose_data_device()`, argumen `--preview_*`, hook snapshot, `sh_increase_interval` |
| `arguments/__init__.py` | `max_image_side`, `max_gaussians`, `sh_increase_interval` |
| `scene/gaussian_model.py` | subsample awal & batas densifikasi `max_gaussians`; `DEVICE` alih-alih `"cuda"` |
| `scene/cameras.py` | gambar disimpan `uint8` (+ pinned memory), `alpha_mask = None` bila tak perlu |
| `utils/camera_utils.py` | downscale berdasarkan `max_image_side` |
| `utils/general_utils.py` | `DEVICE`, `safe_state` tanpa CUDA di Mode Lambat |


---

## 18. Menjalankan dari Source

Prasyarat: Python 3.10 dan git. Untuk Mode Normal juga GPU NVIDIA + driver,
CUDA Toolkit 11.8, dan Visual Studio 2019/2022 Build Tools (C++).

```bat
setup.bat    :: buat venv, pip install -r requirements.txt,
             :: clone gaussian-splatting bila belum ada,
             :: kompilasi 3 ekstensi CUDA (dilewati bila tidak ada GPU/CUDA_PATH)
run.bat      :: python -m app.main
```

Tanpa GPU/CUDA, `setup.bat` melewati kompilasi ekstensi dan aplikasi hanya
menawarkan Mode Lambat. Jika kompilasi gagal, jalankan dari
*x64 Native Tools Command Prompt for VS*.

Argumen baris perintah: `SplatForge3D.exe <file>`. File `.ply` langsung dibuka
di preview, file video langsung dipilih (dipakai untuk "Open with").

Menjalankan pipeline tanpa GUI (contoh, dari root repo):

```python
from core.compute import MODES, NORMAL, QUALITY_PRESETS, BALANCED, apply_quality
from core.pipeline import Pipeline

mode = apply_quality(MODES[NORMAL], QUALITY_PRESETS[BALANCED])
ply = Pipeline().run(
    video_path="arca.mp4", fps=2,
    iterations=mode.default_iterations, save_iterations=mode.default_save_every,
    resume_checkpoint=None,
    log_callback=print, progress_callback=lambda p: None,
    mode=mode, isolate_object=True,
)
print(ply)
```

---

## 19. Ringkasan Konstanta Penting

| Konstanta | Nilai | Lokasi | Arti |
|---|---|---|---|
| `MIN_FRAMES` | 8 | `core/config.py` | frame minimal setelah ekstraksi |
| `OVERSAMPLE` | 3 | `services/ffmpeg_service.py` | kandidat per frame tersimpan |
| `MAX_CANDIDATE_FPS` | 30 | idem | batas fps kandidat |
| `ANALYSIS_SIZE` | 640 | idem | sisi salinan abu-abu untuk skor ketajaman |
| `EXHAUSTIVE_MATCH_LIMIT` | 150 | `services/colmap_service.py` | batas exhaustive → sequential matcher |
| `MIN_CUDA_VERSION` | 11080 | `core/compute.py` | driver CUDA minimal (11.8) |
| `TRAINING_INTERVAL_GPU/CPU` | 4 / 15 dtk | `core/live_preview.py` | selang snapshot training |
| `TRAINING_MAX_GAUSSIANS` | 400.000 | idem | maks Gaussian per snapshot |
| `RING_SIZE` | 3 | `core/live_preview.py`, `preview_utils.py` | jumlah nama file bergiliran |
| `CPU_MAX_GAUSSIANS` | 150.000 | `app/viewer/splat_renderer.py` | batas model di viewer CPU |
| `ISOLATION_VERSION` | 2 | `core/object_isolation.py` | versi algoritma isolasi |
| `VOXEL_SIZE` | 0,012 · L | idem | ukuran voxel cluster |
| `MIN_CAMERAS_ABOVE` | 95% | idem | syarat kamera di atas bidang alas |
| `RANSAC_ITERATIONS` | 500 | idem | iterasi pencarian bidang |
| `APP_MUTEX` | `SplatForge3DRunning` | `core/config.py` + `installer/common.iss` | penanda aplikasi berjalan |
| `FULL_HASH_LIMIT` | 16 MB | `core/catalog.py` | file katalog resmi sebesar ini ke bawah dicek SHA-256, di atasnya cukup ukuran |
| `USER_CATALOG_DIR` | `WORKSPACE_DIR/koleksi` | `core/config.py` | lokasi Koleksi Saya |
| `NAME_MAX` | 80 | `core/user_catalog.py` | panjang maksimum nama model Koleksi Saya |
