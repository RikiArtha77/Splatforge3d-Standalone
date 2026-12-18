import html
import os
from pathlib import Path

from PyQt6.QtCore import QSettings, QSize, QTimer, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.compute import (
    BALANCED,
    MODES,
    NORMAL,
    QUALITY_PRESETS,
    SLOW,
    apply_quality,
    cuda_extensions_installed,
    probe_gpu,
    system_report,
)
from core.progress import stage_plan, tracker_stages
from core.config import APP_NAME, PROJECTS_DIR
from core.project import FOLDER_NAME_MAX, sanitize_folder_name, unique_project_dir
from core.object_isolation import full_scene_ply_for, has_current_object, is_object_ply, object_ply_for
from core.version import APP_VERSION
from app import theme
from app.live_preview import LivePreviewController
from app.system_dialog import SystemInfoDialog
from app.update_dialog import UpdateDialog
from app.viewer.preview_quality import PreviewQualitySelector
from app.viewer.splat_viewer import SplatViewer
from app.widgets import (
    ArrowComboBox,
    ArrowSpinBox,
    DropZone,
    LogHighlighter,
    StageTracker,
    StepCard,
    ToggleSwitch,
    brand_pixmap,
    make_button,
    make_icon,
    make_label,
)
from app.workers.isolation_worker import IsolationWorker
from app.workers.pipeline_worker import PipelineWorker
from app.workers.update_worker import UpdateCheckWorker
from services.update_service import clear_downloads, launch_installer


UPDATE_CHECK_DELAY_MS = 2000
# Tunggu jendela utama tampil dulu sebelum dialog info sistem dibuka
SYSTEM_INTRO_DELAY_MS = 400

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")

SIDEBAR_WIDTH = 360

# Potongan progress bar tiap tahap, sama dengan Pipeline / Reporter


class MainWindow(QWidget):

    def __init__(self):
        super().__init__()

        self.video_path = None
        self.worker = None
        self.isolation = None
        self.result_dir = None
        self.current_ply = None

        self.settings = QSettings(APP_NAME, APP_NAME)
        self.update_check = None
        self.update_check_manual = False
        self.available_update = None

        probe = probe_gpu()
        self.gpu = probe.gpu
        self.system_report = system_report(probe, cuda_extensions_installed())
        self.normal_available = self.system_report.normal

        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(1320, 820)
        self.setMinimumSize(1000, 640)

        # =========================
        # PAGES
        # =========================
        self.pipeline_page = self._build_pipeline_page()

        self.pages = QStackedWidget()
        self.pages.addWidget(self.pipeline_page)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_nav_bar())
        layout.addWidget(self._build_update_banner())
        layout.addWidget(self.pages, stretch=1)

        self.setStyleSheet(theme.SHELL_STYLE)

        # A saved "normal" cannot be honoured on a computer without a usable VGA
        default_mode = NORMAL if self.normal_available else SLOW
        saved_mode = self.settings.value("compute/mode", default_mode, type=str)
        if saved_mode not in MODES or (saved_mode == NORMAL and not self.normal_available):
            saved_mode = default_mode

        # Belum pernah dipilih: pakai preset yang disarankan untuk perangkat ini
        saved_quality = self.settings.value("compute/quality", self.system_report.recommended_quality, type=str)
        if saved_quality not in QUALITY_PRESETS:
            saved_quality = BALANCED
        self.quality_input.setCurrentIndex(self.quality_input.findData(saved_quality))

        self.mode_input.currentIndexChanged.connect(self.compute_mode_changed)
        self.quality_input.currentIndexChanged.connect(self.compute_mode_changed)
        self.mode_input.setCurrentIndex(self.mode_input.findData(saved_mode))
        self.compute_mode_changed()

        # Sisa installer dari update sebelumnya sudah tidak diperlukan.
        clear_downloads()

        # Info sistem muncul saat pertama kali dibuka atau bila perangkat berubah.
        # Cek pembaruan menunggu dialog ditutup agar dua dialog tidak menumpuk.
        if self.settings.value("system/report_key", "", type=str) != self.system_report.key:
            QTimer.singleShot(SYSTEM_INTRO_DELAY_MS, self._show_system_intro)
        else:
            self._schedule_update_check()

    def _schedule_update_check(self):
        if self.settings.value("update/auto_check", True, type=bool):
            QTimer.singleShot(UPDATE_CHECK_DELAY_MS, self.check_for_updates)

    # ====================================
    # SYSTEM INFO
    # ====================================
    def show_system_info(self, first_run=False):
        SystemInfoDialog(self.system_report, first_run=first_run, parent=self).exec()

    def _show_system_intro(self):
        self.show_system_info(first_run=True)
        self.settings.setValue("system/report_key", self.system_report.key)
        self._schedule_update_check()

    # ====================================
    # PIPELINE PAGE
    # ====================================
    def _build_pipeline_page(self):

        page = QWidget()
        page.setObjectName("pipelinePage")
        page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        page.setStyleSheet(theme.PIPELINE_STYLE)

        sidebar = QVBoxLayout()
        sidebar.setContentsMargins(0, 0, 6, 0)
        sidebar.setSpacing(14)
        sidebar.addWidget(self._build_video_card())
        sidebar.addWidget(self._build_settings_card())
        sidebar.addWidget(self._build_process_card())
        sidebar.addStretch()

        content = QWidget()
        content.setObjectName("sidebarContent")
        content.setLayout(sidebar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        scroll.setFixedWidth(SIDEBAR_WIDTH)

        layout = QHBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)
        layout.addWidget(scroll)
        layout.addWidget(self._build_preview_area(), stretch=1)

        return page

    def _build_video_card(self):

        card = StepCard(1, "Video", "Rekam objek dari banyak sudut secara perlahan")

        self.drop_zone = DropZone(VIDEO_EXTENSIONS)
        self.drop_zone.file_dropped.connect(self.set_video)
        self.drop_zone.set_has_video(False)

        self.video_icon = QLabel()
        self.video_icon.setFixedSize(40, 40)
        self.video_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_icon.setObjectName("videoIcon")
        self.video_icon.setPixmap(make_icon("video", theme.ACCENT, 24).pixmap(QSize(24, 24)))

        self.video_label = make_label("Seret video ke sini", "videoName")
        self.video_path_label = make_label("atau pilih file MP4, MOV, MKV...", "videoPath")

        for label in (self.video_label, self.video_path_label):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setMinimumWidth(10)

        texts = QVBoxLayout()
        texts.setSpacing(1)
        texts.addWidget(self.video_label)
        texts.addWidget(self.video_path_label)

        self.upload_button = make_button("Pilih", "secondary", "upload", handler=self.select_video)

        zone = QHBoxLayout(self.drop_zone)
        zone.setContentsMargins(12, 10, 10, 10)
        zone.setSpacing(10)
        zone.addWidget(self.video_icon)
        zone.addLayout(texts, stretch=1)
        zone.addWidget(self.upload_button)

        card.body.addWidget(self.drop_zone)
        return card

    def _build_settings_card(self):

        card = StepCard(2, "Pengaturan", "Mode komputasi, kualitas training dan folder hasil")

        self.mode_input = ArrowComboBox()
        for mode in MODES.values():
            self.mode_input.addItem(mode.label, mode.key)

        if not self.normal_available:
            self.mode_input.model().item(self.mode_input.findData(NORMAL)).setEnabled(False)

        self.quality_input = ArrowComboBox()
        for preset in QUALITY_PRESETS.values():
            self.quality_input.addItem(preset.label, preset.key)
            self.quality_input.setItemData(self.quality_input.count() - 1, preset.tooltip, Qt.ItemDataRole.ToolTipRole)
        self.quality_input.setToolTip(
            "Keseimbangan antara ketajaman hasil, lama proses dan beban VGA/CPU. "
            "Mengatur resolusi training dan jumlah iterasi."
        )

        self.mode_hint = make_label("", "hint", wrap=True)

        self.fps_input = ArrowSpinBox()
        self.fps_input.setRange(1, 30)
        self.fps_input.setValue(2)
        self.fps_input.setSuffix(" fps")
        self.fps_input.setToolTip(
            "Jumlah frame yang diambil per detik video. Total 60-200 frame memberi hasil terbaik. "
            "Dari tiap jeda, frame paling tajam (tidak blur) yang dipilih otomatis."
        )

        self.iteration_input = ArrowSpinBox()
        self.iteration_input.setRange(100, 100000)
        self.iteration_input.setSingleStep(500)
        self.iteration_input.setValue(5000)
        self.iteration_input.setGroupSeparatorShown(True)
        self.iteration_input.setToolTip(
            "Semakin banyak iterasi, hasil semakin tajam tetapi training lebih lama. "
            "Jadwal training otomatis menyesuaikan jumlah iterasi; 5000 seimbang, 7000-10000 lebih detail."
        )

        self.save_iteration_input = ArrowSpinBox()
        self.save_iteration_input.setRange(100, 100000)
        self.save_iteration_input.setSingleStep(500)
        self.save_iteration_input.setValue(2500)
        self.save_iteration_input.setGroupSeparatorShown(True)
        self.save_iteration_input.setToolTip(
            "Simpan hasil sementara setiap N iterasi (hasil akhir selalu disimpan)."
        )

        self.object_only_input = ToggleSwitch("Objek utama saja (hapus latar)")
        self.object_only_input.setToolTip(
            "Setelah training, hanya objek yang menjadi fokus video yang disimpan: "
            "lantai/meja, dinding dan noise yang melayang dibuang. Scene penuh "
            "tetap tersimpan dan bisa ditampilkan dari panel Hasil."
        )
        self.object_only_input.setChecked(self.settings.value("result/object_only", True, type=bool))
        self.object_only_input.toggled.connect(lambda on: self.settings.setValue("result/object_only", on))

        self.live_preview_input = ToggleSwitch("Preview langsung saat proses")
        self.live_preview_input.setToolTip(
            "Tampilkan hasil sementara di Preview 3D selama proses: frame video, "
            "titik 3D dari COLMAP yang terus bertambah, lalu Gaussian yang makin "
            "tajam selama training. Training bisa sedikit lebih lambat."
        )
        self.live_preview_input.setChecked(self.settings.value("preview/live", True, type=bool))
        self.live_preview_input.toggled.connect(lambda on: self.settings.setValue("preview/live", on))

        # =========================
        # FOLDER HASIL
        # =========================
        self.folder_name_input = QLineEdit()
        self.folder_name_input.setMaxLength(FOLDER_NAME_MAX)
        self.folder_name_input.setPlaceholderText("Otomatis (nama video + waktu)")
        self.folder_name_input.setClearButtonEnabled(True)
        self.folder_name_input.setToolTip(
            "Nama folder tempat hasil proses disimpan, misalnya \"Arca_Ganesha\". "
            "Kalau nama sudah dipakai, akan ditambah _2, _3, ... sehingga hasil lama tidak tertimpa."
        )
        self.folder_name_input.textChanged.connect(self.update_folder_hint)

        self.browse_results_button = make_button("", "toolButton", "folder", icon_color=theme.TEXT)
        self.browse_results_button.setToolTip(f"Buka folder semua hasil:\n{PROJECTS_DIR}")
        self.browse_results_button.clicked.connect(lambda: os.startfile(str(PROJECTS_DIR)))

        self.folder_hint = make_label("", "hint", wrap=True)
        self.folder_hint.setTextFormat(Qt.TextFormat.PlainText)
        # a long name must wrap/clip, not widen the fixed-width sidebar
        self.folder_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(8)
        folder_row.addWidget(self.folder_name_input, stretch=1)
        folder_row.addWidget(self.browse_results_button)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        mode_row.addWidget(make_label("Mode", "fieldLabel"))
        mode_row.addWidget(self.mode_input, stretch=1)
        self.mode_input.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        quality_row = QHBoxLayout()
        quality_row.setSpacing(10)
        quality_label = make_label("Kualitas", "fieldLabel")
        quality_row.addWidget(quality_label)
        quality_row.addWidget(self.quality_input, stretch=1)
        self.quality_input.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        # both combo boxes start at the same x
        width = max(make_label("Mode", "fieldLabel").sizeHint().width(), quality_label.sizeHint().width())
        for row in (mode_row, quality_row):
            row.itemAt(0).widget().setMinimumWidth(width)

        numbers = QGridLayout()
        numbers.setHorizontalSpacing(8)
        numbers.setVerticalSpacing(4)
        for column, (text, widget) in enumerate([
            ("Frame/detik", self.fps_input),
            ("Iterasi", self.iteration_input),
            ("Simpan tiap", self.save_iteration_input),
        ]):
            # share the row equally instead of asking for room for "100,000"
            widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            widget.setMinimumWidth(70)
            numbers.addWidget(make_label(text, "fieldLabel"), 0, column)
            numbers.addWidget(widget, 1, column)
            numbers.setColumnStretch(column, 1)

        card.body.addLayout(mode_row)
        card.body.addLayout(quality_row)
        card.body.addWidget(self.mode_hint)
        card.body.addLayout(numbers)
        card.body.addSpacing(2)
        card.body.addWidget(self.object_only_input)
        card.body.addWidget(self.live_preview_input)
        card.body.addSpacing(4)
        card.body.addWidget(make_label("Nama folder hasil", "fieldLabel"))
        card.body.addLayout(folder_row)
        card.body.addWidget(self.folder_hint)

        self.update_folder_hint()
        return card

    def update_folder_hint(self):
        """Tunjukkan nama folder yang benar-benar akan dibuat."""

        typed = self.folder_name_input.text()
        name = sanitize_folder_name(typed)

        if not name:
            if typed.strip():
                self.folder_hint.setText("Nama tidak berisi huruf/angka, folder dibuat otomatis.")
            else:
                self.folder_hint.setText("Kosongkan untuk nama otomatis.")
            return

        folder = unique_project_dir(name).name
        text = f"Disimpan ke: projects/{folder}"
        if folder != name:
            text += f"  (\"{name}\" sudah dipakai)"
        self.folder_hint.setText(text)

    def _build_process_card(self):

        card = StepCard(3, "Proses", "Ekstrak frame, rekonstruksi kamera, lalu training")

        self.start_button = make_button("Mulai Proses", "primary", "play", handler=self.start_pipeline)
        self.cancel_button = make_button("Batal", "danger", "stop", handler=self.cancel_pipeline)
        self.cancel_button.setEnabled(False)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.start_button, stretch=1)
        buttons.addWidget(self.cancel_button)

        self.stage_tracker = StageTracker(tracker_stages(stage_plan(MODES[NORMAL], MODES[NORMAL].default_iterations)))

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setTextVisible(False)

        self.percent_label = make_label("0%", "percentText")
        self.percent_label.setMinimumWidth(36)
        self.percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        bar = QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(self.progress, stretch=1)
        bar.addWidget(self.percent_label)

        self.status_label = make_label("Siap. Pilih video lalu tekan Mulai Proses.", "statusText", wrap=True)

        card.body.addLayout(buttons)
        card.body.addSpacing(4)
        card.body.addWidget(self.stage_tracker)
        card.body.addLayout(bar)
        card.body.addWidget(self.status_label)
        return card

    def _build_result_bar(self):
        """Bilah di bawah viewer: info hasil yang terbuka dan aksinya."""

        bar = QFrame()
        bar.setObjectName("card")

        icon = QLabel()
        icon.setObjectName("videoIcon")
        icon.setFixedSize(38, 38)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setPixmap(make_icon("cube", theme.ACCENT, 22).pixmap(QSize(22, 22)))

        self.result_label = make_label("Belum ada hasil yang dibuka", "resultText")
        self.result_label.setMinimumWidth(10)

        self.object_view_button = make_button("Tampilkan Objek Utama", "accentSoft", "cube")
        self.object_view_button.setEnabled(False)
        self.object_view_button.setToolTip(
            "Beralih antara objek utama yang sudah dipisahkan dan scene hasil rekonstruksi penuh."
        )
        self.object_view_button.clicked.connect(self.toggle_object_view)

        self.open_ply_button = make_button("Buka .ply", "secondary", "file", handler=self.open_ply)
        self.open_folder_button = make_button("Folder Hasil", "secondary", "folder", handler=self.open_result_folder)
        self.open_folder_button.setEnabled(False)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)
        layout.addWidget(icon)
        layout.addWidget(self.result_label, stretch=1)
        layout.addWidget(self.object_view_button)
        layout.addWidget(self.open_ply_button)
        layout.addWidget(self.open_folder_button)
        return bar

    def _build_preview_area(self):

        # =========================
        # 3D PREVIEW
        # =========================
        self.viewer = SplatViewer()
        self.viewer.set_corner_radius(13)
        self.live_preview = LivePreviewController(self.viewer, log=lambda text: self.update_logs(text), parent=self)

        viewer_frame = QFrame()
        viewer_frame.setObjectName("viewerFrame")
        frame_layout = QVBoxLayout(viewer_frame)
        frame_layout.setContentsMargins(1, 1, 1, 1)
        frame_layout.addWidget(self.viewer)

        self.preview_tab = QWidget()
        preview_layout = QVBoxLayout(self.preview_tab)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(12)
        preview_layout.addWidget(viewer_frame, stretch=1)
        preview_layout.addWidget(self._build_result_bar())

        # =========================
        # LOG
        # =========================
        self.logs = QPlainTextEdit()
        self.logs.setObjectName("console")
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(20000)
        self.logs.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.logs.setPlaceholderText("Log proses akan muncul di sini.")
        self.log_highlighter = LogHighlighter(self.logs.document())

        # =========================
        # TABS + TOOLBAR
        # =========================
        self.tabs = QTabWidget()
        self.tabs.addTab(self.preview_tab, make_icon("cube", theme.ACCENT_TEXT, 16), "Preview 3D")
        self.tabs.addTab(self.logs, make_icon("terminal", theme.ACCENT_TEXT, 16), "Log")

        quality = PreviewQualitySelector(arrow_color=theme.ACCENT_TEXT)
        quality.label.setObjectName("fieldLabel")

        self.reset_view_button = make_button("Reset", "toolButton", "reset", icon_color=theme.TEXT)
        self.reset_view_button.setToolTip("Kembali ke sudut pandang awal (R / klik ganda)")
        self.reset_view_button.clicked.connect(self.viewer.reset_view)

        self.background_button = make_button("Latar", "toolButton", "contrast", icon_color=theme.TEXT)
        self.background_button.setToolTip("Ganti latar hitam / putih (B)")
        self.background_button.clicked.connect(self.viewer.toggle_background)

        self.preview_tools = QWidget()
        tools = QHBoxLayout(self.preview_tools)
        tools.setContentsMargins(0, 0, 0, 10)
        tools.setSpacing(8)
        tools.addWidget(quality)
        tools.addSpacing(4)
        tools.addWidget(self.reset_view_button)
        tools.addWidget(self.background_button)

        self.tabs.setCornerWidget(self.preview_tools, Qt.Corner.TopRightCorner)
        self.tabs.currentChanged.connect(
            lambda _: self.preview_tools.setVisible(self.tabs.currentWidget() is self.preview_tab)
        )

        return self.tabs

    # ====================================
    # NAVIGATION
    # ====================================
    def _build_nav_bar(self):

        bar = QFrame()
        bar.setObjectName("navBar")

        logo = QLabel()
        logo.setPixmap(brand_pixmap(34))

        brand = QVBoxLayout()
        brand.setSpacing(0)
        brand.addWidget(make_label(APP_NAME, "brandName"))
        brand.addWidget(make_label("Gaussian Splatting Studio", "brandTagline"))

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons = {}

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 10, 18, 10)
        layout.setSpacing(8)
        layout.addWidget(logo)
        layout.addSpacing(4)
        layout.addLayout(brand)
        layout.addSpacing(28)

        for text, icon, page in [
            ("Rekonstruksi 3D", "cube", self.pipeline_page),
        ]:
            button = QPushButton(text)
            button.setObjectName("navTab")
            button.setIcon(make_icon(icon, "#ffffff", 18))
            button.setIconSize(QSize(17, 17))
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setChecked(page is self.pipeline_page)
            button.clicked.connect(lambda _, target=page: self.pages.setCurrentWidget(target))
            self.nav_group.addButton(button)
            self.nav_buttons[page] = button
            layout.addWidget(button)

        layout.addStretch()
        layout.addWidget(make_label(f"v{APP_VERSION}", "versionChip"))
        layout.addSpacing(4)

        system_button = QPushButton("Info Sistem")
        system_button.setObjectName("navMenu")
        system_button.setIcon(make_icon("info", theme.NAV_TEXT, 16))
        system_button.setCursor(Qt.CursorShape.PointingHandCursor)
        system_button.setToolTip(
            "VGA/CPU yang terdeteksi dan fitur yang bisa dipakai\n"
            f"Saat ini: {self.system_report.title}"
        )
        system_button.clicked.connect(lambda: self.show_system_info())
        layout.addWidget(system_button)

        menu = QMenu(self)
        menu.addAction(make_icon("download", theme.ACCENT_TEXT, 16), "Cek Pembaruan Sekarang",
                       lambda: self.check_for_updates(manual=True))
        menu.addSeparator()

        auto_check = menu.addAction("Cek otomatis saat aplikasi dibuka")
        auto_check.setCheckable(True)
        auto_check.setChecked(self.settings.value("update/auto_check", True, type=bool))
        auto_check.toggled.connect(lambda on: self.settings.setValue("update/auto_check", on))

        update_button = QPushButton("Pembaruan")
        update_button.setObjectName("navMenu")
        update_button.setIcon(make_icon("download", theme.NAV_TEXT, 16))
        update_button.setCursor(Qt.CursorShape.PointingHandCursor)
        update_button.setMenu(menu)
        layout.addWidget(update_button)

        return bar

    def _build_update_banner(self):

        self.update_banner = QFrame()
        self.update_banner.setObjectName("updateBanner")
        self.update_banner.hide()

        icon = QLabel()
        icon.setPixmap(make_icon("info", "#5a3a14", 18).pixmap(QSize(18, 18)))

        self.update_banner_label = QLabel()

        view_button = QPushButton("Lihat Pembaruan")
        view_button.setCursor(Qt.CursorShape.PointingHandCursor)
        view_button.clicked.connect(lambda: self.show_update_dialog(self.available_update))

        dismiss_button = QPushButton("Nanti")
        dismiss_button.setObjectName("dismiss")
        dismiss_button.setCursor(Qt.CursorShape.PointingHandCursor)
        dismiss_button.clicked.connect(self.update_banner.hide)

        layout = QHBoxLayout(self.update_banner)
        layout.setContentsMargins(18, 7, 14, 7)
        layout.addWidget(icon)
        layout.addWidget(self.update_banner_label)
        layout.addStretch()
        layout.addWidget(view_button)
        layout.addWidget(dismiss_button)

        return self.update_banner

    # ====================================
    # UPDATE
    # ====================================
    def check_for_updates(self, manual=False):

        if self.update_check and self.update_check.isRunning():
            return

        self.update_check_manual = manual
        self.update_check = UpdateCheckWorker()
        self.update_check.result_signal.connect(self.update_check_finished)
        self.update_check.start()

    def update_check_finished(self, info, error):

        manual = self.update_check_manual

        # Cek otomatis tidak boleh mengganggu, misalnya saat sedang offline.
        if error:
            if manual:
                QMessageBox.warning(self, "Pembaruan", error)
            return

        if info is None:
            if manual:
                QMessageBox.information(self, "Pembaruan", f"Anda sudah memakai versi terbaru ({APP_VERSION}).")
            return

        if manual:
            self.show_update_dialog(info)
            return

        if info.version == self.settings.value("update/skipped_version", "", type=str):
            return

        self.available_update = info
        self.update_banner_label.setText(f"SplatForge3D {info.version} tersedia.")
        self.update_banner.show()

    def show_update_dialog(self, info):

        if self.worker and self.worker.isRunning():
            QMessageBox.information(
                self,
                "Pembaruan",
                "Pipeline sedang berjalan. Pasang pembaruan setelah prosesnya selesai."
            )
            return

        self.update_banner.hide()

        dialog = UpdateDialog(info, self)
        dialog.exec()

        if dialog.skip_version:
            self.settings.setValue("update/skipped_version", info.version)

        if dialog.installer_path:
            self.install_update(dialog.installer_path)

    def install_update(self, installer_path):

        try:
            launch_installer(installer_path)
        except OSError as e:
            QMessageBox.critical(self, "Pembaruan Gagal", f"Installer tidak dapat dijalankan:\n{e}")
            return

        QApplication.instance().quit()

    # ====================================
    # COMPUTE MODE
    # ====================================
    def current_mode(self):
        """Mode komputasi dengan resolusi/iterasi dari preset kualitas."""

        preset = QUALITY_PRESETS.get(self.quality_input.currentData(), QUALITY_PRESETS[BALANCED])
        return apply_quality(MODES[self.mode_input.currentData()], preset)

    def compute_mode_changed(self):

        mode = self.current_mode()

        self.settings.setValue("compute/mode", mode.key)
        self.settings.setValue("compute/quality", self.quality_input.currentData())
        self.iteration_input.setValue(mode.default_iterations)
        self.save_iteration_input.setValue(mode.default_save_every)

        side = f"{mode.max_train_image_side} px" if mode.max_train_image_side else "penuh"
        if mode.key == NORMAL:
            hint = (
                f"Memakai VGA {self.gpu.name} ({self.gpu.memory_gb:.0f} GB). "
                f"Resolusi training {side}."
            )
        else:
            hint = (
                "Memakai CPU saja. Training jauh lebih lama, resolusi dan detail "
                f"dibatasi ({side}, maks. {mode.max_gaussians:,} Gaussian)."
            )
            if self.system_report.slow_reason:
                hint += " " + self.system_report.slow_reason

        self.mode_hint.setText(hint)

    # ====================================
    # SELECT VIDEO
    # ====================================
    def select_video(self):

        file, _ = QFileDialog.getOpenFileName(
            self,
            "Pilih Video",
            "",
            "Video (*.mp4 *.mov *.avi *.mkv *.webm *.m4v);;Semua File (*)"
        )

        if file:
            self.set_video(file)

    def set_video(self, path):

        if self.busy():
            return

        self.video_path = path
        self._set_elided(self.video_label, Path(path).name)
        self._set_elided(self.video_path_label, str(Path(path).parent))
        self.drop_zone.setToolTip(path)
        self.upload_button.setText("Ganti")
        self.drop_zone.set_has_video(True)
        self.status_label.setText("Video siap. Tekan Mulai Proses.")

    @staticmethod
    def _set_elided(label, text):
        width = max(label.width(), 170)
        label.setText(label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, width))

    # ====================================
    # START PIPELINE
    # ====================================
    def start_pipeline(self):

        if not self.video_path:

            QMessageBox.warning(
                self,
                "Video Belum Dipilih",
                "Pilih atau seret video terlebih dahulu."
            )

            return

        iterations = self.iteration_input.value()
        fps = self.fps_input.value()
        save_iterations = self.save_iteration_input.value()
        isolate_object = self.object_only_input.isChecked()
        live_preview = self.live_preview_input.isChecked()
        mode = self.current_mode()
        plan = stage_plan(mode, iterations, isolate_object)

        self.logs.clear()

        if live_preview:
            # follow the reconstruction in the 3D preview, the log is one click away
            self.tabs.setCurrentWidget(self.preview_tab)
            self.current_ply = None
            self.result_label.setText("Preview langsung sedang berjalan...")
            self.live_preview.start()
        else:
            self.tabs.setCurrentWidget(self.logs)

        self.stage_tracker.set_stages(tracker_stages(plan))
        self.stage_tracker.start()

        self.set_running(True)

        self.update_progress(0)
        self.status_label.setText("Memulai...")

        # =========================
        # CREATE WORKER
        # =========================
        self.worker = PipelineWorker(
            self.video_path,
            fps,
            iterations,
            save_iterations,
            mode,
            isolate_object=isolate_object,
            live_preview=live_preview,
            folder_name=self.folder_name_input.text(),
            plan=plan
        )

        # =========================
        # CONNECT SIGNALS
        # =========================
        self.worker.log_signal.connect(self.update_logs)
        self.worker.progress_signal.connect(self.update_progress)
        self.worker.status_signal.connect(self.status_label.setText)
        self.worker.finished_signal.connect(self.pipeline_finished)
        self.worker.preview_signal.connect(self.live_preview.handle)

        # =========================
        # START THREAD
        # =========================
        self.worker.start()

    def cancel_pipeline(self):

        if self.worker and self.worker.isRunning():
            self.status_label.setText("Membatalkan...")
            self.cancel_button.setEnabled(False)
            self.worker.cancel()

    def set_running(self, running):

        self.start_button.setEnabled(not running)
        self.upload_button.setEnabled(not running)
        self.drop_zone.setEnabled(not running)
        self.open_ply_button.setEnabled(not running)
        self.mode_input.setEnabled(not running)
        self.quality_input.setEnabled(not running)
        self.live_preview_input.setEnabled(not running)
        self.object_only_input.setEnabled(not running)
        self.folder_name_input.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.update_object_button()

    # ====================================
    # UPDATE LOGS
    # ====================================
    def update_logs(self, text):

        self.logs.appendPlainText(text)

    # ====================================
    # UPDATE PROGRESS
    # ====================================
    def update_progress(self, value):

        self.progress.setValue(value)
        self.percent_label.setText(f"{value}%")
        self.stage_tracker.set_value(value)

    # ====================================
    # FINISHED
    # ====================================
    def pipeline_finished(self, success, message, ply_path):

        live = self.live_preview.active
        self.live_preview.stop()
        self.set_running(False)
        self.update_folder_hint()  # nama tadi kini terpakai, berikutnya jadi _2

        if self.worker and self.worker.pipeline.project:
            self.result_dir = self.worker.pipeline.project.root
            self.open_folder_button.setEnabled(True)

        if not success:
            cancelled = "cancelled" in message.lower()
            self.stage_tracker.finish(False)
            self.status_label.setText("Dibatalkan." if cancelled else message.splitlines()[0])
            self.logs.appendPlainText(message)
            if live:
                self.result_label.setText(
                    "Proses berhenti. Yang terlihat adalah preview terakhir, bukan hasil akhir."
                )
            if not cancelled:
                QMessageBox.critical(self, "Proses Gagal", message)
            return

        self.update_progress(100)
        self.stage_tracker.finish(True)
        self.logs.appendPlainText("Pipeline Finished")

        self.show_result(ply_path)
        self.status_label.setText("Selesai! Hasil ditampilkan di Preview 3D.")

    # ====================================
    # RESULT / PREVIEW
    # ====================================
    def show_result(self, ply_path):

        self.tabs.setCurrentWidget(self.preview_tab)

        try:
            self.viewer.load_ply(ply_path)
        except Exception as e:
            QMessageBox.critical(self, "Preview Gagal", f"Preview 3D tidak dapat dibuka:\n{e}")
            return

        # <project>/output/point_cloud/iteration_N/point_cloud.ply
        ply_path = Path(ply_path)
        self.current_ply = ply_path
        self.update_object_button()

        if ply_path.parent.parent.name == "point_cloud":
            self.result_dir = ply_path.parents[3]
            project = f"{self.result_dir.name} · {ply_path.parent.name.replace('_', ' ')}"
        else:
            self.result_dir = ply_path.parent
            project = ply_path.parent.name
        self.open_folder_button.setEnabled(True)

        kind = "Objek utama" if is_object_ply(ply_path) else "Scene penuh"
        self.result_label.setText(
            f"<b>{kind}</b> &nbsp;·&nbsp; {self.viewer.renderer.count:,} Gaussian<br>"
            f"<span style='color:{theme.FAINT}; font-size:11px'>{html.escape(project)}</span>"
        )
        self.result_label.setToolTip(str(ply_path))

    # ====================================
    # MAIN OBJECT / FULL SCENE
    # ====================================
    def busy(self):
        return any(w is not None and w.isRunning() for w in (self.worker, self.isolation))

    def update_object_button(self):

        if self.current_ply is None or self.busy():
            self.object_view_button.setEnabled(False)
            return

        if is_object_ply(self.current_ply):
            self.object_view_button.setText("Tampilkan Scene Penuh")
            self.object_view_button.setIcon(make_icon("scene", theme.ACCENT_TEXT, 18))
            self.object_view_button.setEnabled(full_scene_ply_for(self.current_ply).exists())
        else:
            exists = has_current_object(self.current_ply)
            self.object_view_button.setText("Tampilkan Objek Utama" if exists else "Pisahkan Objek Utama")
            self.object_view_button.setIcon(make_icon("cube", theme.ACCENT_TEXT, 18))
            self.object_view_button.setEnabled(True)

    def toggle_object_view(self):

        if self.current_ply is None or self.busy():
            return

        if is_object_ply(self.current_ply):
            self.show_result(str(full_scene_ply_for(self.current_ply)))
            return

        object_ply = object_ply_for(self.current_ply)
        if has_current_object(self.current_ply):
            self.show_result(str(object_ply))
            return

        # result opened from disk or trained without the option: isolate now
        self.status_label.setText("Memisahkan objek utama...")
        self.logs.appendPlainText(f"===== Isolating main object: {self.current_ply} =====")

        self.isolation = IsolationWorker(str(self.current_ply))
        self.isolation.log_signal.connect(self.update_logs)
        self.isolation.finished_signal.connect(self.isolation_finished)
        self.isolation.finished.connect(self.update_object_button)
        self.isolation.start()

        self.open_ply_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.update_object_button()

    def isolation_finished(self, success, message, object_ply):

        self.open_ply_button.setEnabled(True)
        self.start_button.setEnabled(True)
        self.logs.appendPlainText(message)

        if not success:
            self.status_label.setText("Objek utama tidak dapat dipisahkan.")
            QMessageBox.warning(
                self,
                "Objek Utama",
                f"Objek utama tidak dapat dipisahkan dari scene:\n{message}"
            )
            return

        self.show_result(object_ply)
        self.status_label.setText("Objek utama berhasil dipisahkan.")

    def open_ply(self):

        file, _ = QFileDialog.getOpenFileName(
            self,
            "Buka Gaussian Splat",
            str(PROJECTS_DIR),
            "Gaussian Splat (*.ply)"
        )

        if not file:
            return

        self.show_result(file)

    def open_path(self, path):

        if not Path(path).is_file():
            return

        if path.lower().endswith(".ply"):
            self.show_result(path)
        else:
            self.set_video(path)

    def open_result_folder(self):

        if self.result_dir and Path(self.result_dir).exists():
            os.startfile(str(self.result_dir))

    def closeEvent(self, event):

        if self.worker and self.worker.isRunning():

            answer = QMessageBox.question(
                self,
                "Proses Berjalan",
                "Proses masih berjalan. Hentikan dan keluar?"
            )

            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

            self.worker.cancel()
            self.worker.wait(10000)

        if self.update_check and self.update_check.isRunning():
            self.update_check.wait()

        if self.isolation and self.isolation.isRunning():
            self.isolation.wait()

        event.accept()
