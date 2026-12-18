"""
Tema aplikasi: palet hangat yang sama dengan Katalog Arca (terakota di atas
krem), dipakai oleh halaman Rekonstruksi 3D, navigasi, dan dialog.
"""

# =========================
# PALET
# =========================
NAV = "#2b2622"
NAV_HOVER = "#3f3730"
NAV_TEXT = "#d8cdbf"
NAV_MUTED = "#9d9082"

SURFACE = "#f4efe6"
PANEL = "#fffdf9"
PANEL_SOFT = "#fbf6ef"
BORDER = "#e3d9c9"
BORDER_STRONG = "#d3c2ad"

TEXT = "#3a322b"
HEADING = "#2b2622"
MUTED = "#7a6d5f"
FAINT = "#a39584"

ACCENT = "#a5532f"
ACCENT_HOVER = "#8d4426"
ACCENT_LIGHT = "#c4683d"
ACCENT_SOFT = "#efdfcf"
ACCENT_TEXT = "#7c3d22"

SUCCESS = "#4a7666"
WARNING = "#b98a36"
DANGER = "#b3443a"

VIEWER_TOP = "#2c2420"
VIEWER_BOTTOM = "#120f0d"

CONSOLE = "#1f1a17"
CONSOLE_TEXT = "#e8dfd3"

UI_FONT = "Segoe UI"
TITLE_FONT = "Georgia"
MONO_FONT = "Consolas"


# =========================
# NAVIGASI + BANNER + MENU
# =========================
def apply_app_font(app):
    """Segoe UI sedikit lebih besar dari bawaan Windows agar mudah dibaca."""
    from PyQt6.QtGui import QFont
    app.setFont(QFont(UI_FONT, 10))


SHELL_STYLE = f"""
#navBar {{ background: {NAV}; border-bottom: 1px solid #1c1916; }}
#navBar QLabel {{ color: {NAV_MUTED}; background: transparent; }}
#navBar QLabel#brandName {{ color: #ffffff; font-family: "{TITLE_FONT}"; font-size: 17px; font-weight: bold; }}
#navBar QLabel#brandTagline {{ color: {NAV_MUTED}; font-size: 11px; }}
#navBar QLabel#versionChip {{
    color: {NAV_TEXT}; background: {NAV_HOVER}; border-radius: 9px;
    padding: 3px 10px; font-size: 11px;
}}
#navBar QPushButton#navTab {{
    background: transparent; color: {NAV_TEXT}; border: none; border-radius: 8px;
    padding: 8px 16px; font-weight: 600;
}}
#navBar QPushButton#navTab:hover {{ background: {NAV_HOVER}; }}
#navBar QPushButton#navTab:checked {{ background: {ACCENT}; color: #ffffff; }}
#navBar QPushButton#navMenu {{
    background: transparent; color: {NAV_TEXT}; border: 1px solid #4a4038;
    border-radius: 8px; padding: 7px 14px; font-weight: 600;
}}
#navBar QPushButton#navMenu:hover {{ background: {NAV_HOVER}; }}
#navBar QPushButton#navMenu::menu-indicator {{ image: none; width: 0; }}

#updateBanner {{ background: #f6e3c8; border-bottom: 1px solid #ead2b0; }}
#updateBanner QLabel {{ color: #5a3a14; font-weight: 600; background: transparent; }}
#updateBanner QPushButton {{
    background: {ACCENT}; color: #ffffff; border: none; border-radius: 7px; padding: 6px 14px;
    font-weight: 600;
}}
#updateBanner QPushButton:hover {{ background: {ACCENT_HOVER}; }}
#updateBanner QPushButton#dismiss {{ background: transparent; color: #5a3a14; }}
#updateBanner QPushButton#dismiss:hover {{ background: #efd4ad; }}

QMenu {{
    background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 8px; padding: 6px;
}}
QMenu::item {{ padding: 7px 26px 7px 14px; border-radius: 6px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; color: {ACCENT_TEXT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 5px 8px; }}
QMenu::indicator {{ width: 14px; height: 14px; left: 6px; }}

QToolTip {{
    background: {NAV}; color: #f4efe6; border: none; border-radius: 6px; padding: 6px 9px;
}}
"""


# =========================
# HALAMAN REKONSTRUKSI 3D
# =========================
SCROLLBAR_STYLE = _SCROLLBAR = f"""
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER_STRONG}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {FAINT}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER_STRONG}; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""

PIPELINE_STYLE = f"""
#pipelinePage {{ background: {SURFACE}; }}
#pipelinePage QLabel {{ color: {TEXT}; background: transparent; }}
#pipelinePage QScrollArea, #sidebarContent {{ background: transparent; border: none; }}

QFrame#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px; }}

QLabel#stepBadge {{
    background: {ACCENT_SOFT}; color: {ACCENT_TEXT}; border-radius: 13px;
    font-weight: bold; font-size: 12px;
}}
QLabel#cardTitle {{ color: {HEADING}; font-size: 14px; font-weight: bold; }}
QLabel#cardSubtitle {{ color: {FAINT}; font-size: 11px; }}
QLabel#fieldLabel {{ color: {MUTED}; }}
QLabel#hint {{
    background: {PANEL_SOFT}; color: {MUTED}; border: 1px solid #efe5d8;
    border-radius: 8px; padding: 7px 10px; font-size: 11px;
}}
QLabel#statusText {{ color: {MUTED}; font-size: 12px; }}
QLabel#percentText {{ color: {ACCENT_TEXT}; font-weight: bold; font-size: 12px; }}
QLabel#videoName {{ color: {HEADING}; font-weight: bold; }}
QLabel#videoPath {{ color: {FAINT}; font-size: 11px; }}
QLabel#videoIcon {{ background: {ACCENT_SOFT}; border-radius: 10px; }}
QLabel#resultText {{ color: {TEXT}; }}

QFrame#dropZone {{
    background: {PANEL_SOFT}; border: 2px dashed {BORDER_STRONG}; border-radius: 12px;
}}
QFrame#dropZone[active="true"] {{ background: #f6e6d6; border-color: {ACCENT}; }}
QFrame#dropZone[hasVideo="true"] {{ border-style: solid; border-width: 1px; border-color: {BORDER}; }}

QPushButton {{ font-weight: 600; }}
QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {ACCENT_LIGHT}, stop:1 {ACCENT});
    color: #ffffff; border: none; border-radius: 9px; padding: 10px 16px; font-size: 13px;
}}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:pressed {{ background: #763a20; }}
QPushButton#primary:disabled {{ background: #dccfbf; color: #9a8d7f; }}

QPushButton#secondary {{
    background: {PANEL}; color: {ACCENT_TEXT}; border: 1px solid #d6bea7;
    border-radius: 9px; padding: 8px 12px;
}}
QPushButton#secondary:hover {{ background: {ACCENT_SOFT}; border-color: {ACCENT_LIGHT}; }}
QPushButton#secondary:pressed {{ background: #e6cfb9; }}
QPushButton#secondary:disabled {{ background: {PANEL_SOFT}; color: #bcae9e; border-color: {BORDER}; }}

QPushButton#danger {{
    background: {PANEL}; color: {DANGER}; border: 1px solid #e2bcb3;
    border-radius: 9px; padding: 10px 14px;
}}
QPushButton#danger:hover {{ background: #f7e3de; }}
QPushButton#danger:disabled {{ background: {PANEL_SOFT}; color: #c9bcae; border-color: {BORDER}; }}

QPushButton#accentSoft {{
    background: {ACCENT_SOFT}; color: {ACCENT_TEXT}; border: none;
    border-radius: 9px; padding: 9px 12px;
}}
QPushButton#accentSoft:hover {{ background: #e8d0b9; }}
QPushButton#accentSoft:disabled {{ background: {PANEL_SOFT}; color: #bcae9e; }}

QPushButton#toolButton {{
    background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 8px; padding: 6px 11px;
}}
QPushButton#toolButton:hover {{ background: {ACCENT_SOFT}; color: {ACCENT_TEXT}; border-color: #d6bea7; }}
QPushButton#toolButton:disabled {{ color: #bcae9e; }}

QComboBox, QSpinBox, QLineEdit {{
    background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER_STRONG};
    border-radius: 8px; padding: 5px 10px; min-height: 20px;
    selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT};
}}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover {{ border-color: {FAINT}; }}
QComboBox:focus, QSpinBox:focus, QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled, QSpinBox:disabled, QLineEdit:disabled {{ background: {PANEL_SOFT}; color: {FAINT}; }}
QComboBox::drop-down {{ border: none; background: transparent; width: 26px; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QAbstractItemView {{
    background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; outline: none; padding: 4px;
    selection-background-color: {ACCENT_SOFT}; selection-color: {ACCENT_TEXT};
}}
QSpinBox {{ padding-right: 24px; }}
QSpinBox::up-button, QSpinBox::down-button {{
    subcontrol-origin: border; width: 22px; border: none; background: transparent;
}}
QSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 8px; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 8px; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: {ACCENT_SOFT}; }}
QSpinBox::up-arrow, QSpinBox::down-arrow {{ image: none; width: 0; height: 0; }}

QProgressBar {{
    background: #efe5d8; border: none; border-radius: 4px;
    max-height: 8px; min-height: 8px; color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #d58358, stop:1 {ACCENT});
}}

QTabWidget::pane {{ border: none; background: transparent; top: 0px; }}
QTabWidget::tab-bar {{ left: 0px; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {MUTED}; border: 1px solid transparent;
    border-radius: 9px; padding: 7px 16px; margin: 0 4px 10px 0; font-weight: 600;
}}
QTabBar::tab:selected {{ background: {PANEL}; color: {ACCENT_TEXT}; border-color: {BORDER}; }}
QTabBar::tab:hover:!selected {{ background: #ebe1d3; color: {TEXT}; }}

QFrame#viewerFrame {{
    background: {VIEWER_BOTTOM}; border: 1px solid #2f2823; border-radius: 14px;
}}

QPlainTextEdit#console {{
    background: {CONSOLE}; color: {CONSOLE_TEXT}; border: 1px solid #2f2823;
    border-radius: 14px; padding: 12px;
    font-family: "{MONO_FONT}"; font-size: 12px;
    selection-background-color: {ACCENT}; selection-color: #ffffff;
}}
QPlainTextEdit#console QScrollBar::handle {{ background: #4a4038; }}
QPlainTextEdit#console QScrollBar::handle:hover {{ background: #5d5148; }}
""" + _SCROLLBAR


# =========================
# DIALOG
# =========================
DIALOG_STYLE = f"""
QDialog {{ background: {SURFACE}; }}
QDialog QLabel {{ color: {TEXT}; background: transparent; }}
QLabel#dialogTitle {{ color: {HEADING}; font-family: "{TITLE_FONT}"; font-size: 20px; font-weight: bold; }}
QLabel#dialogCaption {{ color: {ACCENT}; font-size: 11px; font-weight: bold; }}
QLabel#dialogDetail {{ color: {MUTED}; }}
QPlainTextEdit {{
    background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 10px; padding: 8px;
}}
QProgressBar {{
    background: #efe5d8; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; color: transparent;
}}
QProgressBar::chunk {{ border-radius: 4px; background: {ACCENT}; }}
QPushButton {{
    background: {PANEL}; color: {ACCENT_TEXT}; border: 1px solid #d6bea7;
    border-radius: 9px; padding: 8px 14px; font-weight: 600;
}}
QPushButton:hover {{ background: {ACCENT_SOFT}; }}
QPushButton:default {{ background: {ACCENT}; color: #ffffff; border: none; }}
QPushButton:default:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#flat {{ border: none; background: transparent; color: {MUTED}; }}
QPushButton#flat:hover {{ background: #ebe1d3; color: {TEXT}; }}
""" + _SCROLLBAR
