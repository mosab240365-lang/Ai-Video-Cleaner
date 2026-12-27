"""Colours and style sheet of the dark interface."""

from pathlib import Path

ASSETS = (Path(__file__).parent / "assets").as_posix()

ACCENT = "#5b9dff"
DANGER = "#ff6b6b"
OK = "#5fd08a"
WARN = "#f2b84b"
MUTED = "#8d96a5"

STYLE = """
* { font-family: "Segoe UI", "Noto Sans", "DejaVu Sans", sans-serif; font-size: 13px; }
QWidget { background: #15181d; color: #e4e8ee; }
QToolTip { background: #262b34; color: #e4e8ee; border: 1px solid #3a4250; padding: 4px; }
QLabel { background: transparent; }
QLabel[role="title"] { font-size: 22px; font-weight: 600; }
QLabel[role="heading"] { font-size: 14px; font-weight: 600; }
QLabel[role="muted"] { color: #8d96a5; }
QLabel[role="warning"] { color: #f2b84b; }
QLabel[role="error"] { color: #ff8a8a; }
QLabel[role="ok"] { color: #5fd08a; }
#nav { background: #101317; border-right: 1px solid #262b34; }
#nav QPushButton { text-align: left; padding: 11px 16px; border: none; border-radius: 6px;
    background: transparent; color: #aeb6c3; }
#nav QPushButton:hover { background: #1b2027; }
#nav QPushButton:checked { background: #223049; color: #ffffff; font-weight: 600; }
#brand { font-size: 17px; font-weight: 700; padding: 6px 8px 14px 8px; }
#card, QGroupBox { background: #1b1f26; border: 1px solid #2a303a; border-radius: 8px; }
#card QWidget, QGroupBox QWidget { background: #1b1f26; }
#card QLabel, QGroupBox QLabel { background: transparent; }
QGroupBox { margin-top: 20px; padding: 10px 10px 8px 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 2px; padding: 0 2px 4px 2px;
    color: #c5ccd8; font-weight: 600; background: transparent; }
QPushButton, QToolButton { background: #2a303a; border: 1px solid #39414e; border-radius: 6px;
    padding: 6px 12px; }
#card QPushButton, QGroupBox QPushButton, QGroupBox QToolButton { background: #2a303a; }
QPushButton:hover, QToolButton:hover { background: #343c49; }
QPushButton:pressed, QToolButton:pressed { background: #242a33; }
QPushButton:checked, QToolButton:checked { background: #28466f; border-color: #5b9dff; }
QPushButton:disabled, QToolButton:disabled { color: #626b79; background: #20252c;
    border-color: #2a303a; }
QPushButton[primary="true"] { background: #3b7be0; border-color: #5b9dff; color: white;
    font-weight: 600; }
QPushButton[primary="true"]:hover { background: #4a8af0; }
QPushButton[primary="true"]:disabled { background: #24364f; color: #71809a; border-color: #2a3d58; }
QPushButton:focus, QToolButton:focus, QComboBox:focus, QLineEdit:focus, QSpinBox:focus {
    border-color: #5b9dff; }
QComboBox, QLineEdit, QSpinBox { background: #12151a; border: 1px solid #39414e;
    border-radius: 5px; padding: 5px 8px; selection-background-color: #3b7be0; }
#card QComboBox, #card QLineEdit, #card QSpinBox, QGroupBox QComboBox, QGroupBox QLineEdit,
QGroupBox QSpinBox { background: #12151a; }
QSpinBox { padding-right: 24px; min-height: 18px; }
QSpinBox::up-button, QSpinBox::down-button { subcontrol-origin: border; width: 20px;
    border: none; background: transparent; }
QSpinBox::up-button { subcontrol-position: top right; }
QSpinBox::down-button { subcontrol-position: bottom right; }
QSpinBox::up-arrow { image: url("@/up.png"); width: 9px; height: 6px; }
QSpinBox::down-arrow, QComboBox::down-arrow { image: url("@/down.png"); width: 9px; height: 6px; }
QComboBox::drop-down { border: none; width: 24px; background: transparent; }
QComboBox QAbstractItemView { background: #1b1f26; border: 1px solid #39414e;
    selection-background-color: #28466f; }
QListWidget, QTableWidget, QPlainTextEdit { background: #12151a; border: 1px solid #2a303a;
    border-radius: 6px; outline: none; }
QListWidget::item { padding: 6px; }
QListWidget::item:selected, QTableWidget::item:selected { background: #28466f; color: white; }
QHeaderView::section { background: #1b1f26; border: none; border-bottom: 1px solid #2a303a;
    padding: 7px; color: #aeb6c3; }
QTableWidget { gridline-color: #232932; }
QTableCornerButton::section { background: #1b1f26; border: none; }
QProgressBar { background: #12151a; border: 1px solid #2a303a; border-radius: 5px;
    text-align: center; min-height: 16px; }
QProgressBar::chunk { background: #3b7be0; border-radius: 4px; }
QSlider::groove:horizontal { height: 4px; background: #343c49; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #5b9dff; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
    background: #dfe6f1; }
QCheckBox, QRadioButton { spacing: 8px; background: transparent; }
QCheckBox::indicator, QRadioButton::indicator { width: 15px; height: 15px;
    border: 1px solid #566072; background: #12151a; }
QCheckBox::indicator { border-radius: 3px; }
QRadioButton::indicator { border-radius: 8px; }
QCheckBox::indicator:checked, QRadioButton::indicator:checked { background: #5b9dff;
    border-color: #5b9dff; }
QScrollArea { border: none; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: #39414e; border-radius: 5px; min-height: 30px; }
QScrollBar:horizontal { background: transparent; height: 10px; }
QScrollBar::handle:horizontal { background: #39414e; border-radius: 5px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QSplitter::handle { background: #262b34; }
QStatusBar { background: #101317; color: #aeb6c3; border-top: 1px solid #262b34; }
""".replace("@", ASSETS)
