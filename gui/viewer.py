"""
脉冲多聚焦融合与自动对焦 PC 离线可视化工具 (PyQt5)

支持直接加载本地脉冲聚焦堆栈文件 (.dat / .npy / .npz)，提供两大视图:
1. AutoFocus View:
   - 支持在 TFP 预览图上鼠标框选矩形 ROI (默认全局)
   - 计算并绘制脉冲离散度 (SD)、光强变化 (Light Intensity) 与 TFP 梯度 (Gradient) 三条曲线
   - 自动对焦完成后以 TFI 重建回放脉冲聚焦堆栈
2. FocusFusion View:
   - 执行双聚焦搜索 (Global -> SDBD-Net -> ROI-A/ROI-B) 与 MFSPCS-Net 多聚焦融合重建
   - 支持 Gamma 校正、镜像显示与导出融合结果图像

运行方式:
    python gui/viewer.py
"""

from pathlib import Path
import sys
import time
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from PyQt5.QtCore import QPoint, QRect, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spike_mff.core.focus_measure import evaluate_focus_stack
from spike_mff.core.reconstruction import (
    compute_light_intensity_curve,
    compute_tfp_gradient_curve,
    reconstruct_tfi,
    reconstruct_tfp,
)
from spike_mff.core.spike_io import (
    apply_display_mirror,
    apply_gamma_correction,
    load_spike_file,
    save_spike_file,
)
from spike_mff.pipeline import DualFocusConfig, DualFocusPipeline, DualFocusResult


def numpy_gray_to_qpixmap(img: np.ndarray, target_w: int, target_h: int) -> QPixmap:
    arr = np.clip(img * 255.0, 0, 255).astype(np.uint8) if img.dtype != np.uint8 else img
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    return QPixmap.fromImage(qimg).scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class CurvePlotWidget(QWidget):
    """实时折线曲线控件 (SD / Light Intensity / Gradient)。"""

    def __init__(self, title: str, bg_color: str = "#E8EEF8", line_color: str = "#1E5AA8", parent=None) -> None:
        super().__init__(parent)
        self.title = title
        self.bg_color = QColor(bg_color)
        self.line_color = QColor(line_color)
        self.values = np.array([], dtype=np.float64)
        self.peak_index: Optional[int] = None
        self.setMinimumHeight(140)

    def set_curve(self, values: np.ndarray, highlight_peak: bool = False) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        self.peak_index = int(np.argmax(self.values)) if (highlight_peak and self.values.size > 0) else None
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        painter.fillRect(rect, self.bg_color)

        margin_l, margin_r, margin_t, margin_b = 46, 16, 26, 24
        plot_w = max(10, rect.width() - margin_l - margin_r)
        plot_h = max(10, rect.height() - margin_t - margin_b)

        painter.setPen(QColor("#222222"))
        painter.setFont(QFont("SansSerif", 10, QFont.Bold))
        painter.drawText(QRect(0, 4, rect.width(), 20), Qt.AlignCenter, self.title)

        painter.setPen(QPen(QColor("#666666"), 1))
        painter.drawRect(margin_l, margin_t, plot_w, plot_h)

        if self.values.size < 2:
            return

        vmin, vmax = float(np.min(self.values)), float(np.max(self.values))
        span = max(vmax - vmin, 1e-9)

        painter.setFont(QFont("SansSerif", 8))
        for i in range(5):
            frac = i / 4.0
            y = int(margin_t + plot_h * (1.0 - frac))
            painter.setPen(QColor("#555555"))
            painter.drawText(4, y + 4, f"{vmin + frac * span:.2f}")

        painter.setPen(QPen(self.line_color, 2))
        n = self.values.size
        pts = [
            QPoint(
                int(margin_l + (idx / max(n - 1, 1)) * plot_w),
                int(margin_t + plot_h * (1.0 - (v - vmin) / span)),
            )
            for idx, v in enumerate(self.values)
        ]
        for i in range(len(pts) - 1):
            painter.drawLine(pts[i], pts[i + 1])

        if self.peak_index is not None and 0 <= self.peak_index < len(pts):
            pk = pts[self.peak_index]
            painter.setPen(QPen(QColor("#D93025"), 2))
            painter.setBrush(QColor("#D93025"))
            painter.drawEllipse(pk, 4, 4)
            painter.drawText(pk.x() + 6, max(margin_t + 12, pk.y() - 4), f"Peak #{self.peak_index}")


class ROISelectableImageLabel(QLabel):
    """支持鼠标左键框选矩形 ROI、右键清除 ROI 的图像控件。"""

    roi_changed = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #111111; border: 1px solid #444444;")
        self._dragging = False
        self._p0 = QPoint()
        self._p1 = QPoint()
        self._roi_rect: Optional[QRect] = None

    def clear_roi(self) -> None:
        self._roi_rect = None
        self.roi_changed.emit(None)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._p0 = self._p1 = event.pos()
            self._roi_rect = QRect(self._p0, self._p1).normalized()
            self.update()
        elif event.button() == Qt.RightButton:
            self.clear_roi()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._p1 = event.pos()
            self._roi_rect = QRect(self._p0, self._p1).normalized()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            rect = QRect(self._p0, event.pos()).normalized()
            if rect.width() < 8 or rect.height() < 8:
                self.clear_roi()
            else:
                self._roi_rect = rect
                w, h = max(self.width(), 1), max(self.height(), 1)
                self.roi_changed.emit(
                    (max(0.0, rect.top() / h), min(1.0, rect.bottom() / h), max(0.0, rect.left() / w), min(1.0, rect.right() / w))
                )
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._roi_rect is not None:
            painter = QPainter(self)
            painter.setPen(QPen(QColor("#FFD700"), 2, Qt.DashLine))
            painter.drawRect(self._roi_rect)


class AutoFocusWorker(QThread):
    progress_sig = pyqtSignal(int)
    finished_sig = pyqtSignal(dict)
    error_sig = pyqtSignal(str)

    def __init__(self, stack: np.ndarray, roi_mask: Optional[np.ndarray], window_size: int = 80, stride: int = 40) -> None:
        super().__init__()
        self.stack = stack
        self.roi_mask = roi_mask
        self.window_size = window_size
        self.stride = stride

    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            self.progress_sig.emit(20)
            centers, sd_scores, best_frame = evaluate_focus_stack(
                self.stack, window_size=self.window_size, stride=self.stride, roi_mask=self.roi_mask
            )
            calc_ms = (time.perf_counter() - t0) * 1000.0
            self.progress_sig.emit(65)

            lum_curve = compute_light_intensity_curve(self.stack, num_bins=60, roi_mask=self.roi_mask)
            _, grad_curve = compute_tfp_gradient_curve(
                self.stack, window_size=self.window_size, stride=self.stride, roi_mask=self.roi_mask
            )
            best_tfp = reconstruct_tfp(self.stack, center_idx=best_frame, window_size=50)
            total_ms = (time.perf_counter() - t0) * 1000.0
            self.progress_sig.emit(100)

            self.finished_sig.emit(
                {
                    "centers": centers,
                    "sd_scores": sd_scores,
                    "lum_curve": lum_curve,
                    "grad_curve": grad_curve,
                    "best_frame": best_frame,
                    "best_tfp": best_tfp,
                    "calc_ms": calc_ms,
                    "total_ms": total_ms,
                }
            )
        except Exception as exc:
            self.error_sig.emit(str(exc))


class FocusFusionWorker(QThread):
    finished_sig = pyqtSignal(object)
    error_sig = pyqtSignal(str)

    def __init__(self, stack: np.ndarray, pipeline: DualFocusPipeline) -> None:
        super().__init__()
        self.stack = stack
        self.pipeline = pipeline

    def run(self) -> None:
        try:
            self.finished_sig.emit(self.pipeline.run(self.stack))
        except Exception as exc:
            self.error_sig.emit(str(exc))


class SpikeMultiFocusViewer(QMainWindow):
    """纯软件 PC 端脉冲自动对焦曲线与多聚焦融合可视化主窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SpikeMultiFocus Viewer (AutoFocus & Multi-Focus Spike Fusion)")
        self.resize(1200, 740)

        self._stack: Optional[np.ndarray] = None
        self._last_result: Optional[DualFocusResult] = None
        self._roi_norm: Optional[Tuple[float, float, float, float]] = None
        self._tfi_idx = 0
        self._stack_idx = 0
        self._af_worker: Optional[AutoFocusWorker] = None
        self._ff_worker: Optional[FocusFusionWorker] = None

        self._tfi_timer = QTimer(self)
        self._tfi_timer.timeout.connect(self._on_tfi_tick)
        self._stack_timer = QTimer(self)
        self._stack_timer.timeout.connect(self._on_stack_tick)

        self._build_ui()

    def _build_ui(self) -> None:
        tabs = QTabWidget()
        tabs.setTabPosition(QTabWidget.West)
        tabs.addTab(self._build_autofocus_tab(), "AutoFocus")
        tabs.addTab(self._build_fusion_tab(), "FocusFusion")
        self.setCentralWidget(tabs)

    def _build_autofocus_tab(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)

        bar = QHBoxLayout()
        btn_load = QPushButton("LOAD SPIKE FILE")
        btn_run = QPushButton("START FOCUS EVAL")
        btn_save = QPushButton("SAVE SPIKE")
        self.af_progress = QProgressBar()
        self.af_progress.setRange(0, 100)
        self.af_progress.setFixedWidth(200)
        for b in (btn_load, btn_run, btn_save):
            b.setMinimumHeight(32)
            bar.addWidget(b)
        bar.addStretch()
        bar.addWidget(self.af_progress)
        root.addLayout(bar)

        info = QHBoxLayout()
        self.lbl_af_status = QLabel("Status: Pending (请先加载 .dat / .npy 脉冲堆栈)")
        self.lbl_af_time = QLabel("CALC-TIME: -- ms")
        info.addWidget(self.lbl_af_status)
        info.addStretch()
        info.addWidget(self.lbl_af_time)
        root.addLayout(info)

        body = QHBoxLayout()
        left = QVBoxLayout()
        self.lbl_tfi = QLabel("TFI-RECON PLAYBACK")
        self.lbl_tfi.setAlignment(Qt.AlignCenter)
        self.lbl_tfi.setFixedSize(420, 260)
        self.lbl_tfi.setStyleSheet("background-color: #111; color: #CCC; border: 1px solid #444;")

        self.lbl_tfp = ROISelectableImageLabel()
        self.lbl_tfp.setFixedSize(420, 260)
        self.lbl_tfp.roi_changed.connect(lambda r: setattr(self, "_roi_norm", r))

        left.addWidget(self.lbl_tfi)
        left.addWidget(QLabel("TFI-RECON & FOCUS PLAYBACK", alignment=Qt.AlignCenter))
        left.addWidget(self.lbl_tfp)
        left.addWidget(QLabel("TFP-RECON (左键拖拽框选 ROI / 右键清除)", alignment=Qt.AlignCenter))
        body.addLayout(left)

        right = QVBoxLayout()
        self.plot_sd = CurvePlotWidget("Spike Dispersion (SD)", "#E4ECF7", "#1565C0")
        self.plot_lum = CurvePlotWidget("Light Intensity", "#FCEEE3", "#D84315")
        self.plot_grad = CurvePlotWidget("TFP Gradient", "#E8F5E9", "#2E7D32")
        right.addWidget(self.plot_sd)
        right.addWidget(self.plot_lum)
        right.addWidget(self.plot_grad)
        body.addLayout(right, stretch=1)
        root.addLayout(body)

        btn_load.clicked.connect(self._load_spike_dialog)
        btn_run.clicked.connect(self._run_autofocus)
        btn_save.clicked.connect(self._save_spike_dialog)
        return page

    def _build_fusion_tab(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)

        row1 = QHBoxLayout()
        btn_start = QPushButton("START FUSION")
        btn_stop = QPushButton("STOP PLAYBACK")
        btn_save_recon = QPushButton("SAVE RECON")
        btn_load = QPushButton("LOAD SPIKE FILE")
        for b in (btn_start, btn_stop, btn_save_recon, btn_load):
            b.setMinimumHeight(32)
            row1.addWidget(b)
        root.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Width:"))
        self.spn_w = QSpinBox()
        self.spn_w.setRange(32, 2048)
        self.spn_w.setValue(400)
        row2.addWidget(self.spn_w)

        row2.addWidget(QLabel("Height:"))
        self.spn_h = QSpinBox()
        self.spn_h.setRange(32, 2048)
        self.spn_h.setValue(250)
        row2.addWidget(self.spn_h)

        row2.addWidget(QLabel("Gamma:"))
        self.spn_gamma = QDoubleSpinBox()
        self.spn_gamma.setRange(0.2, 5.0)
        self.spn_gamma.setSingleStep(0.1)
        self.spn_gamma.setValue(2.20)
        row2.addWidget(self.spn_gamma)

        row2.addWidget(QLabel("Mirror:"))
        self.cmb_mirror = QComboBox()
        self.cmb_mirror.addItems(["No Mirror", "Horizontal", "Vertical"])
        row2.addWidget(self.cmb_mirror)

        row2.addWidget(QLabel("Interval (ms):"))
        self.spn_int = QSpinBox()
        self.spn_int.setRange(10, 1000)
        self.spn_int.setValue(30)
        row2.addWidget(self.spn_int)
        root.addLayout(row2)

        grid = QGridLayout()
        self.lbl_fg = self._box("Foreground")
        self.lbl_bg = self._box("Background")
        self.lbl_stack = self._box("Spike Focus Stack")
        self.lbl_fused = self._box("Spike Fusion")
        grid.addWidget(self.lbl_fg, 0, 0)
        grid.addWidget(QLabel("FOREGROUND FOCUS RECON", alignment=Qt.AlignCenter), 1, 0)
        grid.addWidget(self.lbl_bg, 0, 1)
        grid.addWidget(QLabel("BACKGROUND FOCUS RECON", alignment=Qt.AlignCenter), 1, 1)
        grid.addWidget(self.lbl_stack, 2, 0)
        grid.addWidget(QLabel("SPIKE FOCUS STACK", alignment=Qt.AlignCenter), 3, 0)
        grid.addWidget(self.lbl_fused, 2, 1)
        grid.addWidget(QLabel("SPIKE FOCUS FUSION", alignment=Qt.AlignCenter), 3, 1)
        root.addLayout(grid, stretch=1)

        btn_load.clicked.connect(self._load_spike_dialog)
        btn_start.clicked.connect(self._run_fusion)
        btn_stop.clicked.connect(self._stack_timer.stop)
        btn_save_recon.clicked.connect(self._save_recon_dialog)
        self.spn_gamma.valueChanged.connect(self._refresh_fusion_views)
        self.cmb_mirror.currentTextChanged.connect(self._refresh_fusion_views)
        return page

    def _box(self, title: str) -> QLabel:
        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setMinimumSize(400, 240)
        lbl.setStyleSheet("background-color: #16232E; color: #DDE6ED; border: 1px solid #3C5A72;")
        return lbl

    def _load_spike_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "加载脉冲堆栈", "", "Spike Files (*.dat *.npy *.npz)")
        if not path:
            return
        try:
            self._stack = load_spike_file(path, height=int(self.spn_h.value()), width=int(self.spn_w.value()))
            preview = reconstruct_tfp(self._stack, center_idx=self._stack.shape[0] // 2, window_size=50)
            self.lbl_tfp.setPixmap(numpy_gray_to_qpixmap(preview, self.lbl_tfp.width(), self.lbl_tfp.height()))
            self.lbl_af_status.setText(f"Loaded: {Path(path).name} {self._stack.shape}")
        except Exception as exc:
            QMessageBox.warning(self, "Load Error", str(exc))

    def _run_autofocus(self) -> None:
        if self._stack is None:
            QMessageBox.information(self, "AutoFocus", "请先加载脉冲聚焦堆栈文件。")
            return
        self._tfi_timer.stop()
        _, h, w = self._stack.shape
        roi_mask = None
        if self._roi_norm is not None:
            y1, y2, x1, x2 = self._roi_norm
            m = np.zeros((h, w), dtype=np.uint8)
            m[int(y1 * h) : int(y2 * h), int(x1 * w) : int(x2 * w)] = 1
            if m.sum() > 0:
                roi_mask = m
        self._af_worker = AutoFocusWorker(self._stack, roi_mask=roi_mask)
        self._af_worker.progress_sig.connect(self.af_progress.setValue)
        self._af_worker.finished_sig.connect(self._on_af_done)
        self._af_worker.error_sig.connect(lambda m: QMessageBox.warning(self, "AutoFocus Error", m))
        self._af_worker.start()

    def _on_af_done(self, res: dict) -> None:
        self.lbl_af_status.setText(f"Status: Done (Best Frame #{res['best_frame']})")
        self.lbl_af_time.setText(f"CALC-TIME: {res['calc_ms']:.2f} ms")
        self.lbl_tfp.setPixmap(numpy_gray_to_qpixmap(res["best_tfp"], self.lbl_tfp.width(), self.lbl_tfp.height()))
        self.plot_sd.set_curve(res["sd_scores"], highlight_peak=True)
        self.plot_lum.set_curve(res["lum_curve"], highlight_peak=False)
        self.plot_grad.set_curve(res["grad_curve"], highlight_peak=True)
        self._tfi_idx = 0
        self._tfi_timer.start(40)

    def _on_tfi_tick(self) -> None:
        if self._stack is None:
            return
        img = reconstruct_tfi(self._stack, target_idx=self._tfi_idx, max_search_radius=64)
        self.lbl_tfi.setPixmap(numpy_gray_to_qpixmap(img, self.lbl_tfi.width(), self.lbl_tfi.height()))
        self._tfi_idx = (self._tfi_idx + 16) % self._stack.shape[0]

    def _run_fusion(self) -> None:
        if self._stack is None:
            QMessageBox.information(self, "FocusFusion", "请先加载脉冲聚焦堆栈文件。")
            return
        pipe = DualFocusPipeline(DualFocusConfig(search_window_size=50, search_stride=50, spike_length=41))
        self._ff_worker = FocusFusionWorker(self._stack, pipe)
        self._ff_worker.finished_sig.connect(self._on_ff_done)
        self._ff_worker.error_sig.connect(lambda m: QMessageBox.warning(self, "Fusion Error", m))
        self._ff_worker.start()

    def _on_ff_done(self, res: DualFocusResult) -> None:
        self._last_result = res
        self._refresh_fusion_views()
        self._stack_idx = 0
        self._stack_timer.start(int(self.spn_int.value()))

    def _fmt(self, img: np.ndarray) -> np.ndarray:
        out = apply_gamma_correction(img, gamma=float(self.spn_gamma.value()))
        return apply_display_mirror(out, mode=self.cmb_mirror.currentText())

    def _refresh_fusion_views(self) -> None:
        if self._last_result is None:
            return
        self.lbl_fg.setPixmap(numpy_gray_to_qpixmap(self._fmt(self._last_result.tfp_roi_a), self.lbl_fg.width(), self.lbl_fg.height()))
        self.lbl_bg.setPixmap(numpy_gray_to_qpixmap(self._fmt(self._last_result.tfp_roi_b), self.lbl_bg.width(), self.lbl_bg.height()))
        self.lbl_fused.setPixmap(numpy_gray_to_qpixmap(self._fmt(self._last_result.fused_image), self.lbl_fused.width(), self.lbl_fused.height()))

    def _on_stack_tick(self) -> None:
        if self._stack is None:
            return
        fr = apply_display_mirror((self._stack[self._stack_idx] * 255).astype(np.uint8), mode=self.cmb_mirror.currentText())
        self.lbl_stack.setPixmap(numpy_gray_to_qpixmap(fr, self.lbl_stack.width(), self.lbl_stack.height()))
        self._stack_idx = (self._stack_idx + 1) % self._stack.shape[0]

    def _save_spike_dialog(self) -> None:
        if self._stack is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存脉冲堆栈", "focus_stack.dat", "Spike (*.dat *.npy)")
        if path:
            save_spike_file(self._stack, path)

    def _save_recon_dialog(self) -> None:
        if self._last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存融合重建图像", "spike_fusion.png", "PNG (*.png)")
        if path:
            img = self._fmt(self._last_result.fused_image)
            Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8)).save(path)


def main() -> None:
    app = QApplication(sys.argv)
    win = SpikeMultiFocusViewer()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
