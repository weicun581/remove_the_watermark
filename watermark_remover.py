#!/usr/bin/env python3
"""
水印去除工具 - 使用 PyQt5 + OpenCV
功能：加载图片 -> 鼠标标记区域 -> 去除水印 -> 保存图片
"""
import sys
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QMessageBox, QStatusBar, QSlider, QComboBox
)
from PyQt5.QtCore import Qt, QPoint, QRect
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor
import cv2
import numpy as np
from PIL import Image


class WatermarkRemover(QMainWindow):
    """水印去除工具主窗口"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("水印去除工具")
        self.setGeometry(100, 100, 1000, 700)

        # 图像数据
        self.original_image = None  # OpenCV格式 (BGR)
        self.current_image = None   # 当前显示的图像（处理后）

        # 显示相关
        self.display_pixmap = None
        self.pixmap_offset = QPoint()
        self.scale_factor = 1.0

        # 鼠标交互状态
        self.is_drawing = False
        self.start_point = QPoint()
        self.current_point = QPoint()
        self.selected_rect = None

        # 修复参数
        self.inpaint_radius = 1
        self.inpaint_algorithm = cv2.INPAINT_TELEA

        # 初始化UI
        self.init_ui()

    def init_ui(self):
        """初始化用户界面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)

        # 工具栏按钮
        toolbar_layout = QHBoxLayout()

        self.btn_load = QPushButton("加载图片")
        self.btn_load.clicked.connect(self.load_image)
        toolbar_layout.addWidget(self.btn_load)

        self.btn_remove = QPushButton("去除水印")
        self.btn_remove.clicked.connect(self.remove_watermark)
        self.btn_remove.setEnabled(False)
        toolbar_layout.addWidget(self.btn_remove)

        self.btn_save = QPushButton("保存图片")
        self.btn_save.clicked.connect(self.save_image)
        self.btn_save.setEnabled(False)
        toolbar_layout.addWidget(self.btn_save)

        toolbar_layout.addStretch()
        main_layout.addLayout(toolbar_layout)

        # 参数设置
        params_layout = QHBoxLayout()
        # 修复方法和参数放在同一行
        params_layout = QHBoxLayout()

        params_layout.addWidget(QLabel("修复方法:"))
        self.method_combo = QComboBox()
        self.method_combo.addItem("Inpaint算法", "inpaint")
        self.method_combo.addItem("边缘模糊", "blur")
        self.method_combo.addItem("中值滤波", "median")
        self.method_combo.addItem("颜色填充", "color")
        self.method_combo.addItem("混合修复", "hybrid")
        params_layout.addWidget(self.method_combo)

        params_layout.addWidget(QLabel("  强度:"))
        self.radius_slider = QSlider(Qt.Horizontal)
        self.radius_slider.setMinimum(1)
        self.radius_slider.setMaximum(15)
        self.radius_slider.setValue(3)
        self.radius_slider.setFixedWidth(120)
        self.radius_slider.valueChanged.connect(self.on_radius_changed)
        params_layout.addWidget(self.radius_slider)
        self.radius_label = QLabel("3")
        params_layout.addWidget(self.radius_label)

        params_layout.addWidget(QLabel("  算法:"))
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItem("Telea", cv2.INPAINT_TELEA)
        self.algorithm_combo.addItem("Navier-Stokes", cv2.INPAINT_NS)
        self.algorithm_combo.currentIndexChanged.connect(self.on_algorithm_changed)
        params_layout.addWidget(self.algorithm_combo)

        params_layout.addStretch()
        main_layout.addLayout(params_layout)

        # 图片显示区域
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        self.image_label.setMinimumSize(800, 500)
        self.image_label.setScaledContents(False)
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self.mouse_press
        self.image_label.mouseMoveEvent = self.mouse_move
        self.image_label.mouseReleaseEvent = self.mouse_release
        main_layout.addWidget(self.image_label)

        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("请加载图片")

        # 提示
        self.hint_label = QLabel("提示：鼠标拖动选择水印区域，选择修复方法和强度，点击'去除水印'")
        self.hint_label.setAlignment(Qt.AlignCenter)
        self.hint_label.setStyleSheet("color: #666; padding: 5px;")
        main_layout.addWidget(self.hint_label)

    def load_image(self):
        """加载图片"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.gif *.tiff)")
        if not file_path:
            return

        try:
            pil_image = Image.open(file_path)
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            self.original_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            self.current_image = self.original_image.copy()
            self.prepare_display_pixmap()
            self.btn_remove.setEnabled(True)
            self.status_bar.showMessage(f"已加载图片: {file_path}")
            self.selected_rect = None
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法加载图片: {str(e)}")

    def prepare_display_pixmap(self):
        """准备显示用的pixmap"""
        if self.current_image is None:
            return

        rgb_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        q_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        self.display_pixmap = QPixmap.fromImage(q_image)

        label_size = self.image_label.size()
        img_aspect = w / h
        label_aspect = label_size.width() / label_size.height()

        if img_aspect > label_aspect:
            new_width = label_size.width()
            new_height = int(new_width / img_aspect)
        else:
            new_height = label_size.height()
            new_width = int(new_height * img_aspect)

        self.display_pixmap = self.display_pixmap.scaled(new_width, new_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        self.pixmap_offset = QPoint(
            (label_size.width() - new_width) // 2,
            (label_size.height() - new_height) // 2
        )
        self.scale_factor = new_width / w
        self.image_label.setPixmap(self.display_pixmap)

    def display_with_rect(self, x1, y1, x2, y2):
        """显示图片，带矩形框"""
        if self.display_pixmap is None:
            return
        display = QPixmap(self.display_pixmap)
        painter = QPainter(display)
        painter.setPen(QPen(QColor(255, 0, 0), 3))
        dx1 = x1 - self.pixmap_offset.x()
        dy1 = y1 - self.pixmap_offset.y()
        dx2 = x2 - self.pixmap_offset.x()
        dy2 = y2 - self.pixmap_offset.y()
        painter.drawRect(min(dx1, dx2), min(dy1, dy2), abs(dx2 - dx1), abs(dy2 - dy1))
        painter.end()
        self.image_label.setPixmap(display)

    def mouse_press(self, event):
        if self.display_pixmap is None:
            return
        if event.button() == Qt.LeftButton and self.is_point_in_pixmap(event.pos()):
            self.is_drawing = True
            self.start_point = event.pos()
            self.current_point = event.pos()

    def mouse_move(self, event):
        if not self.is_drawing or self.display_pixmap is None:
            return
        self.current_point = event.pos()
        self.display_with_rect(self.start_point.x(), self.start_point.y(), self.current_point.x(), self.current_point.y())

    def mouse_release(self, event):
        if not self.is_drawing or self.display_pixmap is None:
            return
        if event.button() == Qt.LeftButton:
            self.is_drawing = False
            x1 = self.display_to_image_x(self.start_point.x())
            y1 = self.display_to_image_y(self.start_point.y())
            x2 = self.display_to_image_x(self.current_point.x())
            y2 = self.display_to_image_y(self.current_point.y())

            if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
                self.image_label.setPixmap(self.display_pixmap)
                return

            img_h, img_w = self.original_image.shape[:2]
            x1 = max(0, min(x1, img_w - 1))
            y1 = max(0, min(y1, img_h - 1))
            x2 = max(0, min(x2, img_w - 1))
            y2 = max(0, min(y2, img_h - 1))

            self.selected_rect = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            self.image_label.setPixmap(self.display_pixmap)

            if self.selected_rect:
                self.status_bar.showMessage(f"已选择区域: x1={self.selected_rect[0]}, y1={self.selected_rect[1]}, x2={self.selected_rect[2]}, y2={self.selected_rect[3]}")

    def is_point_in_pixmap(self, point):
        rect = QRect(self.pixmap_offset.x(), self.pixmap_offset.y(), self.display_pixmap.width(), self.display_pixmap.height())
        return rect.contains(point)

    def display_to_image_x(self, display_x):
        return int((display_x - self.pixmap_offset.x()) / self.scale_factor)

    def display_to_image_y(self, display_y):
        return int((display_y - self.pixmap_offset.y()) / self.scale_factor)

    def on_radius_changed(self, value):
        self.inpaint_radius = value
        self.radius_label.setText(str(value))

    def on_algorithm_changed(self, index):
        self.inpaint_algorithm = self.algorithm_combo.currentData()

    def remove_watermark(self):
        if self.original_image is None:
            QMessageBox.warning(self, "警告", "请先加载图片")
            return
        if self.selected_rect is None:
            QMessageBox.warning(self, "警告", "请先选择水印区域")
            return

        try:
            method = self.method_combo.currentData()
            strength = self.radius_slider.value()
            x1, y1, x2, y2 = self.selected_rect
            result = self.current_image.copy()

            if method == "inpaint":
                mask = np.zeros(self.original_image.shape[:2], dtype=np.uint8)
                mask[y1:y2, x1:x2] = 255
                kernel = np.ones((3, 3), np.uint8)
                mask = cv2.dilate(mask, kernel, iterations=1)
                result = cv2.inpaint(result, mask, self.inpaint_radius, self.inpaint_algorithm)

            elif method == "blur":
                # 边缘模糊 - 从边缘向内渐变模糊
                blur_radius = strength * 2 + 1
                blurred = cv2.GaussianBlur(result, (blur_radius, blur_radius), 0)
                mask = np.zeros(result.shape[:2], dtype=np.uint8)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

                # 创建渐变边缘
                kernel_size = strength * 2 + 1
                kernel = np.ones((kernel_size, kernel_size), np.uint8)
                mask_outer = cv2.dilate(mask, kernel, iterations=2)
                mask_inner = cv2.erode(mask, kernel, iterations=2)

                # 使用加权混合
                mask_float = mask.astype(np.float32) / 255.0
                mask_outer_float = mask_outer.astype(np.float32) / 255.0
                mask_inner_float = mask_inner.astype(np.float32) / 255.0

                # 对每个通道处理
                for c in range(3):
                    result[:, :, c] = (result[:, :, c].astype(np.float32) * (1 - mask_float) +
                                      blurred[:, :, c].astype(np.float32) * mask_float).astype(np.uint8)

            elif method == "median":
                ksize = strength * 2 + 1
                if ksize < 3:
                    ksize = 3
                roi = result[y1:y2, x1:x2]
                median = cv2.medianBlur(roi, ksize)
                result[y1:y2, x1:x2] = median

            elif method == "color":
                # 获取周围颜色并填充
                border_pixels = []
                h, w = result.shape[:2]
                if y1 > 0:
                    border_pixels.append(result[y1-1:y1, x1:x2])
                if y2 < h:
                    border_pixels.append(result[y2:y2+1, x1:x2])
                if x1 > 0:
                    border_pixels.append(result[y1:y2, x1-1:x1])
                if x2 < w:
                    border_pixels.append(result[y1:y2, x2:x2+1])

                if border_pixels:
                    avg_color = np.mean(np.vstack(border_pixels), axis=0).astype(int)
                    # 添加一点随机变化让它更自然
                    noise = np.random.randint(-5, 5, result[y1:y2, x1:x2].shape).astype(np.int16)
                    filled = np.clip(avg_color + noise, 0, 255).astype(np.uint8)
                    result[y1:y2, x1:x2] = filled

            elif method == "hybrid":
                # 混合方法：先用颜色填充，再用inpaint细化
                # 1. 颜色填充
                border_pixels = []
                h, w = result.shape[:2]
                if y1 > 0:
                    border_pixels.append(result[y1-1:y1, x1:x2])
                if y2 < h:
                    border_pixels.append(result[y2:y2+1, x1:x2])
                if x1 > 0:
                    border_pixels.append(result[y1:y2, x1-1:x1])
                if x2 < w:
                    border_pixels.append(result[y1:y2, x2:x2+1])

                if border_pixels:
                    avg_color = np.mean(np.vstack(border_pixels), axis=0).astype(int)
                    result[y1:y2, x1:x2] = avg_color

                # 2. 轻微的inpaint细化边界
                mask = np.zeros(self.original_image.shape[:2], dtype=np.uint8)
                kernel = np.ones((strength, strength), np.uint8)
                mask_erode = cv2.erode(mask, kernel, iterations=0)
                border_region = mask - mask_erode
                if np.any(border_region > 0):
                    result = cv2.inpaint(result, border_region, 2, cv2.INPAINT_TELEA)

            self.current_image = result
            self.prepare_display_pixmap()
            self.btn_save.setEnabled(True)
            self.status_bar.showMessage(f"水印已处理({method})，可以保存")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"去除水印失败: {str(e)}")

    def save_image(self):
        if self.current_image is None:
            QMessageBox.warning(self, "警告", "没有可保存的图片")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "保存图片", "", "PNG图片 (*.png);;JPEG图片 (*.jpg);;BMP图片 (*.bmp)")
        if not file_path:
            return

        try:
            if not any(file_path.lower().endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.bmp']):
                file_path += '.png'
            rgb_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            pil_image.save(file_path)
            self.status_bar.showMessage(f"图片已保存: {file_path}")
            QMessageBox.information(self, "成功", "图片保存成功！")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")


def main():
    app = QApplication(sys.argv)
    window = WatermarkRemover()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()