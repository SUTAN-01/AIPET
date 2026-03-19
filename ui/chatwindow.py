from PyQt5.QtWidgets import (QApplication, QSystemTrayIcon, QMenu, QWidget,QGraphicsDropShadowEffect,
                             QVBoxLayout, QTextEdit, QLineEdit, QPushButton,
                             QHBoxLayout, QLabel, QFileDialog, QDialog)

import os
from PyQt5.QtCore import Qt, QPropertyAnimation, QEasingCurve

class ChatWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.image_path = ""
        self.init_ui()
        self.setMouseTracking(True)

    def mousePressEvent(self, event):
        # 阻止事件继续传播，避免触发父窗口的拖动
        event.accept()

    def init_ui(self):
        self.setWindowTitle("AI对话")
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint | Qt.WindowCloseButtonHint)
        self.setGeometry(300, 300, 500, 400)

        layout = QVBoxLayout()

        # 聊天显示区域
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        layout.addWidget(self.chat_display)

        # 输入区域
        input_layout = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("输入您的问题...")
        self.input_field.returnPressed.connect(self.send_message)
        input_layout.addWidget(self.input_field)

        # 按钮区域
        button_layout = QHBoxLayout()
        self.send_button = QPushButton("发送")
        self.send_button.clicked.connect(self.send_message)
        button_layout.addWidget(self.send_button)

        self.image_button = QPushButton("添加图片")
        self.image_button.clicked.connect(self.add_image)
        button_layout.addWidget(self.image_button)

        layout.addLayout(input_layout)
        layout.addLayout(button_layout)
        self.setLayout(layout)

    def send_message(self):
        """处理发送消息的逻辑"""
        question = self.input_field.text().strip()
        if not question:
            return

        self.chat_display.append(f"你: {question}")
        self.input_field.clear()

        # 调用父窗口的生成回答方法
        answer = self.parent.generate_response(question)
        self.chat_display.append(f"AI: {answer}\n")
        self.chat_display.ensureCursorVisible()


        # 只在非静音状态下播放语音
        global sound_flag
        if sound_flag==1:
            self.parent.play_audio_from_text(answer)


    def add_image(self):
        """添加图片功能"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg)"
        )
        if file_path:
            self.image_path = file_path
            self.chat_display.append(f"[已添加图片: {os.path.basename(file_path)}]")

class SpeechBubble(QDialog):
    def __init__(self, text, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.FramelessWindowHint |
            Qt.WindowStaysOnTopHint |
            Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        #self.close_speech_bubble_signal.connect(self.close_speech_bubble)

        # 先创建label再设置样式
        self.label = QLabel(text)  # 先创建label
        self.label.setWordWrap(True)

        # 然后设置默认样式参数
        self.font_size = 24  # 默认字体大小
        self.max_width = 400  # 默认最大宽度

        # 初始化样式
        self.update_style()

        # 添加阴影效果
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(10)
        shadow.setXOffset(0)
        shadow.setYOffset(2)
        shadow.setColor(Qt.gray)
        self.label.setGraphicsEffect(shadow)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        self.setLayout(layout)

        # 点击关闭
        self.label.mousePressEvent = lambda e: self.close_bubble()

        # 淡入动画
        self.animation = QPropertyAnimation(self, b"windowOpacity")
        self.animation.setDuration(300)
        self.animation.setStartValue(0)
        self.animation.setEndValue(1)
        self.animation.setEasingCurve(QEasingCurve.InOutQuad)
        self.animation.start()

    def close_bubble(self):
        """关闭气泡（带淡出动画）"""
        self.animation = QPropertyAnimation(self, b"windowOpacity")
        self.animation.setDuration(300)
        self.animation.setStartValue(1)
        self.animation.setEndValue(0)
        self.animation.finished.connect(self.close)
        self.animation.start()

    def update_style(self):
        """更新气泡样式"""
        if hasattr(self, 'label'):  # 确保label存在
            self.label.setStyleSheet(f"""
                QLabel {{
                    background-color: #fff;
                    color: #333;
                    border-radius: 10px;
                    padding: 8px;
                    font-size: {self.font_size}px;
                    min-width: 100px;
                    max-width: {self.max_width}px;
                }}
            """)
            self.adjustSize()  # 调整气泡大小

    def set_bubble_size(self, size_level):
        """设置气泡大小级别"""
        if size_level == "small":
            self.font_size = 10
            self.max_width = 150
        elif size_level == "medium":
            self.font_size = 12
            self.max_width = 200
        elif size_level == "large":
            self.font_size = 14
            self.max_width = 250

        self.update_style()