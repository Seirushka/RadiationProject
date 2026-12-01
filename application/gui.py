import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

import os
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QMainWindow, QPushButton, QVBoxLayout, QHBoxLayout, 
    QWidget, QFileDialog, QMessageBox, QComboBox, QLabel,
    QGroupBox, QFormLayout, QLineEdit, QCheckBox, QTextEdit
)

from data_reader import SpectrumReader
from calculators import combine_ion_spectrum, calculate_total_see
from physics_models import CrossSection
from visualizer import draw_integrand_ions, draw_spectrum


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RadiationProject - Файлы не загружены")
        self.resize(1200, 700)

        self.reader = SpectrumReader()
        self.col = 5
        self.show_integrand = False

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # ЛЕВАЯ ЧАСТЬ
        left_layout = QVBoxLayout()
        main_layout.addLayout(left_layout, stretch=4)

        top_bar = QHBoxLayout()

        # 1 кнопка загрузки
        self.btn_load = QPushButton("Загрузить файл")
        self.btn_load.setFixedHeight(35)
        self.btn_load.clicked.connect(self.load_file)
        top_bar.addWidget(self.btn_load)

        # 2 выбор толщины
        self.combo_thick = QComboBox()
        self.combo_thick.setFixedHeight(35)
        self.combo_thick.addItem("Толщина: (нет данных)")
        self.combo_thick.setEnabled(False)
        self.combo_thick.currentIndexChanged.connect(self.on_shield_changed)
        top_bar.addWidget(self.combo_thick)

        # 3 выбор аппроксимации
        self.combo_approx = QComboBox()
        self.combo_approx.setFixedHeight(35)
        self.combo_approx.addItems(["CASRAD", "Функция Вейбулла", "Формула Бендела","???"])
        self.combo_approx.currentIndexChanged.connect(self.on_approx_changed)
        top_bar.addWidget(self.combo_approx)

        left_layout.addLayout(top_bar)

        # график
        self.figure = Figure(figsize=(10, 6))
        self.canvas = FigureCanvasQTAgg(self.figure)
        left_layout.addWidget(self.canvas)

        # ПРАВАЯ ЧАСТЬ
        self.right_container = QWidget()
        self.right_container.setMinimumWidth(380)

        right_layout = QVBoxLayout(self.right_container)
        right_layout.setContentsMargins(5, 5, 5, 5) # немного отступов по краям
        main_layout.addWidget(self.right_container, stretch=2)

        # 1 параметры для ионов - casrad
        self.group_ion_casrad = QGroupBox("ПАРАМЕТРЫ ДЛЯ ИОНОВ (CASRAD)")
        form_casrad = QFormLayout()
        self.input_sigma_0 = QLineEdit("1e-8")
        self.input_L0 = QLineEdit("1.0")
        self.input_k = QLineEdit("10.0")
        form_casrad.addRow("sigma_0", self.input_sigma_0)
        form_casrad.addRow("L0", self.input_L0)
        form_casrad.addRow("k:", self.input_k)
        self.group_ion_casrad.setLayout(form_casrad)
        right_layout.addWidget(self.group_ion_casrad)

        # 2 параметры для ионов - вейбулл 
        self.group_ion_weibull = QGroupBox("ПАРАМЕТРЫ ДЛЯ ИОНОВ (ФУНКЦИЯ ВЕЙБУЛЛА)")
        form_weibull = QFormLayout()
        self.input_weibull_sigma_0 = QLineEdit("1e-8")
        self.input_weibull_L0 = QLineEdit("1.0")
        self.input_weibull_W = QLineEdit("")
        self.input_weibull_W.setPlaceholderText("Авто (или введите число)")
        self.input_weibull_S = QLineEdit("1.5")

        self.chk_broad_bis = QCheckBox("БИС памяти")
        self.chk_broad_bis.setToolTip(
            "Если галочка стоит - для авторасчета W используется формула\n"
            "W ≈ 9.135789 + 1.400938·L0 - 0.0116448·L0^2 (БИС памяти).\n"
            "Если снята - W ≈ 15 * L0 ** 0.5 * (10 / sigma_0) ** 0.22 (широкий круг БИС).\n"
            "Если поле W заполнено вручную, галочка игнорируется."
        )

        form_weibull.addRow("sigma_0", self.input_weibull_sigma_0)
        form_weibull.addRow("L0:", self.input_weibull_L0)
        form_weibull.addRow("W:", self.input_weibull_W)
        form_weibull.addRow("", self.chk_broad_bis)
        form_weibull.addRow("S:", self.input_weibull_S) 
        self.group_ion_weibull.setLayout(form_weibull)
        right_layout.addWidget(self.group_ion_weibull)

        # 3 параметры для протонов - бендел
        self.group_proton = QGroupBox("ПАРАМЕТРЫ ДЛЯ ПРОТОНОВ (ФОРМУЛА БЕНДЕЛА)")
        form_proton = QFormLayout()
        self.input_sigma_p0 = QLineEdit("1e-12")
        self.input_Ep0 = QLineEdit("20.0")
        form_proton.addRow("sigma_p0", self.input_sigma_p0)
        form_proton.addRow("Ep0", self.input_Ep0)
        self.group_proton.setLayout(form_proton)
        right_layout.addWidget(self.group_proton)

        # панель результатов
        self.group_results = QGroupBox("РЕЗУЛЬТАТЫ РАСЧЕТА")
        form_results = QFormLayout()
        
        self.lbl_ion_title = QLabel("Сбои от ионов:")
        self.lbl_ion = QLabel("-")        
        self.lbl_proton_title = QLabel("Сбои от протонов:")
        self.lbl_proton = QLabel("-")
        self.lbl_total = QLabel("-")
        self.lbl_prob = QLabel("-")
        
        form_results.addRow(self.lbl_ion_title, self.lbl_ion)
        form_results.addRow(self.lbl_proton_title, self.lbl_proton)
        form_results.addRow("Итого сбоев:", self.lbl_total)
        form_results.addRow("Вероятность:", self.lbl_prob)
        
        self.group_results.setLayout(form_results)

        # прижимает все что ниже к низу панели
        right_layout.addStretch()
        
        right_layout.addWidget(self.group_results)
        self.group_results.setVisible(False)

        # окно логов
        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setFixedHeight(120)
        self.log_output.setStyleSheet("background-color: #fafafa; font-family: Consolas, monospace; font-size: 11px;")
        right_layout.addWidget(self.log_output)

        # кнопки действий
        bottom_buttons = QHBoxLayout()

        self.btn_apply = QPushButton("Расчитать")
        self.btn_apply.setFixedHeight(40)
        self.btn_apply.clicked.connect(self.on_calculate)

        self.btn_reset = QPushButton("Сбросить")
        self.btn_reset.setFixedHeight(40)
        self.btn_reset.clicked.connect(self.reset_all)

        bottom_buttons.addWidget(self.btn_apply)
        bottom_buttons.addWidget(self.btn_reset)

        right_layout.addLayout(bottom_buttons)

        # скрываем все группы, пока нет файлов
        self.group_ion_casrad.setVisible(False)
        self.group_ion_weibull.setVisible(False)
        self.group_proton.setVisible(False)
        self.btn_apply.setVisible(False)
        self.btn_reset.setVisible(False)

        self.update_plot()

    def log(self, message: str, is_error: bool = False):
        """Добавляет сообщение в лог-панель."""
        if is_error:
            self.log_output.setTextColor(QColor("red"))
        else:
            self.log_output.setTextColor(QColor("#555555"))
        self.log_output.append(message)
        self.log_output.verticalScrollBar().setValue(self.log_output.verticalScrollBar().maximum())

    # ОБРАБОТЧИКИ
    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите файл", "", "*.txt")
        if not path:
            return

        filename = os.path.basename(path)
        self.log(f"Загрузка файла: {filename}")

        snapshot = self.reader.snapshot()

        try:
            self.reader.add_file(path)
            if self.reader.last_message:
                self.log(self.reader.last_message)
                self.reader.last_message = None
        except Exception as e:
            self.reader.restore(snapshot)
            self.log(f"Ошибка загрузки: {e}", is_error=True)
            QMessageBox.critical(self, "Ошибка загрузки", str(e))
            return

        data = self.reader.build()
        if not data.check_orbits():
            self.reader.restore(snapshot)
            warning = data.orbit_warning() or "Орбиты СКЛ и ГКЛ не совпадают."
            self.log(warning, is_error=True)
            self.log("Файл не будет добавлен в расчёт.", is_error=True)
            QMessageBox.warning(
                self, "Файл не загружен",
                f"{warning}\n\nФайл не будет добавлен в расчёт."
            )
            return

        self.log(f"Файл {filename} успешно загружен.")
        self.update_thickness_combo()
        self.update_right_panel_visibility()
        self.show_integrand = False
        self.group_results.setVisible(False)
        self.update_plot()

    def on_shield_changed(self):
        """Вызывается при смене толщины в выпадающем списке."""
        self.col = self.combo_thick.currentData()
        self.show_integrand = False
        self.update_plot()

    def on_approx_changed(self):
        """Вызывается при смене аппроксимации в выпадающем списке."""
        self.update_right_panel_visibility()
        self.show_integrand = False
        self.update_plot()

    def on_calculate(self):
        """Вызывается при нажатии на кнопку 'Рассчитать'."""
        self.show_integrand = True
        data = self.reader.build()
        
        if data.sep is None and data.gcr is None:
            self.log("Нет данных для расчёта.", is_error=True)
            return

        self.log("Запуск расчёта...")
        section = self.get_section_from_inputs(silent=True)

        results = calculate_total_see(
            data, 
            section=section, 
            days_in_mission=365, 
            col=self.col
        )
        
        self.group_results.setVisible(True)
        
        has_ions = (data.sep is not None or data.gcr is not None)
        has_protons = (data.protons is not None)
        
        self.lbl_ion_title.setVisible(has_ions)
        self.lbl_ion.setVisible(has_ions)
        self.lbl_proton_title.setVisible(has_protons)
        self.lbl_proton.setVisible(has_protons)
        
        if has_ions:
            self.lbl_ion.setText(f"{results['mu_ion']:.4e}")
        if has_protons:
            self.lbl_proton.setText(f"{results['mu_prot']:.4e}")
            
        self.lbl_total.setText(f"{results['mu_total']:.4e}")
        self.lbl_prob.setText(f"{results['probability']:.2f} %")

        self.log(f"Расчёт завершён.")
        self.update_plot()

    def reset_all(self):
        """Вызывается при нажатии на кнопку 'Сбросить'."""
        self.reader = SpectrumReader()
        self.col = 5
        self.show_integrand = False
        
        self.group_results.setVisible(False)
        self.lbl_ion.setText("-")
        self.lbl_proton.setText("-")
        self.lbl_total.setText("-")
        self.lbl_prob.setText("-")
        
        self.combo_thick.blockSignals(True)
        self.combo_thick.clear()
        self.combo_thick.addItem("Толщина: (нет данных)")
        self.combo_thick.setEnabled(False)
        self.combo_thick.blockSignals(False)
        
        self.combo_approx.setCurrentIndex(0)
        
        self.input_sigma_0.setText("1e-8")
        self.input_L0.setText("1.0")
        self.input_k.setText("10.0")

        self.input_weibull_sigma_0.setText("1e-8")
        self.input_weibull_L0.setText("1.0")
        self.input_weibull_W.setText("")
        self.chk_broad_bis.setChecked(False)
        self.input_weibull_S.setText("1.5")

        self.input_sigma_p0.setText("1e-12")
        self.input_Ep0.setText("20.0")

        self.log_output.clear()
        self.log("Все данные сброшены.")
        
        self.update_right_panel_visibility()
        self.update_plot()
        self.setWindowTitle("RadiationProject - Файлы не загружены")

    # ПРАВАЯ ПАНЕЛЬ
    def update_right_panel_visibility(self):
        """Скрывает/показывает группы параметров в зависимости от состояния."""
        data = self.reader.build()
        has_files = (data.sep is not None or data.gcr is not None)

        if not has_files:
            self.group_ion_casrad.setVisible(False)
            self.group_ion_weibull.setVisible(False)
            self.group_proton.setVisible(False)
            self.btn_apply.setVisible(False)
            self.btn_reset.setVisible(False)
            return

        approx = self.combo_approx.currentText()
        if "CASRAD" in approx:
            self.group_ion_casrad.setVisible(True)
            self.group_ion_weibull.setVisible(False)
        elif "Вейбул" in approx:
            self.group_ion_casrad.setVisible(False)
            self.group_ion_weibull.setVisible(True)

        self.group_proton.setVisible(False)
        self.btn_apply.setVisible(True)
        self.btn_reset.setVisible(True)

    def update_thickness_combo(self):
        """Заполняет выпадающий список толщинами из загруженного файла."""
        data = self.reader.build()
        any_spectrum = data.sep or data.gcr or data.protons
        if any_spectrum is None:
            return

        self.combo_thick.blockSignals(True)
        self.combo_thick.clear()
        
        for col in any_spectrum.columns:
            thick_g = any_spectrum.shielding_g_cm2[col]
            thick_mg = thick_g * 1000
            self.combo_thick.addItem(f"{col} толщина: {thick_g} г/см^2 ({thick_mg:.0f} мг/см^2)", userData=col)
            
        self.combo_thick.setEnabled(True)
        
        # выставляем текущую выбранную колонку (по умолчанию 5)
        idx = self.combo_thick.findData(self.col)
        if idx >= 0:
            self.combo_thick.setCurrentIndex(idx)
        else:
            self.combo_thick.setCurrentIndex(0)
            self.col = self.combo_thick.currentData()
            
        self.combo_thick.blockSignals(False)

    # ГРАФИК 
    def update_plot(self):
        data = self.reader.build()

        if data.sep is None and data.gcr is None:
            self.figure.clf()
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, "Загрузите файлы",
                    ha='center', va='center', fontsize=20)
            ax.set_axis_off()
            self.canvas.draw()
            return

        errors = data.validate()
        if errors:
            QMessageBox.warning(self, "Внимание", "\n".join(errors))
            
            if not data.check_orbits():
                return

        section = self.get_section_from_inputs(silent=True)

        if data.sep is not None and data.gcr is not None:
            x, y = combine_ion_spectrum(data, col=self.col)
        elif data.sep is not None:
            x, y = data.sep.get_xy(self.col)
        else:
            x, y = data.gcr.get_xy(self.col)

        if self.show_integrand:
            draw_integrand_ions(self.figure, x, y, section)
        else:
            draw_spectrum(self.figure, x, y, title="Спектр ионов")
            
        self.canvas.draw()

        parts = []
        if data.sep: parts.append("СКЛ")
        if data.gcr: parts.append("ГКЛ")
        if data.protons: parts.append("Протоны")

        self.setWindowTitle(f"RadiationProject - Загружено: {', '.join(parts)}")

    # ЧТЕНИЕ ПАРАМЕТРОВ
    def get_section_from_inputs(self, silent=False):
        """Читает параметры из полей в зависимости от выбранной аппроксимации."""
        approx = self.combo_approx.currentText()
        try:
            if "CASRAD" in approx:
                return CrossSection(
                    sigma_0=float(self.input_sigma_0.text()),
                    L0=float(self.input_L0.text()),
                    k=float(self.input_k.text()),
                    sigma_p0=float(self.input_sigma_p0.text()),
                    Ep0=float(self.input_Ep0.text()),
                    model='CASRAD',
                )
            elif "Вейбул" in approx:
                W_str = self.input_weibull_W.text().strip()
                W = float(W_str) if W_str else None
                w_model = 'broad' if self.chk_broad_bis.isChecked() else 'memory'
                
                return CrossSection(
                    sigma_0=float(self.input_weibull_sigma_0.text()),
                    L0=float(self.input_weibull_L0.text()),
                    sigma_p0=float(self.input_sigma_p0.text()),
                    Ep0=float(self.input_Ep0.text()),
                    model='Weibull',
                    W=W,
                    S=float(self.input_weibull_S.text()),
                    w_model=w_model
                )
        except ValueError:
            if not silent:
                self.log("Ошибка чтения параметров. Используются значения по умолчанию.", is_error=True)
                QMessageBox.warning(
                    self, "Ошибка ввода",
                    "Не удалось прочитать параметры.\n"
                    "Используются значения по умолчанию."
                )
            return CrossSection(sigma_sh=1e-8, L0=1.0, sigma_p0=1e-12, Ep0=20.0)
