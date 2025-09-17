import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QComboBox, QLineEdit, QLabel, QTextEdit, QFileDialog,
    QGridLayout, QMessageBox, QFrame, QSizePolicy, QStatusBar, QScrollArea
)
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt
from datetime import datetime
from pykalman import KalmanFilter
from scipy.optimize import minimize
from statsmodels.tsa.api import VAR

# --- Constants ---
BIAT_FULL_NAME = "Banque Internationale Arabe de Tunisie"
PRIMARY_BLACK = "#004785"  # Main background bleu
ACCENT_BLACK = "#FFFFFF"   # Panels and buttons
WHITE = "#FFFFFF"          # Text and contrast
LIGHT_GRAY = "#004785"      # Secondary backgrounds
BIAT_ORANGE = "#F7941D"    # Accent color

# --- Functions from Colab File ---
def convert_euribor_rate(R_prime, actual_year):
    """
    Convertit les taux Euribor simples avec la convention actual/360 en taux annualisés
    composés avec la convention actual/365.
    """
    R = (1 + R_prime * (actual_year)) ** (365/(360*actual_year)) - 1
    return R

def bootstrap_zero_rates(swap_rates, maturities):
    if maturities[0] != 1:
        raise ValueError("The first maturity must be 2 years.")
    zero_rates = [swap_rates[0]]
    for n in range(1, len(maturities)):
        SWn = swap_rates[n]
        sum_discounted = 0
        for i in range(n):
            sum_discounted += 1 / (1 + zero_rates[i]) ** (i + 1)
        Rn = ((1 + SWn) / (1 - SWn * sum_discounted)) ** (1 / (maturities[n])) - 1
        zero_rates.append(Rn)
    return zero_rates

def convert_to_zero_coupon(df):
    below_or_equal_one = [col for col in df.columns if isinstance(col, float) and col <= 1]
    below_or_equal_one.append(1) if 1 in df.columns else None
    above_one = [col for col in df.columns if isinstance(col, (int, float)) and col >= 1]
    result = df.copy()
    
    if below_or_equal_one:
        for index, row in df.iterrows():
            result.loc[index, below_or_equal_one] = [
                convert_euribor_rate(row[col], col) for col in below_or_equal_one
            ]
    
    if above_one:
        for index, row in df.iterrows():
            swap_rates = row[above_one].values
            maturities = np.array(above_one)
            result.loc[index, above_one] = bootstrap_zero_rates(swap_rates, maturities)
    
    return result

def nelson_siegel_loadings(maturities, lambda_val):
    """Compute Nelson-Siegel factor loadings."""
    tau = np.array(maturities, dtype=np.float64)
    loading_1 = np.ones_like(tau)
    loading_2 = (1 - np.exp(-lambda_val * tau)) / (lambda_val * tau)
    loading_3 = loading_2 - np.exp(-lambda_val * tau)
    return np.vstack([loading_1, loading_2, loading_3]).T

def nelson_siegel_svensson_loadings(maturities, lambda_val1, lambda_val2):
    """Compute Nelson-Siegel-Svensson factor loadings."""
    tau = np.array(maturities, dtype=np.float64)
    loading_1 = np.ones_like(tau)
    loading_2 = (1 - np.exp(-lambda_val1 * tau)) / (lambda_val1 * tau)
    loading_3 = (1 - np.exp(-lambda_val2 * tau)) / (lambda_val2 * tau)
    loading_4 = loading_2 - np.exp(-lambda_val1 * tau)
    loading_5 = loading_3 - np.exp(-lambda_val2 * tau)
    return np.vstack([loading_1, loading_2, loading_4, loading_5]).T

def nelson_siegel_generalized_loadings(maturities, lambda_val1, lambda_val2):
    """Compute Nelson-Siegel-Svensson factor loadings."""
    tau = np.array(maturities, dtype=np.float64)
    loading_1 = np.ones_like(tau)
    loading_2 = (1 - np.exp(-lambda_val1 * tau)) / (lambda_val1 * tau)
    loading_3 = (1 - np.exp(-lambda_val2 * tau)) / (lambda_val2 * tau)
    loading_4 = loading_2 - np.exp(-lambda_val1 * tau)
    loading_5 = loading_3 - np.exp(-lambda_val2 * tau)
    return np.vstack([loading_1, loading_2, loading_3, loading_4, loading_5]).T

def kalman_filter_ns(y, H, F_ns, Q_ns, R_ns, mu_0_ns, P_0_ns):
    kf = KalmanFilter(transition_matrices=F_ns,
                      observation_matrices=H,
                      transition_covariance=Q_ns,
                      observation_covariance=R_ns,
                      initial_state_mean=mu_0_ns,
                      initial_state_covariance=P_0_ns)
    beta_filtered, _ = kf.filter(y)
    loglikelihood = kf.loglikelihood(y)
    return beta_filtered, _, loglikelihood

def kalman_filter_nss(y, H, F_nss, Q_nss, R_nss, mu_0_nss, P_0_nss):
    kf = KalmanFilter(transition_matrices=F_nss,
                      observation_matrices=H,
                      transition_covariance=Q_nss,
                      observation_covariance=R_nss,
                      initial_state_mean=mu_0_nss,
                      initial_state_covariance=P_0_nss)
    beta_filtered, _ = kf.filter(y)
    loglikelihood = kf.loglikelihood(y)
    return beta_filtered, _, loglikelihood

def kalman_filter_gns(y, H, F_gns, Q_gns, R_gns, mu_0_gns, P_0_gns):
    kf = KalmanFilter(transition_matrices=F_gns,
                      observation_matrices=H,
                      transition_covariance=Q_gns,
                      observation_covariance=R_gns,
                      initial_state_mean=mu_0_gns,
                      initial_state_covariance=P_0_gns)
    beta_filtered, _ = kf.filter(y)
    loglikelihood = kf.loglikelihood(y)
    return beta_filtered, _, loglikelihood

def sse(lambda_vals, yield_curve, F, Q, R, P0, mu0, maturities, method='ns'):
    """Calcule le lambda optimal pour différentes méthodes de Nelson-Siegel."""
    def objective_ns(lambda_val):
        H = nelson_siegel_loadings(maturities, lambda_val[0])
        beta_filtered, _, loglikelihood = kalman_filter_ns(yield_curve, H, F, Q, R, mu0, P0)
        y_pred = H @ beta_filtered.T
        return np.sum((yield_curve - y_pred.T) ** 2)

    def objective_nss_gns(lambda_vals):
        lambda_val1, lambda_val2 = lambda_vals
        if method == 'nss':
            H = nelson_siegel_svensson_loadings(maturities, lambda_val1, lambda_val2)
            beta_filtered, _, loglikelihood = kalman_filter_nss(yield_curve, H, F, Q, R, mu0, P0)
        elif method == 'gns':
            H = nelson_siegel_generalized_loadings(maturities, lambda_val1, lambda_val2)
            beta_filtered, _, loglikelihood = kalman_filter_gns(yield_curve, H, F, Q, R, mu0, P0)
        y_pred = H @ beta_filtered.T
        return np.sum((yield_curve - y_pred.T) ** 2)

    if method == 'ns':
        result = minimize(objective_ns, x0=[lambda_vals[0]], bounds=[(0.01, 30)], method='L-BFGS-B')
        return result.x[0]
    elif method in ['nss', 'gns']:
        result = minimize(objective_nss_gns, x0=[lambda_vals[0], lambda_vals[1]], 
                         bounds=[(0.01, 30), (0.01, 30)], method='L-BFGS-B')
        return result.x
    else:
        raise ValueError("Méthode non reconnue : choisissez 'ns', 'nss' ou 'gns'.")

def optimise_matrix(maturities, lambda_opt1, lambda_opt2, yield_curve, F, Q, R, P0, mu0, method='ns'):
    if method == 'ns':
        H_ns = nelson_siegel_loadings(maturities, lambda_opt1)
        H = H_ns
    elif method == 'nss':
        H_nss = nelson_siegel_svensson_loadings(maturities, lambda_opt1, lambda_opt2)
        H = H_nss
    elif method == 'gns':
        H_gns = nelson_siegel_generalized_loadings(maturities, lambda_opt1, lambda_opt2)
        H = H_gns
    else:
        raise ValueError('method not found')
    
    kf = KalmanFilter(
        transition_matrices=F,
        observation_matrices=H,
        transition_covariance=Q,
        observation_covariance=R,
        initial_state_covariance=P0,
        initial_state_mean=mu0
    )
    
    kf = kf.em(yield_curve, n_iter=50)
    F_opt = kf.transition_matrices
    Q_opt = kf.transition_covariance
    R_opt = kf.observation_covariance
    return F_opt, Q_opt, R_opt

def calcul_taux_estime(yield_curve, lambda_val1, lambda_val2, F, Q, R, P0, mu0, maturities, method='ns'):
    if method == 'ns':
        Hns = nelson_siegel_loadings(maturities, lambda_val1)
        H = Hns
        beta_filtered, _, loglikelihood = kalman_filter_ns(yield_curve, H, F, Q, R, mu0, P0)
    elif method == 'nss':
        Hnss = nelson_siegel_svensson_loadings(maturities, lambda_val1, lambda_val2)
        H = Hnss
        beta_filtered, _, loglikelihood = kalman_filter_nss(yield_curve, H, F, Q, R, mu0, P0)
    elif method == 'gns':
        Hgns = nelson_siegel_generalized_loadings(maturities, lambda_val1, lambda_val2)
        H = Hgns
        beta_filtered, _, loglikelihood = kalman_filter_gns(yield_curve, H, F, Q, R, mu0, P0)
    else:
        raise ValueError('method not found')

    y_pred = H @ beta_filtered.T
    y_pred = y_pred.T
    return y_pred, beta_filtered, loglikelihood

def calcul_taux_par_maturity(date, date_vue, maturities, lambda_opt1, lambda_opt2, beta, method='ns'):
    fmt = "%d/%m/%Y"
    date_dt = pd.to_datetime(date, format=fmt)
    date_vue_dt = pd.to_datetime(date_vue, format=fmt)
    
    if date_vue_dt not in date_dt.values:
        raise ValueError("date_vue not found")
    else:
        indice0 = np.where(date_dt == date_vue_dt)[0][0]

    taux_list = []
    for m in maturities:
        delta = m * 30 / 360
        if method == 'ns':
            H_ns = nelson_siegel_loadings([delta], lambda_opt1)
            taux = (beta[indice0] @ H_ns.T).flatten()[0]
        elif method == 'nss':
            H_nss = nelson_siegel_svensson_loadings([delta], lambda_opt1, lambda_opt2)
            taux = (beta[indice0] @ H_nss.T).flatten()[0]
        elif method == 'gns':
            H_gns = nelson_siegel_generalized_loadings([delta], lambda_opt1, lambda_opt2)
            taux = (beta[indice0] @ H_gns.T).flatten()[0]
        else:
            raise ValueError("Méthode non reconnue")
        
        taux_list.append(taux)

    return np.array(taux_list)

def calcul_taux_forward(date, date_vue, mat1, mat2, lambda_opt1, lambda_opt2, beta, method='ns'):
    fmt = "%d/%m/%Y"
    date_dt = pd.to_datetime(date, format=fmt)
    date_vue_dt = pd.to_datetime(date_vue, format=fmt)
    
    if date_vue_dt not in date_dt.values:
        raise ValueError("date_vue not found")
    else:
        indice0 = np.where(date_dt == date_vue_dt)[0][0]
    
    if not (mat1 < mat2):
        raise ValueError("Les maturités doivent vérifier : date_echeance1 < date_echeance2")
    
    mat1 = mat1 * 30 / 360
    mat2 = mat2 * 30 / 360
    maturities = np.array([mat1, mat2])
    if method == 'ns':
        H_ns = nelson_siegel_loadings(maturities, lambda_opt1)
        taux_ns = beta[indice0] @ H_ns.T
        taux_ns = taux_ns.T
        taux = taux_ns
    elif method == 'nss':
        H_nss = nelson_siegel_svensson_loadings(maturities, lambda_opt1, lambda_opt2)
        taux_nss = beta[indice0] @ H_nss.T
        taux_nss = taux_nss.T
        taux = taux_nss
    elif method == 'gns':
        H_gns = nelson_siegel_generalized_loadings(maturities, lambda_opt1, lambda_opt2)
        taux_gns = beta[indice0] @ H_gns.T
        taux_gns = taux_gns.T
        taux = taux_gns
    else:
        raise ValueError("Méthode non reconnue")
    
    r1 = taux[0]
    r2 = taux[1]
    fwd = ((1 + r2)**mat2 / (1 + r1)**mat1)**(1 / (mat2 - mat1)) - 1

    return fwd * 100

def forcast_taux(horizon, maturities, beta, lambda_opt1, lambda_opt2, method='ns'):
    maturities = np.array(maturities)
    maturities = maturities * 30 / 360
    if method == 'ns':
        H_ns = nelson_siegel_loadings(maturities, lambda_opt1)
        H = H_ns
    elif method == 'nss':
        H_nss = nelson_siegel_svensson_loadings(maturities, lambda_opt1, lambda_opt2)
        H = H_nss
    elif method == 'gns':
        H_gns = nelson_siegel_generalized_loadings(maturities, lambda_opt1, lambda_opt2)
        H = H_gns
    else:
        raise ValueError('method not found')
    
    var_model = VAR(beta)
    var_results = var_model.fit(maxlags=2)
    X_forecast = var_results.forecast(beta[-2:], steps=horizon)
    Y_pred = H @ X_forecast.T
    Y_pred = Y_pred.T
    return Y_pred

# Fonction pour trouver le chemin du logo
def find_logo_path():
    """Recherche le logo BIAT dans différents emplacements possibles."""
    logo_filenames = ["biat_logo.png", "BIAT_logo.png", "logo_biat.png", "logo.png"]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for filename in logo_filenames:
        logo_path = os.path.join(script_dir, filename)
        if os.path.exists(logo_path):
            return logo_path
    current_dir = os.getcwd()
    for filename in logo_filenames:
        logo_path = os.path.join(current_dir, filename)
        if os.path.exists(logo_path):
            return logo_path
    parent_dir = os.path.dirname(current_dir)
    for filename in logo_filenames:
        logo_path = os.path.join(parent_dir, filename)
        if os.path.exists(logo_path):
            return logo_path

# --- PyQt5 Application ---
class YieldCurveApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Modélisation Courbe des Taux - {BIAT_FULL_NAME}")
        self.setGeometry(50, 50, 1400, 900)
        self.setStyleSheet(f"QMainWindow {{ background-color: {PRIMARY_BLACK}; }}")
        
        # Data and model state
        self.data_raw = None
        self.data_zero = None
        self.maturities = None
        self.dates = None
        self.beta = None
        self.y_pred = None
        self.lambda_opt1 = None
        self.lambda_opt2 = None
        self.F_opt = None
        self.Q_opt = None
        self.R_opt = None
        self.mu0_opt = None
        self.P0_opt = None
        self.loglikelihood = None
        self.is_calibrated = False
        
        # Fixed initial lambdas
        self.lambda1_init_fixed = 0.065
        self.lambda2_init_fixed = 0.05

        self.init_ui()
    
    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # --- Header ---
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(15, 10, 15, 10)
        
        logo_label = QLabel()
        logo_path = find_logo_path()
        if logo_path and os.path.exists(logo_path):
            pixmap = QPixmap(logo_path)
            logo_label.setPixmap(pixmap.scaled(150, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            logo_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        else:
            logo_label.setText("Logo BIAT")
            logo_label.setStyleSheet(f"color: {PRIMARY_BLACK}; font-weight: bold;")
            logo_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            print("Attention: Logo BIAT non trouvé. Placez le fichier 'biat_logo.png' dans le même répertoire que ce script.")
        
        title_label = QLabel(BIAT_FULL_NAME)
        title_font = QFont("Segoe UI", 16, QFont.Bold)
        title_label.setFont(title_font)
        title_label.setStyleSheet(f"color: {PRIMARY_BLACK};")
        title_label.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)

        header_layout.addWidget(logo_label)
        header_layout.addStretch(1)
        header_layout.addWidget(title_label)
        header_layout.addStretch(1)
        header_widget.setStyleSheet(f"background-color: {ACCENT_BLACK}; border-bottom: 2px solid {BIAT_ORANGE};")
        
        main_layout.addWidget(header_widget)

        # --- Body ---
        body_widget = QWidget()
        body_layout = QHBoxLayout(body_widget)
        body_layout.setContentsMargins(15, 15, 15, 15)
        body_layout.setSpacing(15)
        
        # --- Left Panel: Inputs ---
        input_widget = QFrame()
        input_widget.setFrameShape(QFrame.StyledPanel)
        input_widget.setMinimumWidth(400)
        input_widget.setStyleSheet(f"background-color: {ACCENT_BLACK}; border-radius: 8px;")
        
        # Create a scroll area for the input panel
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet(f"""
            QScrollArea {{
                background-color: {ACCENT_BLACK};
                border: none;
            }}
            QScrollBar:vertical {{
                background: {ACCENT_BLACK};
                width: 12px;
                margin: 0px 0px 0px 0px;
                border: 1px solid {LIGHT_GRAY};
                border-radius: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: {BIAT_ORANGE};
                min-height: 20px;
                border-radius: 4px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                background: none;
                height: 0px;
            }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background: none;
            }}
        """)
        
        # Create a container widget for the scrollable content
        scroll_content = QWidget()
        input_layout = QVBoxLayout(scroll_content)
        input_layout.setSpacing(12)
        input_layout.setContentsMargins(12, 12, 12, 12)

        # Configuration Section
        config_label = QLabel("Configuration")
        config_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        config_label.setStyleSheet(f"color: {WHITE}; margin-bottom: 8px;")
        input_layout.addWidget(config_label)

        # File input
        file_layout = QHBoxLayout()
        self.file_button = QPushButton("Charger Fichier Excel")
        self.file_button.setStyleSheet(self.get_button_style())
        self.file_button.setIcon(self.style().standardIcon(QApplication.style().SP_DirOpenIcon))
        self.file_button.clicked.connect(self.load_file)
        self.file_label = QLabel("Aucun fichier chargé")
        self.file_label.setStyleSheet(f"font-style: italic; color: {LIGHT_GRAY};")
        file_layout.addWidget(self.file_button)
        file_layout.addWidget(self.file_label)
        input_layout.addLayout(file_layout)
        
        # Model selection
        model_layout = QHBoxLayout()
        model_label = QLabel("Modèle:")
        model_label.setStyleSheet(f"color: {WHITE};")
        self.model_combo = QComboBox()
        self.model_combo.addItems(['ns', 'nss', 'gns'])
        self.model_combo.setStyleSheet(self.get_combo_style())
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_combo)
        input_layout.addLayout(model_layout)

        # Calibration Button
        self.calibrate_button = QPushButton("Lancer Calibration")
        self.calibrate_button.setStyleSheet(self.get_button_style(primary=True))
        self.calibrate_button.setIcon(self.style().standardIcon(QApplication.style().SP_MediaPlay))
        self.calibrate_button.clicked.connect(self.run_calibration)
        self.calibrate_button.setEnabled(False)
        input_layout.addWidget(self.calibrate_button)
        
        # Separator
        line1 = QFrame()
        line1.setFrameShape(QFrame.HLine)
        line1.setFrameShadow(QFrame.Sunken)
        line1.setStyleSheet(f"background-color: {LIGHT_GRAY};")
        input_layout.addWidget(line1)

        # Analysis Section
        analysis_label = QLabel("Analyse & Prévision")
        analysis_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        analysis_label.setStyleSheet(f"color: {WHITE}; margin: 8px 0;")
        input_layout.addWidget(analysis_label)

        # ZC rate calculation
        zc_grid = QGridLayout()
        self.maturity_input = QLineEdit("3, 6, 12, 24, 60")
        self.zc_date_input = QLineEdit("")
        self.zc_button = QPushButton("Calculer Taux ZC")
        self.zc_button.setStyleSheet(self.get_button_style())
        self.zc_button.clicked.connect(self.calculate_zc_rate)
        self.zc_button.setEnabled(False)
        zc_grid.addWidget(QLabel("Maturités (mois, séparés par virgule):"), 0, 0, 1, 2)
        zc_grid.addWidget(self.maturity_input, 1, 0, 1, 2)
        zc_grid.addWidget(QLabel("Date Observation (JJ/MM/AAAA):"), 2, 0)
        zc_grid.addWidget(self.zc_date_input, 2, 1)
        zc_grid.addWidget(self.zc_button, 3, 0, 1, 2)
        input_layout.addLayout(zc_grid)
        
        # Plotting
        plot_layout = QHBoxLayout()
        self.plot_date_input = QLineEdit("")
        self.plot_button = QPushButton("Afficher Courbe")
        self.plot_button.setStyleSheet(self.get_button_style())
        self.plot_button.clicked.connect(self.plot_rates)
        self.plot_button.setEnabled(False)
        plot_layout.addWidget(QLabel("Date Courbe (JJ/MM/AAAA):"))
        plot_layout.addWidget(self.plot_date_input)
        plot_layout.addWidget(self.plot_button)
        input_layout.addLayout(plot_layout)
        
        # Forward rate
        forward_grid = QGridLayout()
        self.fwd_mat1_input = QLineEdit("3")
        self.fwd_mat2_input = QLineEdit("6")
        self.fwd_date_input = QLineEdit("")
        self.fwd_button = QPushButton("Calculer Taux Forward")
        self.fwd_button.setStyleSheet(self.get_button_style())
        self.fwd_button.clicked.connect(self.calculate_forward_rate)
        self.fwd_button.setEnabled(False)
        forward_grid.addWidget(QLabel("Maturité 1 (mois):"), 0, 0)
        forward_grid.addWidget(self.fwd_mat1_input, 0, 1)
        forward_grid.addWidget(QLabel("Maturité 2 (mois):"), 1, 0)
        forward_grid.addWidget(self.fwd_mat2_input, 1, 1)
        forward_grid.addWidget(QLabel("Date Observation (JJ/MM/AAAA):"), 2, 0)
        forward_grid.addWidget(self.fwd_date_input, 2, 1)
        forward_grid.addWidget(self.fwd_button, 3, 0, 1, 2)
        input_layout.addLayout(forward_grid)
        
        # Forecasting
        forecast_grid = QGridLayout()
        self.horizon_input = QLineEdit("12")
        self.forecast_maturities_input = QLineEdit("12, 24, 60, 120")
        self.forecast_button = QPushButton("Prévoir Taux ZC")
        self.forecast_button.setStyleSheet(self.get_button_style())
        self.forecast_button.clicked.connect(self.forecast_rates)
        self.forecast_button.setEnabled(False)
        forecast_grid.addWidget(QLabel("Horizon Prévision (pas):"), 0, 0)
        forecast_grid.addWidget(self.horizon_input, 0, 1)
        forecast_grid.addWidget(QLabel("Maturités (mois, séparés par virgule):"), 1, 0, 1, 2)
        forecast_grid.addWidget(self.forecast_maturities_input, 2, 0, 1, 2)
        forecast_grid.addWidget(self.forecast_button, 3, 0, 1, 2)
        input_layout.addLayout(forecast_grid)

        # Separator
        line2 = QFrame()
        line2.setFrameShape(QFrame.HLine)
        line2.setFrameShadow(QFrame.Sunken)
        line2.setStyleSheet(f"background-color: {LIGHT_GRAY};")
        input_layout.addWidget(line2)

        # Beta export
        export_layout = QHBoxLayout()
        self.export_button = QPushButton("Exporter Beta (Excel)")
        self.export_button.setStyleSheet(self.get_button_style())
        self.export_button.setIcon(self.style().standardIcon(QApplication.style().SP_DirLinkIcon))
        self.export_button.clicked.connect(self.export_beta)
        self.export_button.setEnabled(False)
        export_layout.addWidget(self.export_button)
        input_layout.addLayout(export_layout)
        
        input_layout.addStretch(1)
        
        # Set the scroll content widget
        scroll_area.setWidget(scroll_content)
        # Add scroll area to the input widget layout
        input_widget_layout = QVBoxLayout(input_widget)
        input_widget_layout.addWidget(scroll_area)
        body_layout.addWidget(input_widget, 1)
        
        # --- Right Panel: Results and Plot ---
        result_widget = QFrame()
        result_layout = QVBoxLayout(result_widget)
        result_layout.setSpacing(12)
        result_layout.setContentsMargins(12, 12, 12, 12)
        result_widget.setStyleSheet(f"background-color: {ACCENT_BLACK}; border-radius: 8px;")
        
        # Results Text Area
        result_label = QLabel("Résultats & Logs")
        result_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        result_label.setStyleSheet(f"color: {WHITE}; margin-bottom: 8px;")
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setFont(QFont("Consolas", 9))
        self.result_text.setStyleSheet(f"background-color: {WHITE}; border: 1px solid {LIGHT_GRAY}; color: {PRIMARY_BLACK};")
        self.result_text.setMinimumHeight(150)
        result_layout.addWidget(result_label)
        result_layout.addWidget(self.result_text)
        
        # Plot Area
        plot_label = QLabel("Graphique")
        plot_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        plot_label.setStyleSheet(f"color: {WHITE}; margin-bottom: 8px;")
        self.figure, self.ax = plt.subplots(figsize=(10, 5))
        self.figure.patch.set_facecolor(ACCENT_BLACK)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        result_layout.addWidget(plot_label)
        result_layout.addWidget(self.canvas, stretch=2)
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.ax.set_facecolor(WHITE)
        plt.tight_layout(pad=2.0)
        
        body_layout.addWidget(result_widget, 2)
        main_layout.addWidget(body_widget, stretch=1)

        # --- Status Bar ---
        self.status_bar = QStatusBar()
        self.status_bar.setStyleSheet(f"background-color: {ACCENT_BLACK}; color: {WHITE};")
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Prêt")

    # --- Styling Helpers ---
    def get_button_style(self, primary=False):
        bg_color = BIAT_ORANGE if primary else ACCENT_BLACK
        hover_bg = "#E68A0D" if primary else "#3A4A4B"
        return f"""
            QPushButton {{
                background-color: {bg_color};
                color: {WHITE};
                border: 1px solid {LIGHT_GRAY};
                padding: 8px 16px;
                font-family: 'Segoe UI';
                font-size: 11pt;
                border-radius: 4px;
            }}
            QPushButton:hover {{
                background-color: {hover_bg};
            }}
            QPushButton:pressed {{
                background-color: {bg_color};
            }}
            QPushButton:disabled {{
                background-color: #666666;
                color: #999999;
            }}
        """

    def get_combo_style(self):
        return f"""
            QComboBox {{
                background-color: {WHITE};
                color: {PRIMARY_BLACK};
                border: 1px solid {LIGHT_GRAY};
                padding: 5px;
                font-family: 'Segoe UI';
                font-size: 11pt;
                border-radius: 4px;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
            QComboBox::down-arrow {{
                image: url(down_arrow.png);
                width: 12px;
                height: 12px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {WHITE};
                selection-background-color: {BIAT_ORANGE};
                color: {PRIMARY_BLACK};
                border: 1px solid {LIGHT_GRAY};
            }}
        """

    # --- Core Logic Methods ---
    def log_message(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.result_text.append(f"[{timestamp}] {message}")
        QApplication.processEvents()

    def load_file(self):
        self.status_bar.showMessage("Chargement du fichier...")
        file_name, _ = QFileDialog.getOpenFileName(self, "Ouvrir Fichier Excel", "", "Excel Files (*.xlsx *.xls)")
        if file_name:
            try:
                self.log_message(f"Chargement du fichier: {file_name}...")
                self.data_raw = pd.read_excel(file_name)
                
                if 'Date' not in self.data_raw.columns:
                    raise ValueError("La colonne 'Date' est manquante dans le fichier.")
                if len(self.data_raw.columns) < 2:
                    raise ValueError("Le fichier doit contenir au moins la colonne 'Date' et une colonne de taux.")

                self.data_raw['Date'] = pd.to_datetime(self.data_raw['Date'], dayfirst=True).dt.strftime('%d/%m/%Y')
                self.data_raw = self.data_raw.sort_values(by='Date', key=lambda d: pd.to_datetime(d, format='%d/%m/%Y'))
                self.data_raw = self.data_raw.dropna(axis=1, how='all')
                self.data_raw = self.data_raw.dropna(axis=0)
                
                cols_to_divide = self.data_raw.columns.difference(['Date'])
                for col in cols_to_divide:
                    self.data_raw[col] = pd.to_numeric(self.data_raw[col], errors='coerce')
                self.data_raw = self.data_raw.dropna(subset=cols_to_divide)
                
                self.data_raw[cols_to_divide] = self.data_raw[cols_to_divide] / 100
                
                self.maturities = np.array(self.data_raw.columns[1:], dtype=np.float64)
                self.dates = self.data_raw['Date']
                
                self.log_message("Conversion en taux zéro-coupon...")
                self.data_zero = convert_to_zero_coupon(self.data_raw)
                
                if self.data_zero.isnull().values.any():
                    self.log_message("Avertissement: NaNs détectés après conversion ZC. Remplacement par ffill/bfill.")
                    self.data_zero = self.data_zero.fillna(method='ffill').fillna(method='bfill')

                self.file_label.setText(file_name.split('/')[-1])
                self.file_label.setStyleSheet(f"color: {WHITE};")
                self.log_message("Fichier chargé et traité avec succès.")
                self.log_message(f"Données Zéro-Coupon (premières lignes):\n{self.data_zero.head().to_string()}")
                
                self.calibrate_button.setEnabled(True)
                self.set_analysis_buttons_enabled(False)
                self.is_calibrated = False
                
                latest_date = self.dates.iloc[-1]
                self.zc_date_input.setText(latest_date)
                self.plot_date_input.setText(latest_date)
                self.fwd_date_input.setText(latest_date)
                
                self.status_bar.showMessage("Fichier chargé avec succès")
            except Exception as e:
                self.log_message(f"Erreur lors du chargement du fichier: {str(e)}")
                QMessageBox.critical(self, "Erreur de Chargement", f"Impossible de charger ou traiter le fichier:\n{str(e)}")
                self.file_label.setText("Échec du chargement")
                self.file_label.setStyleSheet(f"color: {BIAT_ORANGE};")
                self.calibrate_button.setEnabled(False)
                self.set_analysis_buttons_enabled(False)
                self.is_calibrated = False
                self.data_raw = None
                self.data_zero = None
                self.status_bar.showMessage("Erreur lors du chargement")

    def run_calibration(self):
        if self.data_zero is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger un fichier de données.")
            self.status_bar.showMessage("Aucun fichier chargé")
            return

        try:
            self.status_bar.showMessage("Calibration en cours...")
            self.log_message("Début de la calibration...")
            self.calibrate_button.setEnabled(False)
            self.calibrate_button.setText("Calibration en cours...")
            QApplication.processEvents()

            yield_curve_data = self.data_zero.iloc[:, 1:].values
            method = self.model_combo.currentText()
            method_to_n_factors = {'ns': 3, 'nss': 4, 'gns': 5}
            if method not in method_to_n_factors:
                raise ValueError(f"Méthode inconnue: {method}")
            n_factors = method_to_n_factors[method]

            F_init = np.eye(n_factors)
            Q_init = np.eye(n_factors) * 0.01
            R_init = np.eye(len(self.maturities)) * 0.01
            P0_init = np.eye(n_factors)
            mu0_init = np.zeros(n_factors)

            self.log_message(f"Optimisation de Lambda ({method.upper()})...")
            lambda_init = [self.lambda1_init_fixed, self.lambda2_init_fixed]
            if method == 'ns':
                self.lambda_opt1 = sse([lambda_init[0]], yield_curve_data, F_init, Q_init, R_init, P0_init, mu0_init, self.maturities, method)
                self.lambda_opt2 = None
                self.log_message(f"Lambda Optimal (NS): {self.lambda_opt1:.4f}")
            else:
                lambda_opts = sse(lambda_init, yield_curve_data, F_init, Q_init, R_init, P0_init, mu0_init, self.maturities, method)
                self.lambda_opt1, self.lambda_opt2 = lambda_opts[0], lambda_opts[1]
                self.log_message(f"Lambdas Optimaux ({method.upper()}): L1={self.lambda_opt1:.4f}, L2={self.lambda_opt2:.4f}")

            self.log_message("Optimisation des matrices (EM)...")
            self.F_opt, self.Q_opt, self.R_opt = optimise_matrix(
                self.maturities, self.lambda_opt1, self.lambda_opt2, yield_curve_data,
                F_init, Q_init, R_init, P0_init, mu0_init, method
            )
            self.log_message("Optimisation EM terminée.")

            self.log_message("Estimation des taux et des facteurs Beta...")
            self.y_pred, self.beta, self.loglikelihood = calcul_taux_estime(
                yield_curve_data, self.lambda_opt1, self.lambda_opt2,
                self.F_opt, self.Q_opt, self.R_opt, P0_init, mu0_init,
                self.maturities, method
            )
            
            if np.isnan(self.beta).any() or np.isnan(self.y_pred).any():
                self.log_message("Erreur: NaNs générés pendant l'estimation des taux/beta.")
                raise ValueError("Calibration a produit des NaNs.")

            self.log_message(f"Calibration terminée. Log-vraisemblance: {self.loglikelihood:.4f}")
            self.is_calibrated = True
            self.set_analysis_buttons_enabled(True)
            
            self.plot_rates(date_to_plot=self.dates.iloc[-1])
            self.status_bar.showMessage("Calibration terminée")
        except Exception as e:
            self.log_message(f"Erreur pendant la calibration: {str(e)}")
            QMessageBox.critical(self, "Erreur de Calibration", f"La calibration a échoué:\n{str(e)}")
            self.is_calibrated = False
            self.set_analysis_buttons_enabled(False)
            self.status_bar.showMessage("Erreur de calibration")
        finally:
            self.calibrate_button.setEnabled(True)
            self.calibrate_button.setText("Lancer Calibration")

    def set_analysis_buttons_enabled(self, enabled):
        self.zc_button.setEnabled(enabled)
        self.plot_button.setEnabled(enabled)
        self.fwd_button.setEnabled(enabled)
        self.forecast_button.setEnabled(enabled)
        self.export_button.setEnabled(enabled)

    def check_calibration(self):
        if not self.is_calibrated:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord lancer la calibration après avoir chargé les données.")
            self.status_bar.showMessage("Calibration requise")
            return False
        return True

    def calculate_zc_rate(self):
        if not self.check_calibration():
            return
        
        try:
            self.status_bar.showMessage("Calcul des taux ZC...")
            maturity_input_str = self.maturity_input.text().replace(" ", "")
            if not maturity_input_str:
                raise ValueError("Veuillez entrer au moins une maturité.")
            maturities_months = [float(m) for m in maturity_input_str.split(',')]
            date_vue = self.zc_date_input.text()
            method = self.model_combo.currentText()
            
            self.log_message(f"Calcul des taux ZC pour les maturités {maturities_months} mois à la date {date_vue}...")
            taux = calcul_taux_par_maturity(self.dates, date_vue, maturities_months, 
                                            self.lambda_opt1, self.lambda_opt2, self.beta, method)
            taux_percent = taux * 100
            
            self.log_message(f"--- Taux Zéro-Coupon ({date_vue}) ---")
            results = [f"  Maturité {m} mois: {rate:.4f}%" for m, rate in zip(maturities_months, taux_percent)]
            self.log_message("\n".join(results))
            self.log_message("-----------------------------------")
            self.status_bar.showMessage("Taux ZC calculés")
        except Exception as e:
            self.log_message(f"Erreur calcul ZC: {str(e)}")
            QMessageBox.critical(self, "Erreur", f"Impossible de calculer le taux ZC:\n{str(e)}")
            self.status_bar.showMessage("Erreur de calcul ZC")

    def plot_rates(self, date_to_plot=None):
        if not self.check_calibration():
            return
        
        try:
            self.status_bar.showMessage("Affichage de la courbe...")
            plot_date = date_to_plot if date_to_plot else self.plot_date_input.text()
            if not plot_date:
                raise ValueError("Veuillez entrer une date pour l'affichage.")
            
            date_dt = pd.to_datetime(plot_date, format='%d/%m/%Y')
            date_series_dt = pd.to_datetime(self.dates, format='%d/%m/%Y')
            
            if date_dt not in date_series_dt.values:
                closest_date = date_series_dt.iloc[(date_series_dt - date_dt).abs().argsort()[:1]].iloc[0]
                self.log_message(f"Avertissement: Date {plot_date} non trouvée. Affichage pour {closest_date.strftime('%d/%m/%Y')}")
                plot_date = closest_date.strftime('%d/%m/%Y')
                self.plot_date_input.setText(plot_date)
                date_dt = closest_date
            
            idx = np.where(date_series_dt == date_dt)[0][0]
            y_true = self.data_zero.iloc[:, 1:].values[idx]
            y_pred_plot = self.y_pred[idx]
            
            self.log_message(f"Affichage de la courbe des taux pour le {plot_date}...")
            self.ax.clear()
            self.ax.plot(self.maturities, 100 * y_true, 'o-', color=BIAT_ORANGE, label='Taux ZC Observé')
            self.ax.plot(self.maturities, 100 * y_pred_plot, 'x--', color=PRIMARY_BLACK, label=f'Taux Estimé ({self.model_combo.currentText().upper()})')
            self.ax.set_xlabel('Maturité (Années)')
            self.ax.set_ylabel('Taux (%)')
            self.ax.set_title(f'Courbe des Taux Zéro-Coupon - {plot_date}')
            self.ax.legend()
            self.ax.grid(True, linestyle='--', alpha=0.6)
            self.ax.set_facecolor(WHITE)
            self.figure.tight_layout(pad=2.0)
            self.canvas.draw()
            self.log_message(f"Graphique mis à jour pour le {plot_date}.")
            self.status_bar.showMessage("Courbe affichée")
        except Exception as e:
            self.log_message(f"Erreur lors de l'affichage: {str(e)}")
            QMessageBox.critical(self, "Erreur", f"Impossible d'afficher les taux:\n{str(e)}")
            self.status_bar.showMessage("Erreur d'affichage")

    def calculate_forward_rate(self):
        if not self.check_calibration():
            return
        
        try:
            self.status_bar.showMessage("Calcul du taux forward...")
            mat1 = float(self.fwd_mat1_input.text())
            mat2 = float(self.fwd_mat2_input.text())
            date = self.fwd_date_input.text()
            method = self.model_combo.currentText()
            
            if not date:
                raise ValueError("Veuillez entrer une date d'observation.")
            
            self.log_message(f"Calcul du taux forward F({mat1}m, {mat2}m) à la date {date}...")
            fwd_rate = calcul_taux_forward(self.dates, date, mat1, mat2, 
                                           self.lambda_opt1, self.lambda_opt2, self.beta, method)
            self.log_message(f"--- Taux Forward Calculé ---")
            self.log_message(f"  F({mat1}m, {mat2}m) au {date}: {fwd_rate:.4f}%")
            self.log_message("---------------------------")
            self.status_bar.showMessage("Taux forward calculé")
        except Exception as e:
            self.log_message(f"Erreur calcul forward: {str(e)}")
            QMessageBox.critical(self, "Erreur", f"Impossible de calculer le taux forward:\n{str(e)}")
            self.status_bar.showMessage("Erreur de calcul forward")

    def forecast_rates(self):
        if not self.check_calibration():
            return
        
        try:
            self.status_bar.showMessage("Prévision des taux ZC...")
            horizon = int(self.horizon_input.text())
            if horizon <= 0:
                raise ValueError("L'horizon doit être positif.")
            
            maturities_input_str = self.forecast_maturities_input.text().replace(" ", "")
            if not maturities_input_str:
                raise ValueError("Veuillez entrer au moins une maturité pour la prévision.")
            maturities_months = [float(x) for x in maturities_input_str.split(',')]
            method = self.model_combo.currentText()
            
            self.log_message(f"Prévision des taux ZC pour les maturités {maturities_months} mois sur un horizon de {horizon} pas...")
            forecasted_rates = forcast_taux(horizon, maturities_months, self.beta, 
                                            self.lambda_opt1, self.lambda_opt2, method)
            
            if np.isnan(forecasted_rates).any():
                self.log_message("Erreur: NaNs générés pendant la prévision.")
                raise ValueError("La prévision a produit des NaNs.")
                
            self.log_message(f"--- Prévisions Taux ZC (Horizon={horizon}) ---")
            forecast_df = pd.DataFrame(forecasted_rates * 100, 
                                       columns=[f'{m}m' for m in maturities_months], 
                                       index=[f'Pas {i+1}' for i in range(horizon)])
            self.log_message(f"\n{forecast_df.to_string(float_format='%.4f')}")
            self.log_message("-----------------------------------------")
            
            self.ax.clear()
            for i, mat in enumerate(maturities_months):
                self.ax.plot(range(1, horizon + 1), forecasted_rates[:, i] * 100, label=f'Maturité {mat}m', marker='o', linestyle='-')
            self.ax.set_xlabel('Horizon de Prévision (Pas)')
            self.ax.set_ylabel('Taux ZC Prévu (%)')
            self.ax.set_title(f'Prévision des Taux Zéro-Coupon ({method.upper()})')
            self.ax.legend()
            self.ax.grid(True, linestyle='--', alpha=0.6)
            self.ax.set_facecolor(WHITE)
            self.figure.tight_layout(pad=2.0)
            self.canvas.draw()
            self.log_message("Graphique de prévision mis à jour.")
            self.status_bar.showMessage("Prévision terminée")
        except Exception as e:
            self.log_message(f"Erreur de prévision: {str(e)}")
            QMessageBox.critical(self, "Erreur", f"Impossible de prévoir les taux:\n{str(e)}")
            self.status_bar.showMessage("Erreur de prévision")

    def export_beta(self):
        if not self.check_calibration():
            return
        
        try:
            self.status_bar.showMessage("Exportation des facteurs Beta...")
            method = self.model_combo.currentText()
            method_to_n_factors = {'ns': 3, 'nss': 4, 'gns': 5}
            if method not in method_to_n_factors:
                raise ValueError(f"Méthode inconnue: {method}")
            n_factors = method_to_n_factors[method]
            
            beta_df = pd.DataFrame(
                self.beta,
                columns=[f'beta{i+1}' for i in range(n_factors)],
                index=pd.to_datetime(self.dates, format='%d/%m/%Y')
            )
            
            file_name, _ = QFileDialog.getSaveFileName(self, "Exporter Beta vers Excel", "beta_factors.xlsx", "Excel Files (*.xlsx)")
            if file_name:
                self.log_message(f"Exportation des facteurs Beta vers {file_name}...")
                beta_df.to_excel(file_name, index=True, index_label='Date')
                self.log_message("Exportation Beta terminée avec succès.")
                self.status_bar.showMessage("Beta exporté")
        except Exception as e:
            self.log_message(f"Erreur d'exportation Beta: {str(e)}")
            QMessageBox.critical(self, "Erreur", f"Impossible d'exporter les facteurs Beta:\n{str(e)}")
            self.status_bar.showMessage("Erreur d'exportation")

# --- Main Execution ---
if __name__ == '__main__':
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    window = YieldCurveApp()
    window.show()
    sys.exit(app.exec_())
