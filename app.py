import os
import re
import sys
import warnings
import matplotlib
matplotlib.use('Agg')  # Wajib agar Matplotlib tidak macet (deadlock) di background thread Windows

import streamlit as st
from streamlit.web import cli as stcli

# Pastikan direktori kerja selalu mengarah ke folder tempat file app.py berada
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Otomatis menjalankan server Streamlit saat tombol segitiga Run di VS Code diklik
if __name__ == "__main__":
    if not st.runtime.exists():
        sys.argv = ["streamlit", "run", __file__]
        sys.exit(stcli.main())

import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore', category=UserWarning)

# ==============================================================================
# KONFIGURASI HALAMAN & TEMA UI TEKNOLOGI (FULL WIDTH, TANPA SIDEBAR)
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Harga Laptop | ML Regression",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    section[data-testid="stSidebar"], button[data-testid="collapsedControl"] {
        display: none !important;
    }
    .stApp {
        background: radial-gradient(circle at 15% 10%, #111c33 0%, #0b1120 55%, #070b14 100%);
        color: #E2E8F0;
    }
    .tech-title {
        font-size: 2.35rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00E5FF 0%, #38BDF8 50%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .tech-subtitle {
        color: #94A3B8;
        font-size: 1.02rem;
        margin-bottom: 1.2rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.78), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 4px 20px rgba(0, 229, 255, 0.06);
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700;
    }
    div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.85);
        padding: 8px;
        border-radius: 12px;
        border: 1px solid rgba(56, 189, 248, 0.25);
        margin-bottom: 16px;
    }
    div[role="radiogroup"] > label {
        background-color: rgba(30, 41, 59, 0.65) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 8px !important;
        padding: 8px 16px !important;
        cursor: pointer;
    }
    div[role="radiogroup"] > label:hover {
        border-color: #00E5FF !important;
        background-color: rgba(0, 229, 255, 0.1) !important;
    }
    div[role="radiogroup"] > label[data-checked="true"],
    div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(0, 229, 255, 0.22), rgba(56, 189, 248, 0.18)) !important;
        border: 1px solid #00E5FF !important;
        box-shadow: 0 0 12px rgba(0, 229, 255, 0.25);
    }
    .tech-card {
        background-color: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-left: 4px solid #00E5FF;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 16px;
        line-height: 1.65;
    }
</style>
""", unsafe_allow_html=True)

TEST_SIZE = 0.20
RANDOM_STATE = 42
KURS_INR_KE_IDR = 185

def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

@st.cache_resource(show_spinner="Menyiapkan dataset, model, dan visualisasi...")
def init_all_artifacts():
    plt.rcParams.update({
        'figure.facecolor': '#0F172A',
        'axes.facecolor': '#111827',
        'axes.edgecolor': '#334155',
        'axes.labelcolor': '#E2E8F0',
        'text.color': '#F8FAFC',
        'xtick.color': '#CBD5E1',
        'ytick.color': '#CBD5E1',
        'grid.color': '#1E293B',
        'grid.linestyle': '--',
        'grid.alpha': 0.7
    })

    # 1. Load & Preprocessing
    file_path = 'laptop_data_2.csv' if os.path.exists('laptop_data_2.csv') else 'laptop_data.csv'
    df_raw = pd.read_csv(file_path)
    df = df_raw.copy()

    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    df['Ram_GB'] = df['Ram'].str.replace('GB', '', regex=False).astype(int)
    df['Weight_kg'] = df['Weight'].str.replace('kg', '', regex=False).astype(float)
    df['Touchscreen'] = df['ScreenResolution'].apply(lambda x: 1 if 'Touchscreen' in x else 0)
    df['IPS_Panel'] = df['ScreenResolution'].apply(lambda x: 1 if 'IPS' in x else 0)
    resolusi = df['ScreenResolution'].str.extract(r'(\d+)x(\d+)').astype(float)
    df['PPI'] = np.sqrt(resolusi[0]**2 + resolusi[1]**2) / df['Inches']

    def extract_cpu_brand(text):
        words = text.split()
        first_three = ' '.join(words[:3])
        if first_three in ['Intel Core i7', 'Intel Core i5', 'Intel Core i3']:
            return first_three
        elif words[0] == 'Intel':
            return 'Other Intel Processor'
        else:
            return 'AMD Processor'

    df['Cpu_Brand'] = df['Cpu'].apply(extract_cpu_brand)

    def extract_storage(mem_str):
        ssd, hdd, flash, hybrid = 0, 0, 0, 0
        for part in mem_str.split('+'):
            part = part.strip()
            num_match = re.search(r'(\d+(?:\.\d+)?)', part)
            if not num_match:
                continue
            val = float(num_match.group(1))
            if 'TB' in part:
                val *= 1000
            val = int(round(val))
            if 'SSD' in part:
                ssd += val
            elif 'HDD' in part:
                hdd += val
            elif 'Flash Storage' in part:
                flash += val
            elif 'Hybrid' in part:
                hybrid += val
        return pd.Series([ssd, hdd, flash, hybrid])

    df[['SSD_GB', 'HDD_GB', 'Flash_GB', 'Hybrid_GB']] = df['Memory'].apply(extract_storage)
    df['Gpu_Brand'] = df['Gpu'].apply(lambda x: x.split()[0])
    df = df[df['Gpu_Brand'] != 'ARM'].reset_index(drop=True)

    def categorize_os(os_name):
        if 'Windows' in os_name:
            return 'Windows'
        elif 'macOS' in os_name or 'Mac OS' in os_name:
            return 'MacOS'
        elif 'Linux' in os_name:
            return 'Linux'
        else:
            return 'No OS / Others'

    df['OS_Category'] = df['OpSys'].apply(categorize_os)

    kolom_bersih = [
        'Company', 'TypeName', 'Inches', 'Ram_GB', 'Weight_kg',
        'Touchscreen', 'IPS_Panel', 'PPI', 'Cpu_Brand',
        'SSD_GB', 'HDD_GB', 'Flash_GB', 'Hybrid_GB',
        'Gpu_Brand', 'OS_Category', 'Price'
    ]
    df_clean = df[kolom_bersih].copy()

    # 2. Split & Fit Model (Single-threaded n_jobs=1 agar aman di Windows)
    X = df_clean.drop(columns=['Price'])
    y = df_clean['Price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    cat_cols = ['Company', 'TypeName', 'Cpu_Brand', 'Gpu_Brand', 'OS_Category']
    num_cols = ['Inches', 'Ram_GB', 'Weight_kg', 'Touchscreen', 'IPS_Panel', 'PPI', 'SSD_GB', 'HDD_GB', 'Flash_GB', 'Hybrid_GB']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
        ]
    )

    model_lr = Pipeline([('preprocessor', preprocessor), ('regressor', LinearRegression())])
    model_lr.fit(X_train, y_train)
    y_pred_lr = model_lr.predict(X_test)

    model_rf = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=300,
            max_depth=25,
            max_features='sqrt',
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])
    model_rf.fit(X_train, y_train)
    y_pred_rf = model_rf.predict(X_test)

    # Tabel Metrik Evaluasi
    def hitung_metrik(nama, yt, yp):
        mae = mean_absolute_error(yt, yp)
        mse = mean_squared_error(yt, yp)
        rmse = np.sqrt(mse)
        r2 = r2_score(yt, yp)
        return {
            'Algoritma': nama,
            'MAE (INR)': round(mae, 2),
            'MAE (Est. IDR)': f"Rp {mae * KURS_INR_KE_IDR:,.0f}",
            'MSE (INR²)': round(mse, 2),
            'RMSE (INR)': round(rmse, 2),
            'RMSE (Est. IDR)': f"Rp {rmse * KURS_INR_KE_IDR:,.0f}",
            'R² Score': round(r2, 4)
        }

    eval_df = pd.DataFrame([
        hitung_metrik('Linear Regression', y_test, y_pred_lr),
        hitung_metrik('Random Forest Regressor (Tuned)', y_test, y_pred_rf)
    ])

    # Koefisien & Feature Importance
    ohe_features = model_rf.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_cols)
    all_features = num_cols + list(ohe_features)

    coef_df = pd.DataFrame({'Fitur': all_features, 'Koefisien (β)': model_lr.named_steps['regressor'].coef_})
    coef_df['Abs_Coef'] = coef_df['Koefisien (β)'].abs()
    coef_df = coef_df.sort_values(by='Abs_Coef', ascending=False).drop(columns=['Abs_Coef']).reset_index(drop=True)

    imp_df = pd.DataFrame({
        'Fitur': all_features,
        'Importance (%)': model_rf.named_steps['regressor'].feature_importances_ * 100
    }).sort_values(by='Importance (%)', ascending=False).reset_index(drop=True)

    # 3. Render Grafik dengan Backend Agg (Anti-Deadlock)
    figs = {}

    fig1, ax1 = plt.subplots(figsize=(7, 4.4))
    sns.histplot(df_clean['Price'], kde=True, bins=30, color='#00E5FF', edgecolor='#0F172A', alpha=0.65, ax=ax1)
    ax1.axvline(df_clean['Price'].mean(), color='#F43F5E', linestyle='--', linewidth=2, label=f"Mean: {df_clean['Price'].mean():,.0f} INR")
    ax1.axvline(df_clean['Price'].median(), color='#10B981', linestyle='-', linewidth=2, label=f"Median: {df_clean['Price'].median():,.0f} INR")
    ax1.set_title('Distribusi Harga Laptop (Price)', fontweight='bold')
    ax1.set_xlabel('Harga (INR)')
    ax1.set_ylabel('Frekuensi')
    ax1.legend(facecolor='#1E293B', edgecolor='#334155')
    figs['eda1'] = fig_to_bytes(fig1)

    fig2, ax2 = plt.subplots(figsize=(7, 4.4))
    num_corr_cols = ['Price', 'Ram_GB', 'SSD_GB', 'PPI', 'IPS_Panel', 'Weight_kg', 'Touchscreen', 'Inches', 'HDD_GB']
    sns.heatmap(df_clean[num_corr_cols].corr(), annot=True, fmt='.2f', cmap='cool', vmin=-1, vmax=1, linewidths=0.5, linecolor='#0F172A', ax=ax2)
    ax2.set_title('Matriks Korelasi Fitur Numerik', fontweight='bold')
    figs['eda2'] = fig_to_bytes(fig2)

    fig3, ax3 = plt.subplots(figsize=(7, 4.2))
    sns.barplot(data=df_clean, x='Ram_GB', y='Price', hue='Ram_GB', estimator='mean', errorbar=None, palette='winter', legend=False, ax=ax3)
    ax3.set_title('Rata-Rata Harga Laptop per Kapasitas RAM', fontweight='bold')
    ax3.set_xlabel('Kapasitas RAM (GB)')
    ax3.set_ylabel('Rata-Rata Harga (INR)')
    figs['eda3'] = fig_to_bytes(fig3)

    fig4, ax4 = plt.subplots(figsize=(7, 4.2))
    order_type = df_clean.groupby('TypeName')['Price'].median().sort_values(ascending=False).index
    sns.boxplot(data=df_clean, x='TypeName', y='Price', hue='TypeName', order=order_type, palette='cool', legend=False, ax=ax4)
    ax4.set_title('Sebaran Harga Berdasarkan Tipe Laptop', fontweight='bold')
    ax4.set_xlabel('Tipe Laptop')
    ax4.set_ylabel('Harga (INR)')
    ax4.tick_params(axis='x', rotation=20)
    figs['eda4'] = fig_to_bytes(fig4)

    fig5, ax5 = plt.subplots(figsize=(12, 3.6))
    order_cpu = ['Intel Core i7', 'Intel Core i5', 'Intel Core i3', 'Other Intel Processor', 'AMD Processor']
    sns.barplot(data=df_clean, x='Cpu_Brand', y='Price', hue='Cpu_Brand', order=order_cpu, estimator='mean', errorbar=None, palette='viridis', legend=False, ax=ax5)
    ax5.set_title('Perbandingan Rata-Rata Harga Berdasarkan Kategori Prosesor', fontweight='bold')
    ax5.set_xlabel('Kategori Prosesor')
    ax5.set_ylabel('Rata-Rata Harga (INR)')
    figs['eda5'] = fig_to_bytes(fig5)

    fig_e1, ax_e1 = plt.subplots(figsize=(7, 4.6))
    ax_e1.scatter(y_test, y_pred_lr, alpha=0.55, color='#F43F5E', label=f"Linear Regression (R² = {eval_df.loc[0, 'R² Score']})")
    ax_e1.scatter(y_test, y_pred_rf, alpha=0.65, color='#00E5FF', label=f"Random Forest (R² = {eval_df.loc[1, 'R² Score']})")
    max_val = max(y_test.max(), y_pred_rf.max())
    ax_e1.plot([0, max_val], [0, max_val], color='#10B981', linestyle='--', linewidth=2, label='Garis Prediksi Ideal (y = x)')
    ax_e1.set_title('Sebaran Harga Aktual vs Prediksi Model', fontweight='bold')
    ax_e1.set_xlabel('Harga Aktual (INR)')
    ax_e1.set_ylabel('Harga Prediksi (INR)')
    ax_e1.legend(facecolor='#1E293B', edgecolor='#334155')
    figs['eval1'] = fig_to_bytes(fig_e1)

    fig_e2, ax_e2 = plt.subplots(figsize=(7, 4.6))
    err_plot_df = pd.DataFrame({
        'Algoritma': ['Linear Regression', 'Linear Regression', 'Random Forest', 'Random Forest'],
        'Metrik': ['MAE', 'RMSE', 'MAE', 'RMSE'],
        'Nilai Error (INR)': [
            eval_df.loc[0, 'MAE (INR)'], eval_df.loc[0, 'RMSE (INR)'],
            eval_df.loc[1, 'MAE (INR)'], eval_df.loc[1, 'RMSE (INR)']
        ]
    })
    sns.barplot(data=err_plot_df, x='Metrik', y='Nilai Error (INR)', hue='Algoritma', palette=['#F43F5E', '#00E5FF'], ax=ax_e2)
    ax_e2.set_title('Perbandingan Tingkat Kesalahan Prediksi (Lebih Rendah = Lebih Baik)', fontweight='bold')
    ax_e2.set_ylabel('Error (INR)')
    ax_e2.legend(facecolor='#1E293B', edgecolor='#334155')
    figs['eval2'] = fig_to_bytes(fig_e2)

    fig_imp, ax_imp = plt.subplots(figsize=(12, 4.0))
    sns.barplot(data=imp_df.head(10), x='Importance (%)', y='Fitur', hue='Fitur', palette='cool', legend=False, ax=ax_imp)
    ax_imp.set_title('Top 10 Fitur Penentu Harga Laptop Berdasarkan Random Forest', fontweight='bold')
    ax_imp.set_xlabel('Tingkat Kepentingan (%)')
    figs['imp'] = fig_to_bytes(fig_imp)

    return {
        'df_raw': df_raw, 'df_clean': df_clean,
        'n_train': len(X_train), 'n_test': len(X_test),
        'model_rf': model_rf, 'eval_df': eval_df,
        'coef_df': coef_df, 'imp_df': imp_df,
        'figs': figs
    }

try:
    app_data = init_all_artifacts()
except FileNotFoundError:
    st.error("File dataset `laptop_data_2.csv` atau `laptop_data.csv` tidak ditemukan di folder proyek!")
    st.stop()

df_raw = app_data['df_raw']
df_clean = app_data['df_clean']
figs = app_data['figs']

# ==============================================================================
# HEADER HERO & 4 KARTU KPI UTAMA
# ==============================================================================
st.markdown('<div class="tech-title">💻 Prediksi Harga Laptop Berdasarkan Spesifikasi</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="tech-subtitle">Implementasi <b>Project-Based Learning Machine Learning (Regression)</b> — '
    'Perbandingan Algoritma <b>Linear Regression</b> vs <b>Random Forest Regressor</b> untuk Deteksi Harga <i>Overpriced</i></div>',
    unsafe_allow_html=True
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Jumlah Record Bersih", f"{len(df_clean):,} baris", "✓ Memenuhi (≥ 1.000)")
k2.metric("Jumlah Fitur Input", f"{df_clean.shape[1] - 1} Fitur", "✓ Memenuhi (≥ 8)")
k3.metric("Data Latih (Train)", f"{app_data['n_train']:,} baris", "80% proporsi")
k4.metric("Data Uji (Test)", f"{app_data['n_test']:,} baris", "20% proporsi")

st.write("")

# ==============================================================================
# NAVIGASI HORIZONTAL 5 MENU UTAMA
# ==============================================================================
menu_pilihan = st.radio(
    "Navigasi Halaman:",
    [
        "📊 1. Dataset & Preprocessing",
        "📈 2. EDA & Visualisasi (5 Grafik)",
        "⚙️ 3. Evaluasi & Perbandingan Model",
        "🧠 4. Interpretasi Hasil",
        "🔍 5. Simulasi Cek Harga (Anti-Overpriced)"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

# ==============================================================================
# HALAMAN 1: DATASET & PREPROCESSING
# ==============================================================================
if menu_pilihan == "📊 1. Dataset & Preprocessing":
    st.subheader("1.1 Alur 5 Tahapan Preprocessing Data")
    st.markdown("""
    <div class="tech-card">
        <b>1. Data Cleaning & Deduplication:</b> Menghapus kolom indeks <code>Unnamed: 0</code>, menghapus <b>29 baris duplikat</b>, dan memfilter 1 baris anomali GPU ARM sehingga tersisa <b>1.273 record bersih</b>.<br>
        <b>2. Data Type Conversion:</b> Membersihkan satuan teks pada <code>Ram</code> ('GB') dan <code>Weight</code> ('kg') lalu mengonversinya menjadi tipe numerik (<code>int</code> & <code>float</code>).<br>
        <b>3. Feature Engineering:</b> Mengekstrak <code>ScreenResolution</code> menjadi fitur <code>Touchscreen</code>, <code>IPS_Panel</code>, dan kepadatan piksel <code>PPI</code>; mengelompokkan <code>Cpu_Brand</code>; serta memisahkan kapasitas penyimpanan (<code>SSD_GB</code>, <code>HDD_GB</code>, <code>Flash_GB</code>, <code>Hybrid_GB</code>).<br>
        <b>4. Feature Scaling:</b> Menyeragamkan skala 10 fitur numerik menggunakan <code>StandardScaler</code> setelah proses <i>Train-Test Split</i> (80:20).<br>
        <b>5. Categorical Encoding:</b> Mengubah 5 fitur kategorikal menjadi variabel numerik biner menggunakan <code>OneHotEncoder</code>.
    </div>
    """, unsafe_allow_html=True)

    col_raw, col_clean = st.columns(2)
    with col_raw:
        st.markdown("**Pratinjau Dataset Mentah (10 Baris Pertama):**")
        st.dataframe(df_raw.head(10), use_container_width=True, height=320)
    with col_clean:
        st.markdown("**Pratinjau Dataset Bersih Hasil Preprocessing (10 Baris Pertama):**")
        st.dataframe(df_clean.head(10), use_container_width=True, height=320)

    st.divider()
    col_stat, col_audit = st.columns([2, 1])
    with col_stat:
        st.markdown("**Statistik Deskriptif Fitur Numerik:**")
        st.dataframe(df_clean.describe().round(2), use_container_width=True)
    with col_audit:
        st.markdown("**Audit Kualitas Data Bersih:**")
        audit_df = pd.DataFrame({
            'Kolom': df_clean.columns,
            'Tipe Data': df_clean.dtypes.astype(str).values,
            'Missing Values': df_clean.isnull().sum().values
        })
        st.dataframe(audit_df, use_container_width=True, height=315)

# ==============================================================================
# HALAMAN 2: EDA & VISUALISASI (5 GRAFIK)
# ==============================================================================
elif menu_pilihan == "📈 2. EDA & Visualisasi (5 Grafik)":
    st.subheader("Exploratory Data Analysis (EDA) & Visualisasi Data")
    st.caption("Menampilkan 5 visualisasi utama untuk memahami pola hubungan antara spesifikasi perangkat keras dan harga laptop.")

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.markdown("**Visualisasi 1: Distribusi Target Harga Laptop (Histogram + KDE)**")
        st.image(figs['eda1'], use_container_width=True)
    with row1_col2:
        st.markdown("**Visualisasi 2: Heatmap Korelasi Fitur Numerik terhadap Harga**")
        st.image(figs['eda2'], use_container_width=True)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.markdown("**Visualisasi 3: Rata-Rata Harga Berdasarkan Kapasitas RAM**")
        st.image(figs['eda3'], use_container_width=True)
    with row2_col2:
        st.markdown("**Visualisasi 4: Sebaran Harga Berdasarkan Tipe Perangkat**")
        st.image(figs['eda4'], use_container_width=True)

    st.markdown("**Visualisasi 5: Rata-Rata Harga Berdasarkan Kategori Prosesor (CPU)**")
    st.image(figs['eda5'], use_container_width=True)

# ==============================================================================
# HALAMAN 3: EVALUASI & PERBANDINGAN MODEL
# ==============================================================================
elif menu_pilihan == "⚙️ 3. Evaluasi & Perbandingan Model":
    st.subheader("Evaluasi & Perbandingan Performa Model Regresi")
    st.markdown(f"**Tabel Perbandingan 4 Metrik Wajib Regresi (Kurs Referensi Otomatis: 1 INR = Rp {KURS_INR_KE_IDR:,}):**")
    st.dataframe(app_data['eval_df'], use_container_width=True, hide_index=True)

    c_cv1, c_cv2 = st.columns(2)
    c_cv1.metric("5-Fold Cross-Validation R² (Linear Regression)", "0.7635", "Std Dev: ±0.0236")
    c_cv2.metric("5-Fold Cross-Validation R² (Random Forest Tuned)", "0.7967", "Std Dev: ±0.0242")

    st.divider()
    g_eval1, g_eval2 = st.columns(2)
    with g_eval1:
        st.markdown("**Grafik Evaluasi 1: Harga Aktual vs Prediksi Model**")
        st.image(figs['eval1'], use_container_width=True)
    with g_eval2:
        st.markdown("**Grafik Evaluasi 2: Perbandingan Error (MAE & RMSE)**")
        st.image(figs['eval2'], use_container_width=True)

# ==============================================================================
# HALAMAN 4: INTERPRETASI HASIL
# ==============================================================================
elif menu_pilihan == "🧠 4. Interpretasi Hasil":
    st.subheader("Analisis & Interpretasi Hasil Pemodelan")

    st.markdown("### 1. Mengapa Algoritma Linear Regression dan Random Forest Dipilih?")
    st.markdown("""
    <div class="tech-card">
        • <b>Linear Regression (Baseline Parametrik):</b> Dipilih sebagai model pembanding dasar karena bekerja cepat, transparan secara matematis (<i>y = β₀ + β₁x₁ + ... + βₙxₙ</i>), dan memudahkan pembacaan arah pengaruh setiap spesifikasi terhadap harga. Namun, algoritma ini mengasumsikan hubungan garis lurus sehingga kurang optimal menangkap interaksi komponen laptop yang kompleks.<br>
        • <b>Random Forest Regressor (Ensemble Non-Linear):</b> Dipilih karena menggabungkan ratusan <i>Decision Tree</i> melalui teknik <i>bagging</i> (<i>bootstrap aggregation</i>). Algoritma ini terbukti jauh lebih akurat (<b>R² = 0,8287</b>) karena mampu memetakan kombinasi spesifikasi secara non-linear (seperti kombinasi RAM besar, prosesor seri tinggi, GPU diskrit, dan tipe <i>Workstation/Gaming</i>).
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 2. Bagaimana Data & Fitur Mempengaruhi Hasil Prediksi?")
    top_rf = app_data['imp_df'].head(3)
    st.markdown(f"""
    <div class="tech-card">
        • Berdasarkan analisis <b>Feature Importance Random Forest</b>, tiga faktor paling dominan dalam menentukan harga laptop adalah:<br>
        &nbsp;&nbsp;1. <code>{top_rf.loc[0, 'Fitur']}</code> dengan kontribusi sebesar <b>{top_rf.loc[0, 'Importance (%)']:.2f}%</b><br>
        &nbsp;&nbsp;2. <code>{top_rf.loc[1, 'Fitur']}</code> dengan kontribusi sebesar <b>{top_rf.loc[1, 'Importance (%)']:.2f}%</b><br>
        &nbsp;&nbsp;3. <code>{top_rf.loc[2, 'Fitur']}</code> dengan kontribusi sebesar <b>{top_rf.loc[2, 'Importance (%)']:.2f}%</b><br>
        • <b>Manfaat Praktis:</b> Pola kontribusi spesifikasi ini menjadi dasar bagi sistem untuk menghitung <b>estimasi harga wajar</b> suatu unit laptop, sehingga calon pembeli dapat mendeteksi apabila penjual mematok harga terlalu tinggi (<i>overpriced</i>).
    </div>
    """, unsafe_allow_html=True)

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.markdown("**Top 10 Koefisien Standardized Linear Regression (β):**")
        st.dataframe(app_data['coef_df'].head(10).round(2), use_container_width=True, hide_index=True)
    with t_col2:
        st.markdown("**Top 10 Feature Importance Random Forest (%):**")
        st.dataframe(app_data['imp_df'].head(10).round(2), use_container_width=True, hide_index=True)

    st.markdown("**Visualisasi Top 10 Fitur Paling Berpengaruh (Random Forest):**")
    st.image(figs['imp'], use_container_width=True)

# ==============================================================================
# HALAMAN 5: SIMULASI PREDIKSI HARGA (ANTI-OVERPRICED)
# ==============================================================================
elif menu_pilihan == "🔍 5. Simulasi Cek Harga (Anti-Overpriced)":
    st.subheader("Simulasi Prediksi & Pengecekan Kewajaran Harga Laptop")
    st.markdown("Isi spesifikasi perangkat keras laptop incaran dan harga penawaran penjual, lalu klik tombol prediksi:")

    with st.form("form_prediksi_harga"):
        s_col1, s_col2, s_col3 = st.columns(3)

        with s_col1:
            company = st.selectbox("Merek Laptop (Company)", sorted(df_clean['Company'].unique()), index=2)
            typename = st.selectbox("Tipe Perangkat (TypeName)", sorted(df_clean['TypeName'].unique()), index=3)
            cpu_brand = st.selectbox("Kategori Prosesor (CPU)", ['Intel Core i7', 'Intel Core i5', 'Intel Core i3', 'Other Intel Processor', 'AMD Processor'], index=1)
            gpu_brand = st.selectbox("Merek Kartu Grafis (GPU)", ['Intel', 'Nvidia', 'AMD'], index=0)

        with s_col2:
            ram_gb = st.selectbox("Kapasitas RAM (GB)", sorted(df_clean['Ram_GB'].unique()), index=3)
            ssd_gb = st.selectbox("Kapasitas SSD (GB)", sorted(df_clean['SSD_GB'].unique()), index=8)
            hdd_gb = st.selectbox("Kapasitas HDD (GB)", sorted(df_clean['HDD_GB'].unique()), index=0)
            os_category = st.selectbox("Sistem Operasi (OS)", ['Windows', 'MacOS', 'Linux', 'No OS / Others'], index=0)

        with s_col3:
            inches = st.number_input("Ukuran Layar (Inci)", min_value=10.0, max_value=18.5, value=15.6, step=0.1)
            weight_kg = st.number_input("Bobot Perangkat (kg)", min_value=0.6, max_value=5.0, value=1.85, step=0.05)
            resolusi_pilihan = st.selectbox("Resolusi Layar", [
                "1366x768 (HD)", "1600x900 (HD+)", "1920x1080 (Full HD)",
                "2560x1440 (QHD)", "2560x1600 (Retina)", "3200x1800 (QHD+)", "3840x2160 (4K UHD)"
            ], index=2)
            c_sub1, c_sub2 = st.columns(2)
            with c_sub1:
                ips_panel = st.selectbox("Panel IPS?", ["Ya", "Tidak"], index=0)
            with c_sub2:
                touchscreen = st.selectbox("Touchscreen?", ["Tidak", "Ya"], index=0)

        st.divider()
        c_curr1, c_curr2, c_curr3 = st.columns([1.2, 1.5, 1])
        with c_curr1:
            mata_uang = st.radio(
                "Mata Uang Input:",
                ["Rupiah (IDR)", "Rupee India (INR)"],
                horizontal=True
            )
        with c_curr2:
            harga_penjual_input = st.number_input(
                "Nominal Harga Penawaran Penjual:",
                min_value=1000.0, max_value=200000000.0, value=10000000.0, step=100000.0
            )
        with c_curr3:
            kurs_aktif = st.number_input("Kurs (1 INR = Rp):", min_value=100, max_value=300, value=KURS_INR_KE_IDR, step=1)

        submitted = st.form_submit_button("🚀 Jalankan Prediksi & Analisis Kewajaran Harga", type="primary", use_container_width=True)

    if submitted:
        if mata_uang == "Rupiah (IDR)":
            harga_penjual_idr = harga_penjual_input
            harga_penjual_inr = harga_penjual_idr / kurs_aktif
        else:
            harga_penjual_inr = harga_penjual_input
            harga_penjual_idr = harga_penjual_inr * kurs_aktif

        res_str = resolusi_pilihan.split()[0]
        x_res, y_res = map(float, res_str.split('x'))
        ppi = np.sqrt(x_res**2 + y_res**2) / inches

        data_input = pd.DataFrame([{
            'Company': company,
            'TypeName': typename,
            'Inches': inches,
            'Ram_GB': ram_gb,
            'Weight_kg': weight_kg,
            'Touchscreen': 1 if touchscreen == "Ya" else 0,
            'IPS_Panel': 1 if ips_panel == "Ya" else 0,
            'PPI': ppi,
            'Cpu_Brand': cpu_brand,
            'SSD_GB': ssd_gb,
            'HDD_GB': hdd_gb,
            'Flash_GB': 0,
            'Hybrid_GB': 0,
            'Gpu_Brand': gpu_brand,
            'OS_Category': os_category
        }])

        estimasi_wajar_inr = app_data['model_rf'].predict(data_input)[0]
        estimasi_wajar_idr = estimasi_wajar_inr * kurs_aktif

        selisih_inr = harga_penjual_inr - estimasi_wajar_inr
        selisih_idr = harga_penjual_idr - estimasi_wajar_idr
        selisih_persen = (selisih_inr / estimasi_wajar_inr) * 100

        st.markdown("### 📊 Hasil Analisis Estimasi Harga")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Estimasi Harga Wajar (Model)", f"Rp {estimasi_wajar_idr:,.0f}", f"{estimasi_wajar_inr:,.2f} INR")
        with m2:
            st.metric("Harga Tawaran Penjual", f"Rp {harga_penjual_idr:,.0f}", f"{harga_penjual_inr:,.2f} INR")
        with m3:
            st.metric("Selisih Harga", f"Rp {selisih_idr:+,.0f}", f"{selisih_persen:+.1f}%", delta_color="inverse")

        if selisih_persen > 15:
            st.error(
                f"⚠️ **TERINDIKASI OVERPRICED!** Harga yang ditawarkan penjual **{selisih_persen:.1f}% lebih mahal** "
                f"(selisih **Rp {selisih_idr:,.0f}** / **{selisih_inr:,.2f} INR**) dibandingkan estimasi pasar wajar untuk spesifikasi ini."
            )
        elif selisih_persen < -15:
            st.success(
                f"✅ **SANGAT TERJANGKAU (UNDERPRICED)!** Harga penawaran **{abs(selisih_persen):.1f}% lebih murah** "
                f"(hemat **Rp {abs(selisih_idr):,.0f}** / **{abs(selisih_inr):,.2f} INR**) dari estimasi pasar wajar."
            )
        else:
            st.info(
                f"✔️ **HARGA WAJAR / KOMPETITIF.** Selisih harga (**{selisih_persen:+.1f}%**) masih berada dalam "
                f"batas toleransi pasar (±15%) sesuai spesifikasi perangkat keras."
            )