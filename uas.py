import os
import re
import warnings
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore', category=UserWarning)

# Konstanta kurs referensi hanya untuk tampilan konversi output (model tetap dilatih dalam INR)
KURS_INR_KE_IDR = 185

# ==============================================================================
# BAGIAN 1: PENGUMPULAN DATA (LOAD DATASET)
# ==============================================================================
file_path = 'laptop_data_2.csv' if os.path.exists('laptop_data_2.csv') else 'laptop_data.csv'
df = pd.read_csv(file_path)
print(f"Dataset berhasil dimuat ({file_path}) | Ukuran awal: {df.shape}")

# ==============================================================================
# BAGIAN 2: PREPROCESSING DATA (5 TAHAPAN)
# ==============================================================================
# Tahap 1: Data Cleaning (Hapus kolom indeks 'Unnamed: 0' dan baris duplikat)
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

# Tahap 2: Konversi Tipe Data Numerik (Ram & Weight)
df['Ram_GB'] = df['Ram'].str.replace('GB', '', regex=False).astype(int)
df['Weight_kg'] = df['Weight'].str.replace('kg', '', regex=False).astype(float)

# Tahap 3: Feature Engineering (Ekstraksi Spesifikasi Teknis)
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
df_clean.to_csv('laptop_data_bersih.csv', index=False)
print(f"Ukuran dataset bersih: {df_clean.shape} | Missing value: {df_clean.isnull().sum().sum()}")

# ==============================================================================
# BAGIAN 3: EXPLORATORY DATA ANALYSIS (5 VISUALISASI)
# ==============================================================================
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

sns.histplot(df_clean['Price'], kde=True, bins=30, color='steelblue', ax=axes[0, 0])
axes[0, 0].axvline(df_clean['Price'].mean(), color='red', linestyle='--', label=f"Mean: {df_clean['Price'].mean():,.0f}")
axes[0, 0].axvline(df_clean['Price'].median(), color='green', linestyle='-', label=f"Median: {df_clean['Price'].median():,.0f}")
axes[0, 0].set_title('1. Distribusi Harga Laptop (Price)', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Harga (INR)')
axes[0, 0].set_ylabel('Frekuensi')
axes[0, 0].legend()

sns.barplot(data=df_clean, x='Ram_GB', y='Price', hue='Ram_GB', estimator='mean', errorbar=None, palette='viridis', legend=False, ax=axes[0, 1])
axes[0, 1].set_title('2. Rata-Rata Harga Laptop Berdasarkan Kapasitas RAM', fontsize=13, fontweight='bold')
axes[0, 1].set_xlabel('Kapasitas RAM (GB)')
axes[0, 1].set_ylabel('Rata-Rata Harga (INR)')

order_type = df_clean.groupby('TypeName')['Price'].median().sort_values(ascending=False).index
sns.boxplot(data=df_clean, x='TypeName', y='Price', hue='TypeName', order=order_type, palette='Set2', legend=False, ax=axes[1, 0])
axes[1, 0].set_title('3. Sebaran Harga Berdasarkan Tipe Laptop', fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Tipe Laptop')
axes[1, 0].set_ylabel('Harga (INR)')
axes[1, 0].tick_params(axis='x', rotation=25)

order_cpu = ['Intel Core i7', 'Intel Core i5', 'Intel Core i3', 'Other Intel Processor', 'AMD Processor']
sns.barplot(data=df_clean, x='Cpu_Brand', y='Price', hue='Cpu_Brand', order=order_cpu, estimator='mean', errorbar=None, palette='magma', legend=False, ax=axes[1, 1])
axes[1, 1].set_title('4. Rata-Rata Harga Berdasarkan Kategori Prosesor', fontsize=13, fontweight='bold')
axes[1, 1].set_xlabel('Kategori Prosesor')
axes[1, 1].set_ylabel('Rata-Rata Harga (INR)')
axes[1, 1].tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.savefig('visualisasi_eda_1_4.png', dpi=150)
plt.show()

plt.figure(figsize=(10, 8))
num_corr_cols = ['Price', 'Ram_GB', 'SSD_GB', 'PPI', 'IPS_Panel', 'Weight_kg', 'Touchscreen', 'Inches', 'HDD_GB']
sns.heatmap(df_clean[num_corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)
plt.title('5. Heatmap Korelasi Fitur Numerik terhadap Harga Laptop', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('visualisasi_eda_5_heatmap.png', dpi=150)
plt.show()

# ==============================================================================
# BAGIAN 4: SPLIT DATA, ENCODING, SCALING & IMPLEMENTASI ALGORITMA
# ==============================================================================
X = df_clean.drop(columns=['Price'])
y = df_clean['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nData Latih: {X_train.shape[0]} baris | Data Uji: {X_test.shape[0]} baris")

cat_cols = ['Company', 'TypeName', 'Cpu_Brand', 'Gpu_Brand', 'OS_Category']
num_cols = ['Inches', 'Ram_GB', 'Weight_kg', 'Touchscreen', 'IPS_Panel', 'PPI', 'SSD_GB', 'HDD_GB', 'Flash_GB', 'Hybrid_GB']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
    ]
)

# Algoritma 1: Linear Regression (Baseline)
model_lr = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])
model_lr.fit(X_train, y_train)
y_pred_lr = model_lr.predict(X_test)

# Algoritma 2: Random Forest Regressor (Baseline)
model_rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
])
model_rf.fit(X_train, y_train)
y_pred_rf = model_rf.predict(X_test)

# ==============================================================================
# BAGIAN 5: PENGEMBANGAN MODEL (5-FOLD CROSS-VALIDATION & HYPERPARAMETER TUNING)
# ==============================================================================
cv_lr = cross_val_score(model_lr, X_train, y_train, cv=5, scoring='r2')
cv_rf = cross_val_score(model_rf, X_train, y_train, cv=5, scoring='r2')

print("\n=== HASIL 5-FOLD CROSS-VALIDATION (R2 SCORE) ===")
print(f"Linear Regression       : {cv_lr.mean():.4f} (+/- {cv_lr.std():.4f})")
print(f"Random Forest Regressor : {cv_rf.mean():.4f} (+/- {cv_rf.std():.4f})")

print("\nMenjalankan Hyperparameter Tuning (GridSearchCV) pada Random Forest...")
param_grid = {
    'regressor__n_estimators': [100, 200, 300],
    'regressor__max_depth': [None, 15, 25],
    'regressor__max_features': ['sqrt', 1.0]
}
grid_search = GridSearchCV(model_rf, param_grid=param_grid, cv=5, scoring='r2')
grid_search.fit(X_train, y_train)

model_rf_tuned = grid_search.best_estimator_
y_pred_rf_tuned = model_rf_tuned.predict(X_test)
print("Parameter Terbaik:", grid_search.best_params_)

# ==============================================================================
# BAGIAN 6: EVALUASI METRIK (INR & KONVERSI IDR), VISUALISASI & SIMPAN MODEL
# ==============================================================================
def hitung_metrik(nama_model, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {
        'Algoritma': nama_model,
        'MAE (INR)': round(mae, 2),
        'MAE (Est. IDR)': f"Rp {mae * KURS_INR_KE_IDR:,.0f}",
        'MSE (INR²)': round(mse, 2),
        'RMSE (INR)': round(rmse, 2),
        'RMSE (Est. IDR)': f"Rp {rmse * KURS_INR_KE_IDR:,.0f}",
        'R2_Score': round(r2, 4)
    }

tabel_evaluasi = pd.DataFrame([
    hitung_metrik('Linear Regression', y_test, y_pred_lr),
    hitung_metrik('Random Forest (Baseline)', y_test, y_pred_rf),
    hitung_metrik('Random Forest (Tuned)', y_test, y_pred_rf_tuned)
])

print(f"\n=== TABEL PERBANDINGAN EVALUASI MODEL (Kurs Referensi: 1 INR = Rp {KURS_INR_KE_IDR}) ===")
print(tabel_evaluasi.to_string(index=False))

# Simpan model terbaik ke file .joblib
joblib.dump(model_rf_tuned, 'model_laptop_rf.joblib')
print("\nModel terbaik berhasil disimpan ke 'model_laptop_rf.joblib'")

# Simulasi prediksi pada 1 data uji (menampilkan INR dan IDR)
contoh_laptop = X_test.iloc[[0]]
aktual_inr = y_test.iloc[0]
prediksi_inr = model_rf_tuned.predict(contoh_laptop)[0]
print("\n=== CONTOH HASIL PREDIKSI DATA UJI (INDEX 0) ===")
print(f"Harga Aktual   : {aktual_inr:,.2f} INR  (≈ Rp {aktual_inr * KURS_INR_KE_IDR:,.0f})")
print(f"Harga Prediksi : {prediksi_inr:,.2f} INR  (≈ Rp {prediksi_inr * KURS_INR_KE_IDR:,.0f})")

# Visualisasi 6 & 7
ohe_features = model_rf_tuned.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_cols)
all_features = num_cols + list(ohe_features)
importances = model_rf_tuned.named_steps['regressor'].feature_importances_
feat_imp = pd.DataFrame({'Fitur': all_features, 'Importance': importances}).sort_values(by='Importance', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].scatter(y_test, y_pred_lr, alpha=0.5, color='coral', label=f"Linear Regression (R² = {tabel_evaluasi.loc[0, 'R2_Score']})")
axes[0].scatter(y_test, y_pred_rf_tuned, alpha=0.6, color='teal', label=f"Random Forest Tuned (R² = {tabel_evaluasi.loc[2, 'R2_Score']})")
max_val = max(y_test.max(), y_pred_rf_tuned.max())
axes[0].plot([0, max_val], [0, max_val], 'k--', lw=2, label='Prediksi Ideal (y = x)')
axes[0].set_title('6. Perbandingan Harga Aktual vs Prediksi Model', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Harga Aktual (INR)')
axes[0].set_ylabel('Harga Prediksi (INR)')
axes[0].legend()

top10 = feat_imp.head(10)
sns.barplot(data=top10, x='Importance', y='Fitur', hue='Fitur', palette='viridis', legend=False, ax=axes[1])
axes[1].set_title('7. Top 10 Fitur Paling Berpengaruh (Random Forest)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Tingkat Kepentingan (Importance)')
axes[1].set_ylabel('Fitur')

plt.tight_layout()
plt.savefig('visualisasi_evaluasi_6_7.png', dpi=150)
plt.show()