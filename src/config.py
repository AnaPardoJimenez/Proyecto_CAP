import os

# --- RUTAS DEL PROYECTO ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CALIMA_DIR = os.path.join(BASE_DIR, "data", "calima")
DATA_NORMAL_DIR = os.path.join(BASE_DIR, "data", "normal")
RESULTADOS_DIR = os.path.join(BASE_DIR, "resultados")
STB_DIR = os.path.join(BASE_DIR, "stb")
SRC_DIR = os.path.join(BASE_DIR, "src")

# Orden cronológico de captura (1.jpeg a 10.jpeg)
DATASET_IMAGENES = [
    ("1.jpeg", os.path.join(DATA_CALIMA_DIR, "1.jpeg"), "calima"),
    ("2.jpeg", os.path.join(DATA_CALIMA_DIR, "2.jpeg"), "calima"),
    ("3.jpeg", os.path.join(DATA_CALIMA_DIR, "3.jpeg"), "calima"),
    ("4.jpeg", os.path.join(DATA_NORMAL_DIR, "4.jpeg"), "normal"),
    ("5.jpeg", os.path.join(DATA_CALIMA_DIR, "5.jpeg"), "calima"),
    ("6.jpeg", os.path.join(DATA_NORMAL_DIR, "6.jpeg"), "normal"),
    ("7.jpeg", os.path.join(DATA_NORMAL_DIR, "7.jpeg"), "normal"),
    ("8.jpeg", os.path.join(DATA_NORMAL_DIR, "8.jpeg"), "normal"),
    ("9.jpeg", os.path.join(DATA_NORMAL_DIR, "9.jpeg"), "normal"),
    ("10.jpeg", os.path.join(DATA_CALIMA_DIR, "10.jpeg"), "calima"),
]

# --- CUOTA DE MEMORIA GPU (JETSON ORIN NANO) ---
MAX_CHUNK_BYTES = 60 * 1024 * 1024  # 60 MB (62.914.560 bytes, múltiplo de 3)
JPEG_QUALITY = 85

# Configuraciones de malla CUDA (blockSize, gridSize)
CONFIGS_CUDA = [
    {"nombre": "128x96_100occ", "block_size": 128, "grid_size": 96},
    {"nombre": "256x48_100occ", "block_size": 256, "grid_size": 48},
    {"nombre": "1024x8_66occ",  "block_size": 1024, "grid_size": 8},
]

# --- FACTORES DE ESCALADO ARQUITECTÓNICO (COLAB -> ORIN NANO) ---
ALPHA_BW_GPU = 4.41       # Escalado ancho de banda T4 (300 GB/s) -> Orin Nano (68 GB/s)
ALPHA_AHORRO_GPU = 2.00   # Penalización latencia modo 7W (306 MHz / 34 GB/s) frente a 15W
ALPHA_CPU = 1.65          # Escalado Xeon Colab (2.2 GHz) -> 1 core ARM Cortex-A78AE (1.5 GHz)
ALPHA_AHORRO_CPU = 2.06   # CPU en modo 7W (1.2 GHz)

# --- PARÁMETROS DE DETECCIÓN DE CALIMA ---
P_UMBRAL_DEFAULT = 2.0    # % mínimo de píxeles con calima para seleccionar imagen
UMBRALES_BARRIDO = [0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0]

# --- PARÁMETROS ORBITALES LEO (98 MIN) ---
ORBITA_DURACION_S = 98 * 60       # 5880 s
FASE_SOL_S = 65 * 60              # 3900 s
FASE_ECLIPSE_S = 33 * 60          # 1980 s
VENTANA_COMMS_S = 8 * 60          # 480 s de descarga por órbita
TASA_BAJADA_BYTES_S = 2_000_000   # 2 MB/s

# --- SUBMODELO ENERGÉTICO ---
E_BAT_MAX_J = 80.0 * 3600.0       # 80 Wh = 288.000 J
SOC_INICIAL = 0.45                # 45%
SOC_UMBRAL_AHORRO = 0.30          # <= 30% conmuta a 7W
SOC_UMBRAL_REPOSO = 0.15          # <= 15% pausa procesado (2W)
P_SOLAR_SOL_W = 24.0
P_SOLAR_ECLIPSE_W = 0.0
P_BASE_W = 6.0
P_HEATERS_ECLIPSE_W = 4.0
P_GPU_NOM_W = 15.0
P_GPU_AHORRO_W = 7.0
P_GPU_REPOSO_W = 2.0
P_CPU_NOM_W = 5.5
P_CPU_AHORRO_W = 3.0

# --- SUBMODELO TÉRMICO EN VACÍO ---
T_INICIAL_C = 25.0
T_CORTE_C = 75.0
T_REANUDACION_C = 65.0
C_TERMICA_J_K = 450.0
P_ENTORNO_SOL_W = 5.0
P_ENTORNO_ECLIPSE_W = 1.0
EMISIVIDAD = 0.85
SIGMA_SB = 5.670374419e-8
AREA_RADIADOR_M2 = 0.022
T_ESPACIO_K = 3.0