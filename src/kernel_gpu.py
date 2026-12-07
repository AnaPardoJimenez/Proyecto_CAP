import ctypes
import os
import config

# Mapeo de los codigos de salida
STATUS_LABELS = {
    0: "OK",
    1: "SEU_INVALID_COUNT",
    2: "SEU_BORDERLINE",
    3: "SEFI_RESET",
    -1: "ERROR",
    -2: "ERROR_LECTURA",
    -3: "ERROR_ESCRITURA",
    -4: "ERROR_CUDA",
}

# Mapeo de los campos de la estructura del resultado de procesar las imágenes
class ResultadoGPU(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("num_chunks", ctypes.c_int),
        ("total_pixels", ctypes.c_ulonglong),
        ("calima_pixels", ctypes.c_ulonglong),
        ("p_calima", ctypes.c_double),
        ("seleccionada", ctypes.c_int),
        ("t_h2d_ms", ctypes.c_double),
        ("t_kernel_ms", ctypes.c_double),
        ("t_d2h_ms", ctypes.c_double),
        ("status", ctypes.c_int),
    ]

# Clase para el procesamiento en gpu
class ProcesadorCalimaGPU:

    # Compruebas librerias y declara los datos de entrada para procesar las imagenes
    def __init__(self, so_path=None):
        if so_path is None:
            so_path = os.path.join(config.SRC_DIR, "libcalima_gpu.so")
        if not os.path.exists(so_path):
            raise FileNotFoundError(
                f"No se encuentra {so_path}. Compila antes src/calima_gpu.cu con nvcc."
            )

        self.lib = ctypes.CDLL(so_path)

        self.lib.gpu_init.argtypes = []
        self.lib.gpu_init.restype = ctypes.c_int

        self.lib.gpu_cleanup.argtypes = []
        self.lib.gpu_cleanup.restype = None

        self.lib.gpu_reset_sefi.argtypes = []
        self.lib.gpu_reset_sefi.restype = ctypes.c_int

        self.lib.gpu_procesar_imagen.argtypes = [
            ctypes.c_char_p,  # input_path
            ctypes.c_char_p,  # output_path
            ctypes.c_double,  # p_umbral
            ctypes.c_int,     # jpeg_quality
            ctypes.c_int,     # block_size
            ctypes.c_int,     # grid_size
            ctypes.c_int,     # inject_seu
            ctypes.c_int,     # simulate_sefi
            ctypes.c_double,  # timeout_ms
        ]
        self.lib.gpu_procesar_imagen.restype = ResultadoGPU

        # Llama a gpu_init para reservar los bytes de memoria en la GPU de las imagenes y el contador
        if self.lib.gpu_init() != 0:
            raise RuntimeError("Fallo al reservar los 120 MB estáticos en VRAM.")

    def procesar_imagen(self, nombre_img, input_path, clase="desconocida", p_umbral=config.P_UMBRAL_DEFAULT, 
                        block_size=128, grid_size=96, prefijo_salida="gpu", inject_seu=0, simulate_sefi=0, timeout_ms=500.0):
        """
        Procesa una imagen
        - nombre_img: Imagen a procesar                         - input_path: ruta de la imagen 
        - clase: Indica si la imagen presenta o no calima       - p_umbral: Umbral de calima para aceptar una imagen
        - block_size: Hilos por bloque en CUDA                  - grid_size: Bloque que se lanzan en CUDA
        - prefijo_salida: Para identificar el entorno de la salida
        - inject_sue: Indica si se deben simular eventos SEU (modificacion de bits por radiacion) 
        - simulate_sefi: Indica si se deben simular evento SEFI (cuelgues del kernel CUDA)
        - timeout_ms: Timeout en el que el host espera a que termine el kernel 
        """

        # Se genera la ruta de salida
        os.makedirs(config.RESULTADOS_DIR, exist_ok=True)
        output_path = os.path.join(config.RESULTADOS_DIR, f"{prefijo_salida}_{nombre_img}")

        bytes_entrada = os.path.getsize(input_path)

        # Se procesa la imagen
        res = self.lib.gpu_procesar_imagen(input_path.encode("utf-8"), output_path.encode("utf-8"), float(p_umbral), 
                                           int(config.JPEG_QUALITY), int(block_size), int(grid_size), int(inject_seu), 
                                           int(simulate_sefi), float(timeout_ms))

        # Se comprueba los bytes de salida, solo si la imagen se selecciona
        bytes_salida = 0
        if res.seleccionada == 1:
            bytes_salida = os.path.getsize(output_path)

        # Se calcula el tiempo de ejecucion del kernel teniendo en cuenta el ancho de banda interno de la GPU a bordo
        t_kernel_orin_ms = res.t_kernel_ms * config.ALPHA_BW_GPU

        return {
            "imagen": nombre_img,
            "clase": clase,
            "etiqueta_real": clase,
            "ancho": res.width,
            "alto": res.height,
            "chunks_60mb": res.num_chunks,
            "pixeles_totales": res.total_pixels,
            "pixeles_calima": res.calima_pixels,
            "p_calima": round(res.p_calima, 4),
            "p_umbral": p_umbral,
            "seleccionada": bool(res.seleccionada),
            "bytes_original": bytes_entrada,
            "bytes_procesada": bytes_salida,
            "block_size": block_size,
            "grid_size": grid_size,
            "t_h2d_ms": round(res.t_h2d_ms, 4),
            "t_kernel_t4_ms": round(res.t_kernel_ms, 4),
            "t_kernel_orin_ms": round(t_kernel_orin_ms, 4),
            "t_d2h_ms": round(res.t_d2h_ms, 4),
            "status_code": res.status,
            "status": STATUS_LABELS.get(res.status, "UNKNOWN"),
        }

    def procesar_dataset(self, block_size, grid_size, p_umbral=config.P_UMBRAL_DEFAULT, prefijo_salida=None,
                         timeout_ms=500.0):
        """
        Procesa una imagen
        - block_size: Hilos por bloque en CUDA                  - grid_size: Bloque que se lanzan en CUDA
        - p_umbral: Umbral de calima para aceptar una imagen    - prefijo_salida: Para identificar el entorno de la salida
        """
        if prefijo_salida is None:
            prefijo_salida = f"gpu_{block_size}x{grid_size}"

        resultados = []
        cola_segunda_oportunidad = []

        # Se procesan todas las imágenes
        for nombre, ruta, etiqueta in config.DATASET_IMAGENES:
            fila = self.procesar_imagen(nombre_img=nombre, input_path=ruta, clase=etiqueta, p_umbral=p_umbral, 
                                        block_size=block_size, grid_size=grid_size, prefijo_salida=prefijo_salida,
                                        timeout_ms=timeout_ms)
            # Si la imagen se ha detectado con problemas SEU (N<nº pixel calima o decision muy justa), se pasa a la siguiente cola
            if fila["status_code"] in (1, 2):
                cola_segunda_oportunidad.append((nombre, ruta, etiqueta))
            else:
                resultados.append(fila)

        # Ejecucion de la segunda cola (Se elimina la inyeccion de eventos SEU)
        for nombre, ruta, etiqueta in cola_segunda_oportunidad:
            fila_reproc = self.procesar_imagen(nombre_img=nombre, input_path=ruta, clase=etiqueta, p_umbral=p_umbral, 
                                               block_size=block_size, grid_size=grid_size, prefijo_salida=prefijo_salida, inject_seu=0,
                                               timeout_ms=timeout_ms)
            if fila_reproc["status_code"] == 0:
                fila_reproc["status"] = "REPROCESADA_SEU_OK"
            resultados.append(fila_reproc)

        return resultados

    # Llamar a la limpieza de la GPU
    def cerrar(self):
        self.lib.gpu_cleanup()
