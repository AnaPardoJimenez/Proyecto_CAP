"""Referencia serie del filtro de calima en CPU."""

import ctypes
import os

import config


class ResultadoCPU(ctypes.Structure):
    _fields_ = [
        ("ancho", ctypes.c_int),
        ("alto", ctypes.c_int),
        ("pixeles_totales", ctypes.c_ulonglong),
        ("pixeles_calima", ctypes.c_ulonglong),
        ("porcentaje", ctypes.c_double),
        ("tiempo_ms", ctypes.c_double),
        ("seleccionada", ctypes.c_int),
    ]


class ProcesadorCalimaCPU:
    """Ejecuta el mismo filtro de píxeles que CUDA en un hilo de CPU."""

    def __init__(self, so_path=None):
        if so_path is None:
            so_path = os.path.join(config.SRC_DIR, "libcalima_cpu.so")
        self.lib = ctypes.CDLL(os.path.abspath(so_path))
        self.lib.cpu_procesar_imagen.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ResultadoCPU),
        ]
        self.lib.cpu_procesar_imagen.restype = ctypes.c_int

    def procesar_imagen(self, nombre_img, input_path, clase="desconocida",
                        p_umbral=config.P_UMBRAL_DEFAULT, prefijo_salida="cpu"):
        """Cronometra el filtro RGB y guarda el JPEG si supera el umbral."""
        os.makedirs(config.RESULTADOS_DIR, exist_ok=True)
        salida = os.path.join(config.RESULTADOS_DIR, f"{prefijo_salida}_{nombre_img}")

        bytes_original = os.path.getsize(input_path)
        res = ResultadoCPU()
        status = self.lib.cpu_procesar_imagen(
            os.fsencode(input_path), os.fsencode(salida), p_umbral,
            config.JPEG_QUALITY, ctypes.byref(res),
        )
        if status == -1:
            raise OSError(f"No se pudo decodificar {input_path}")
        if status == -2:
            raise MemoryError(f"No hay memoria suficiente para filtrar {input_path}")
        if status == -3:
            raise OSError(f"No se pudo guardar {salida}")

        return {
            "imagen": nombre_img,
            "clase": clase,
            "etiqueta_real": clase,
            "ancho": res.ancho,
            "alto": res.alto,
            "pixeles_totales": res.pixeles_totales,
            "pixeles_calima": res.pixeles_calima,
            "p_calima": round(res.porcentaje, 4),
            "p_umbral": p_umbral,
            "seleccionada": bool(res.seleccionada),
            "bytes_original": bytes_original,
            "bytes_procesada": os.path.getsize(salida) if res.seleccionada else 0,
            "t_cpu_ms": round(res.tiempo_ms, 4),
            "t_cpu_orin_ms": round(res.tiempo_ms * config.ALPHA_CPU, 4),
            "status_code": status,
            "status": "OK",
        }

    def procesar_dataset(self, p_umbral=config.P_UMBRAL_DEFAULT, prefijo_salida="cpu"):
        """Procesa el conjunto en el orden de captura definido en config."""
        return [
            self.procesar_imagen(nombre, ruta, clase, p_umbral, prefijo_salida)
            for nombre, ruta, clase in config.DATASET_IMAGENES
        ]
