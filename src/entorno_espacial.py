import pandas as pd
import config


class SimuladorEntornoEspacial:
    """
    Simulador orbital LEO (1 imagen por órbita):
    - Órbita de 98 min: 65 min en Sol (24 W) y 33 min en Eclipse (0 W + 4 W calefactores).
    - Batería de 80 Wh con gestión en 3 niveles: Nominal (>30%), Ahorro (<=30%) y Reposo (<=15%).
    - Ventana de comunicaciones de 8 min a 2.000.000 B/s por órbita.
    """

    # Inicializacion de los datos para el ciclo de baterias
    def __init__(self):
        self.soc_inicial = config.SOC_INICIAL
        self.temp_inicial_c = config.T_INICIAL_C
        self.sigma_eps_area = config.SIGMA_SB * config.EMISIVIDAD * config.AREA_RADIADOR_M2

    # Aumenta el intervalo de tiempo, modificando el balance electrico, el balance térmico y el balance de bateria
    def _paso_fisico(self, temp_c, e_bat_j, en_sol, p_payload_w, dt_s):
        if dt_s <= 0.0:
            return temp_c, e_bat_j

        # 1. Potencia eléctrica total consumida y generada
        p_heaters = 0.0 if en_sol else config.P_HEATERS_ECLIPSE_W
        p_consumo_w = config.P_BASE_W + p_heaters + p_payload_w
        p_solar_w = config.P_SOLAR_SOL_W if en_sol else config.P_SOLAR_ECLIPSE_W

        # 2. Evolución térmica radiativa en el vacío
        temp_k = temp_c + 273.15
        p_entorno_w = config.P_ENTORNO_SOL_W if en_sol else config.P_ENTORNO_ECLIPSE_W
        q_in_w = p_consumo_w + p_entorno_w
        q_rad_w = self.sigma_eps_area * (temp_k**4 - config.T_ESPACIO_K**4)

        dtemp_c = ((q_in_w - q_rad_w) / config.C_TERMICA_J_K) * dt_s
        nueva_temp_c = max(-40.0, temp_c + dtemp_c)

        # 3. Balance energético de batería (en Julios)
        nueva_e_bat_j = e_bat_j + (p_solar_w - p_consumo_w) * dt_s
        nueva_e_bat_j = max(0.0, min(config.E_BAT_MAX_J, nueva_e_bat_j))

        return nueva_temp_c, nueva_e_bat_j

    def simular_mision(self, df_resultados, arquitectura="gpu_a_bordo"):
        """
        Simula 10 órbitas LEO consecutivas (1 imagen capturada por órbita).
        Supone que ya se han procesado todas las imagenes y hace uso de los datos tomados allí para
        calcular los tiempos totales
        arquitectura: 'gpu_a_bordo' | 'cpu_a_bordo' | 'gpu_tierra'
        """

        # Se ordenan las imagenes según su orden de llegada
        orden_imagenes = [item[0] for item in config.DATASET_IMAGENES]
        df_ord = df_resultados.set_index("imagen").reindex(orden_imagenes).reset_index()

        # Se inicializan los valores iniciales del satélite ()
        e_bat_j = config.E_BAT_MAX_J * self.soc_inicial # Se comienza con batería al SOC_INICIAL% de la capacidad total
        temp_c = self.temp_inicial_c                    # Se comienza con T_INICIAL_C de temperatura
        corte_termico = False                           # Se desactiva la alarma del corte térmico

        # Se inicializan a 0 las variables que llevarán el contador del trabajo realizado en cada órbita
        registros = []
        bytes_cola_total = 0
        t_computo_total_ms = 0.0
        activaciones_ahorro = 0
        activaciones_reposo = 0

        # Se simulan las órbitas (1 por imagen) de 98 minutos cada una 
        for idx, fila in df_ord.iterrows():

            # Se establece el numero de orbita
            num_orbita = idx + 1
            nombre_img = fila["imagen"]
            # Se comprueba si esa imagen ya procesada se ha marcado como seleccionada o no
            seleccionada = bool(fila.get("seleccionada", False))

            # Alternamos captura en fase iluminada (órbitas impares) y eclipse (órbitas pares)
            captura_en_sol = (num_orbita % 2 == 1)
            instante_captura_s = 1800.0 if captura_en_sol else (config.FASE_SOL_S + 900.0)
            fase_captura = "SOL" if captura_en_sol else "ECLIPSE"

            
            """
            Se simulan 5880 segundos (1 orbita) en saltos de 1 segundo en 1 segundo. 
            En cada segundo, se calcula la modificacion de las métricas de baterias, evolución térmica y potencia electrica consumida
            """
            dt_paso = 1.0
            t_orb = 0.0
            procesada_en_orbita = False

            t_comp_orb_ms = 0.0
            bytes_descarga_orb = 0
            modo_aplicado = "SIN_PROCESO_A_BORDO"

            while t_orb < config.ORBITA_DURACION_S:
                # Se indica si hay sol o no en ese momento de la orbita
                en_sol = t_orb < config.FASE_SOL_S
                # Se evalua el soc en ese momento (¿cuanta bateria queda?)
                soc_actual = e_bat_j / config.E_BAT_MAX_J

                # Se comprueba si se ha alcanzado la temperatura maxima (75ºC) o la temperatura de reanudacion (65ºC)
                if temp_c >= config.T_CORTE_C:
                    corte_termico = True
                elif corte_termico and temp_c <= config.T_REANUDACION_C:
                    corte_termico = False

                # En el instante de captura de la escena de esta órbita (solo una vez por orbita):
                if not procesada_en_orbita and t_orb >= instante_captura_s:
                    procesada_en_orbita = True

                    # Con la arquitectura de gpu a bordo
                    if arquitectura == "gpu_a_bordo":
                        # Memoria compartida en GPU a bordo -> H2D = D2H = 0 ms
                        t_base_ms = float(fila["t_kernel_orin_ms"])

                        """
                        Si hay corte termico o la bateria esta por debajo del umbral de reposo, el modo es de reposo
                        - Potencia de reposo (2W)           - No hay tiempo de cálculo (t_comp)
                        - No hay descarga (bytes_descarga)  - Hay una activacion de reposo
                        """ 
                        if corte_termico or soc_actual <= config.SOC_UMBRAL_REPOSO:
                            modo_aplicado = "GPU_REPOSO_2W_PAUSA"
                            p_activa = config.P_GPU_REPOSO_W
                            t_comp_orb_ms = 0.0
                            bytes_descarga_orb = 0
                            activaciones_reposo += 1
                        """
                        Si la bateria esta por debajo del umbral de ahorro, el modo es de ahorro
                        - Potencia de ahorro (7W)                              - Tiempo de calculo según la relacion del manual
                        - Descarga de bytes solo si la imagen se ha procesado  - Hay una activacion de ahorro
                        """
                        elif soc_actual <= config.SOC_UMBRAL_AHORRO:
                            modo_aplicado = "GPU_AHORRO_7W"
                            p_activa = config.P_GPU_AHORRO_W
                            t_comp_orb_ms = t_base_ms * config.ALPHA_AHORRO_GPU
                            bytes_descarga_orb = int(fila.get("bytes_procesada", 0)) if seleccionada else 0
                            activaciones_ahorro += 1
                        """
                        Si la bateria esta "normal", el modo es normal
                        - Potencia nominal (15W)                              - Tiempo de calculo base
                        - Descarga de bytes solo si la imagen se ha procesado 
                        """
                        else:
                            modo_aplicado = "GPU_NOMINAL_15W"
                            p_activa = config.P_GPU_NOM_W
                            t_comp_orb_ms = t_base_ms
                            bytes_descarga_orb = int(fila.get("bytes_procesada", 0)) if seleccionada else 0

                    # Con la arquitectura de cpu a bordo. Mismas caracteristicas, pero con datos de CPU (otras potencias)
                    elif arquitectura == "cpu_a_bordo":
                        t_base_ms = float(fila["t_cpu_orin_ms"])
                        if corte_termico or soc_actual <= config.SOC_UMBRAL_REPOSO:
                            modo_aplicado = "CPU_REPOSO_2W_PAUSA"
                            p_activa = config.P_GPU_REPOSO_W
                            t_comp_orb_ms = 0.0
                            bytes_descarga_orb = 0
                            activaciones_reposo += 1
                        elif soc_actual <= config.SOC_UMBRAL_AHORRO:
                            modo_aplicado = "CPU_AHORRO_3W"
                            p_activa = config.P_CPU_AHORRO_W
                            t_comp_orb_ms = t_base_ms * config.ALPHA_AHORRO_CPU
                            bytes_descarga_orb = int(fila.get("bytes_procesada", 0)) if seleccionada else 0
                            activaciones_ahorro += 1
                        else:
                            modo_aplicado = "CPU_NOMINAL_5.5W"
                            p_activa = config.P_CPU_NOM_W
                            t_comp_orb_ms = t_base_ms
                            bytes_descarga_orb = int(fila.get("bytes_procesada", 0)) if seleccionada else 0

                    # Con la arquitectura de gpu en tierra. La gpu satelital no se utiliza
                    elif arquitectura == "gpu_tierra":
                        modo_aplicado = "DESCARGA_DIRECTA_SIN_FILTRO"
                        p_activa = config.P_GPU_REPOSO_W
                        t_comp_orb_ms = 0.0
                        bytes_descarga_orb = int(fila.get("bytes_original", 0))

                    else:
                        raise ValueError(f"Arquitectura desconocida: {arquitectura}")

                    # Se modifican los valores de baterias
                    t_comp_s = t_comp_orb_ms / 1000.0
                    if t_comp_s > 0.0:
                        temp_c, e_bat_j = self._paso_fisico(temp_c, e_bat_j, en_sol, p_activa, t_comp_s)

                # El resto de segundos, no se procesa la imagen, pero si el consumo en reposo
                else:
                    temp_c, e_bat_j = self._paso_fisico(temp_c, e_bat_j, en_sol, config.P_GPU_REPOSO_W, dt_paso
                    )
                t_orb += dt_paso

            # Se calcula el tiempo de transmisión de bajada a partir del ancho de banda
            t_tx_orb_s = bytes_descarga_orb / config.TASA_BAJADA_BYTES_S

            # Se comprueba que se cumple la venta de comunicacion (el tiempo de bajada debe ser menor que la ventana de comunicacion)
            cumple_ventana_orb = t_tx_orb_s <= config.VENTANA_COMMS_S

            # Se suma el tiempo de computo y el numero de bytes en total
            bytes_cola_total += bytes_descarga_orb
            t_computo_total_ms += t_comp_orb_ms

            # Se guardan los resultados
            registros.append({
                "orbita": num_orbita,
                "imagen": nombre_img,
                "etiqueta_real": fila.get("etiqueta_real", ""),
                "p_calima": round(float(fila.get("p_calima", 0.0)), 4),
                "seleccionada": seleccionada if arquitectura != "gpu_tierra" else True,
                "fase_captura": fase_captura,
                "modo_energia": modo_aplicado,
                "t_computo_ms": round(t_comp_orb_ms, 4),
                "bytes_descarga": bytes_descarga_orb,
                "t_tx_rf_s": round(t_tx_orb_s, 4),
                "cumple_ventana_orb": cumple_ventana_orb,
                "temp_c": round(temp_c, 2),
                "soc_pct": round((e_bat_j / config.E_BAT_MAX_J) * 100.0, 2),
                "status": fila.get("status", "OK"),
            })

        df_orbitas = pd.DataFrame(registros)

        # Se calcula el tiempo de transmision total y el procesado en Tierra (si aplica)
        t_tx_total_s = bytes_cola_total / config.TASA_BAJADA_BYTES_S
        t_proc_tierra_s = 0.0
        if arquitectura == "gpu_tierra":
            col_h2d = "t_h2d_t4_ms" if "t_h2d_t4_ms" in df_ord.columns else "t_h2d_ms"
            col_d2h = "t_d2h_t4_ms" if "t_d2h_t4_ms" in df_ord.columns else "t_d2h_ms"
            t_t4_ms = (
                df_ord[col_h2d].sum()
                + df_ord["t_kernel_t4_ms"].sum()
                + df_ord[col_d2h].sum()
            )
            t_proc_tierra_s = t_t4_ms / 1000.0

        # Se miden los bytes que no se necesitan transmitir gracias al procesamiento a bordo
        bytes_sin_filtrar = int(df_ord["bytes_original"].sum())
        reduccion_datos_pct = (
            (1.0 - (bytes_cola_total / bytes_sin_filtrar)) * 100.0
            if bytes_sin_filtrar > 0 else 0.0
        )

        resumen = {
            "arquitectura": arquitectura,
            "imagenes_descargadas": int(df_orbitas["seleccionada"].sum()),
            "bytes_totales_descarga": bytes_cola_total,
            "reduccion_datos_pct": round(reduccion_datos_pct, 2),
            "t_computo_a_bordo_ms": round(t_computo_total_ms, 4),
            "t_tx_rf_total_s": round(t_tx_total_s, 4),
            "t_proc_tierra_s": round(t_proc_tierra_s, 4),
            "t_total_latencia_s": round((t_computo_total_ms / 1000.0) + t_tx_total_s + t_proc_tierra_s, 4),
            "soc_inicial_pct": round(self.soc_inicial * 100.0, 2),
            "soc_final_pct": round((e_bat_j / config.E_BAT_MAX_J) * 100.0, 2),
            "soc_minimo_pct": round(float(df_orbitas["soc_pct"].min()), 2),
            "temp_max_c": round(float(df_orbitas["temp_c"].max()), 2),
            "activaciones_ahorro": activaciones_ahorro,
            "activaciones_reposo": activaciones_reposo,
        }

        return df_orbitas, resumen