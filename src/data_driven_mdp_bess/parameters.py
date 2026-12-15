# ---- Caso: un módulo del BESS del Desierto (valores de main_isu_reventa_iso.py del MDP)


D_MAX = 0.2                 # fin de vida en SoH 0,80
N_ESTADOS = 100             # daño de 0 a D_MAX en pasos de 0,001
E_NOM = 57.344              # kWh por módulo (informe EE-EN-2025-1129-RB, sección 4.3)
C_B = 6300.0                # USD: 57,344 kWh x 110 USD/kWh (BNEF 2025, llave en mano 4 h)

REVENTAS = ("codo", "tanh")  # Curves solved by main.py; add "linear" for the baseline.
MESETA = (0.98, 0.865)      # SoH donde termina el codo inicial y donde empieza la caída final de la tanh
CAIDAS = {"tanh": (0.35, 0.30, 0.35),   # parte de C_B perdida de SoH 1 a 0,98, de 0,98 a 0,865 y de 0,865 a 0,80
          "codo": (0.30, 0.70)}         # (prototipo del usuario: tanh(1,5 x) rotada pierde ~35 % en cada extremo);
                                        # codo: de SoH 1 a 0,98 y de 0,98 a 0,80

P_SERV = 0.05               # USD/kWh: margen de arbitraje en Crucero
C_PEN = 0.15                # USD/kWh: compra en punta nocturna
GAMMA = 0.9936              # descuento mensual, ~8 % anual
ESCALA_DEMANDA = 0.0675     # demanda UPM escalada al módulo (57,344/850)
ESCENARIOS_DEMANDA = 5000   # meses de demanda simulados (el mismo banco en los tres tercios)
SEMILLA_DEMANDA = 42
DIAS_MES = 30
DIAS_SEMANA = 7             # paso de los mains: una semana, con el mismo descuento anual
GAMMA_SEMANA = GAMMA ** (DIAS_SEMANA / DIAS_MES)   # 0,998503
ACCIONES = (0.0,) + tuple(round(i / 10, 1) for i in range(1, 11))   # DoD 0,1–1 interpolados: solo en las pruebas
ACCIONES_POOLS = (0.0, 0.25, 0.45, 0.65, 1.0)      # DoD de los pools (main_1); DoD 0 no se permite
PONDERACION = "estadia"     # reparto entre celdas: opción B, cada celda pesa según su estadía en el estado
VENTANA_ESTADIA = 6         # K: estadía sumada en los estados i−K … i+K
REEMPLAZO_OBLIGATORIO = False   # en SoH 0,80 la única acción es reemplazar
REEMPLAZO_UN_MES = False
DIAS_REEMPLAZO = 28 if REEMPLAZO_UN_MES else 7
