import os
import glob
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from crepes import ConformalClassifier

# ==========================================
# 1. CARGA DINÁMICA DE DATOS Y ETIQUETADO SEGURO
# ==========================================
ruta_archivos = 'C:/Users/diego/Downloads/COMCAIIAM/datasetcleaned/archive' 
archivos = glob.glob(os.path.join(ruta_archivos, "*.csv"))
dataframes = []

print("[*] Leyendo archivos y asignando etiquetas...")
for archivo in archivos:
    nombre_archivo = os.path.basename(archivo).lower()
    etiqueta_texto = "Desconocido"
    
    if "benign" in nombre_archivo: etiqueta_texto = "Benign"
    elif "mqtt" in nombre_archivo: etiqueta_texto = "MQTT"
    elif "mitm" in nombre_archivo: etiqueta_texto = "MITM"
    elif "recon" in nombre_archivo: etiqueta_texto = "Recon"
    elif "ddos" in nombre_archivo: etiqueta_texto = "DDoS"
    elif "dos" in nombre_archivo: etiqueta_texto = "DoS"
        
    if etiqueta_texto != "Desconocido":
        df_temp = pd.read_csv(archivo)
        df_temp['Etiqueta_String'] = etiqueta_texto
        dataframes.append(df_temp)

df_master = pd.concat(dataframes, ignore_index=True)
print(f"[*] Dataset Maestro creado con {len(df_master)} renglones.\n")

# ==========================================
# LIMPIEZA DE COLUMNAS NO NUMÉRICAS Y LEAKAGE
# ==========================================
columnas_basura = ['Etiqueta_String', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP', 'Source IP', 'Destination IP', 'Flow_ID', 'SimillarHTTP']
columnas_a_tirar = [col for col in columnas_basura if col in df_master.columns]
columnas_texto = df_master.select_dtypes(include=['object']).columns.tolist()
todas_a_tirar = list(set(columnas_a_tirar + columnas_texto))

print(f"[*] Eliminando columnas no numéricas o identificadores: {todas_a_tirar}")
X = df_master.drop(todas_a_tirar, axis=1)
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

le = LabelEncoder()
y = pd.Series(le.fit_transform(df_master['Etiqueta_String']))
mapeo_clases = dict(zip(le.classes_, le.transform(le.classes_)))
diccionario_inverso = {v: k for k, v in mapeo_clases.items()}
print(f"[*] Mapeo final de clases generado por LabelEncoder: {mapeo_clases}\n")

# ==========================================
# 2. DEFINIR LAS "VISTAS" (MULTI-VIEW)
# ==========================================
vista_tiempo = [col for col in X.columns if any(x in col.lower() for x in ['iat', 'duration', 'active', 'idle', 'time'])]
vista_volumen = [col for col in X.columns if any(x in col.lower() for x in ['length', 'byte', 'size', 'packet'])]
vista_flags = [col for col in X.columns if any(x in col.lower() for x in ['flag', 'urg', 'psh', 'ece', 'cwr', 'rst', 'syn', 'fin', 'ack'])]

columnas_usadas = set(vista_tiempo + vista_volumen + vista_flags)
columnas_sobrantes = list(set(X.columns) - columnas_usadas)
vista_flags.extend(columnas_sobrantes)
vistas = {'Tiempo': vista_tiempo, 'Volumen': vista_volumen, 'Flags': vista_flags}

# ==========================================
# 3. EL SPLIT (3 Fases: Base, Meta-Train, Meta-Calibración)
# ==========================================
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

# Mitad para entrenar XGBoost, Mitad para el Metamodelo
X_train_base, X_train_meta, y_train_base, y_train_meta = train_test_split(
    X_train_full, y_train_full, test_size=0.50, stratify=y_train_full, random_state=42)

# ==========================================
# 4. ENTRENAMIENTO DE MODELOS BASE (XGBoost)
# ==========================================
modelos_base = {}
predicciones_para_meta = [] 

print("[*] Calculando pesos para balancear las clases...")
pesos_entrenamiento = compute_sample_weight(class_weight='balanced', y=y_train_base)

print("[*] Entrenando Modelos Base Multivista con Class Weights...")
for nombre_vista, columnas in vistas.items():
    print(f"    -> Entrenando vista: {nombre_vista} ({len(columnas)} columnas)")
    modelo = xgb.XGBClassifier(objective='multi:softprob', tree_method='hist', random_state=42)
    modelo.fit(X_train_base[columnas], y_train_base, sample_weight=pesos_entrenamiento)
    modelos_base[nombre_vista] = modelo
    
    probabilidades = modelo.predict_proba(X_train_meta[columnas])
    predicciones_para_meta.append(probabilidades)

X_meta_features = np.hstack(predicciones_para_meta)

# ==========================================
# 5. EL METAMODELO Y LA CALIBRACIÓN CON CREPES
# ==========================================
# Partimos los datos del Metamodelo: 70% para entrenarlo, 30% para que Crepes lo calibre
X_meta_train, X_meta_calib, y_meta_train, y_meta_calib = train_test_split(
    X_meta_features, y_train_meta, test_size=0.30, stratify=y_train_meta, random_state=42)

print("\n[*] Entrenando el Metamodelo base (Regresión Logística)...")
metamodelo = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
metamodelo.fit(X_meta_train, y_meta_train)

print("[*] Generando set de calibración para Crepes...")
# El modelo hace predicciones sobre datos que no vio en su entrenamiento
probs_calibracion = metamodelo.predict_proba(X_meta_calib)

print("[*] Calculando p-values conformes e Incertidumbre...")
# 1. Extraemos la probabilidad que el modelo le dio a la clase CORRECTA en el set de calibración
n_muestras = len(y_meta_calib)
prob_clase_correcta = probs_calibracion[np.arange(n_muestras), y_meta_calib.values]

# 2. Calculamos los "Alphas" (Puntaje de Inconformidad = 1 - probabilidad correcta)
alphas_calibracion = 1 - prob_clase_correcta

# 3. Entrenamos Crepes pasándole únicamente esos puntajes de error
cc = ConformalClassifier()
cc.fit(alphas_calibracion)

# ==========================================
# 6. EVALUACIÓN FINAL
# ==========================================
predicciones_test = []
for nombre_vista, modelo in modelos_base.items():
    columnas = vistas[nombre_vista]
    probs = modelo.predict_proba(X_test[columnas])
    predicciones_test.append(probs)

X_test_meta_features = np.hstack(predicciones_test)
# Evaluamos el Accuracy tradicional
y_pred_final = metamodelo.predict(X_test_meta_features)

print("\n=== Reporte de Clasificación del Ensamble ===")
print(classification_report(y_test, y_pred_final))

# ==========================================
# 7. INFERENCIA Y EVALUACIÓN DE INCERTIDUMBRE (CREPES)
# ==========================================
def analizar_nuevo_flujo(nuevo_renglon_df):
    probs_base = []
    print("\n[+] Analizando nuevo flujo interceptado...")
    for nombre_vista, modelo in modelos_base.items():
        columnas = vistas[nombre_vista]
        probs = modelo.predict_proba(nuevo_renglon_df[columnas])
        probs_base.append(probs)
        
        clase_favorecida = np.argmax(probs[0])
        seguridad = probs[0][clase_favorecida] * 100
        nombre_ataque_vista = diccionario_inverso.get(clase_favorecida)
        print(f"    - Vista {nombre_vista} opina: {nombre_ataque_vista} ({seguridad:.1f}%)")

    meta_input = np.hstack(probs_base)
    
    # 1. Predicción Tradicional
    probabilidades_finales = metamodelo.predict_proba(meta_input)
    clase_tradicional = np.argmax(probabilidades_finales[0])
    nombre_tradicional = diccionario_inverso.get(clase_tradicional)
    
    # 2. La Magia de Crepes
    nivel_confianza = 0.95
    alphas_nuevo_flujo = 1 - probabilidades_finales
    
    # Ver los p-values reales (Opcional, para debug)
    p_values = cc.predict_p(alphas_nuevo_flujo)
    print(f"    [DEBUG] Error Máximo permitido por calibración: {np.max(alphas_calibracion):.4f}")
    print(f"    [DEBUG] P-values generados: {np.round(p_values[0], 4)}")

    conjuntos_prediccion = cc.predict_set(alphas_nuevo_flujo, confidence=nivel_confianza)
    
    arreglo_booleanos = conjuntos_prediccion[0] 
    
    clases_en_conjunto = []
    for i, incluido in enumerate(arreglo_booleanos):
        if incluido:
            clases_en_conjunto.append(diccionario_inverso.get(i))

    tamano_conjunto = len(clases_en_conjunto)
    
    print(f"\n[=== VEREDICTO DE INCERTIDUMBRE ({nivel_confianza*100}% Confianza) ===]")
    print(f"-> Predicción Tradicional (Softmax): {nombre_tradicional}")
    print(f"-> Conjunto de Predicción Conforme: {clases_en_conjunto}")
    
    if tamano_conjunto == 1:
        print("-> ESTADO: [VERDE] Incertidumbre baja. El modelo está estadísticamente seguro.")
    elif tamano_conjunto > 1:
        print(f"-> ESTADO: [AMARILLO] Incertidumbre Media. El modelo duda entre {tamano_conjunto} opciones.")
    elif tamano_conjunto == 0:
        print("-> ESTADO: [ROJO] INCERTIDUMBRE EXTREMA (OOD). Contradicción o Anomalía.")

# --- PRUEBA DE INFERENCIA FORZANDO MITM ---
renglon_prueba = X_test[y_test == 3].sample(1)
analizar_nuevo_flujo(renglon_prueba)

# ==========================================
# 9. EVALUACIÓN DE EFICIENCIA Y COBERTURA (Basado en Vovk et al.)
# ==========================================
print("\n[*] Calculando Métricas de Eficiencia de Predicción Conforme sobre todo X_test...")

# 1. Obtener probabilidades tradicionales del Metamodelo para todo X_test
probs_test_final = metamodelo.predict_proba(X_test_meta_features)

# 2. Calcular alphas y pedir conjuntos a crepes al 95% de confianza
nivel_confianza_eval = 0.95
alphas_test = 1 - probs_test_final
conjuntos_test = cc.predict_set(alphas_test, confidence=nivel_confianza_eval)

# conjuntos_test es una matriz booleana. Sumar por renglón nos da el "Set Size" de cada flujo
tamanos_conjuntos = conjuntos_test.sum(axis=1)

# 3. Cálculos de los Criterios del Paper de Vovk
# Criterio N: Tamaño promedio
criterio_n_avg = np.mean(tamanos_conjuntos)

# Criterio M: Porcentaje de conjuntos múltiples (>1)
criterio_m_pct = np.mean(tamanos_conjuntos > 1) * 100

# Criterio E: Exceso promedio (tamaño - 1, mínimo 0)
excesos = np.maximum(tamanos_conjuntos - 1, 0)
criterio_e_avg = np.mean(excesos)

# Métricas operativas (Vacíos y Exactos)
pct_vacios = np.mean(tamanos_conjuntos == 0) * 100
pct_singleton = np.mean(tamanos_conjuntos == 1) * 100

# Cobertura Empírica: ¿El verdadero label estaba dentro del conjunto predicho?
y_test_array = y_test.values
# Extraemos si en la posición de la clase real, el conjunto decía True
aciertos_conforme = conjuntos_test[np.arange(len(y_test_array)), y_test_array]
cobertura_empirica = np.mean(aciertos_conforme) * 100

print(f"\n[=== REPORTE DE EFICIENCIA CONFORME (Confianza exigida: {nivel_confianza_eval*100}%) ===]")
print(f"-> Cobertura Empírica Real: {cobertura_empirica:.2f}% (Debería ser >= {nivel_confianza_eval*100}%)")
print(f"-> Criterio N (Set Size Promedio): {criterio_n_avg:.4f} etiquetas por alerta")
print(f"-> Criterio M (Incertidumbre - Conjuntos Múltiples): {criterio_m_pct:.2f}% de las veces")
print(f"-> Criterio E (Exceso Promedio): {criterio_e_avg:.4f}")
print(f"-> Conjuntos Exactos (Tamaño 1 - Seguridad total): {pct_singleton:.2f}%")
print(f"-> Conjuntos Vacíos (OOD / Anomalías): {pct_vacios:.2f}%")

# ==========================================
# 8. EXPORTAR EL ENSAMBLE CREPES A PRODUCCIÓN
# ==========================================
# print("\n[*] Empaquetando el cerebro calibrado con CREPES para exportación...")
# cerebro_crepes = {
#    'label_encoder': le,
#    'vistas_columnas': vistas,
#    'modelo_tiempo': modelos_base['Tiempo'],
#    'modelo_volumen': modelos_base['Volumen'],
#    'modelo_flags': modelos_base['Flags'],
#    'metamodelo': metamodelo,
#    'calibrador_conforme': cc # Guardamos el objeto Crepes entrenado
# }
 
# joblib.dump(cerebro_crepes, 'ids_crepes_multivista.joblib')
# print("[+] ¡Cerebro exportado exitosamente como 'ids_crepes_multivista.joblib'!")