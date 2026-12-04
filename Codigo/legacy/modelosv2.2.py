import os
import glob
import time
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import gc
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV
from crepes import ConformalClassifier

# ==========================================
# 1. CARGA DINÁMICA DE DATOS Y ETIQUETADO SEGURO
# ==========================================
ruta_archivos = "/mnt/Shared/COMCAIIAM/COMCAIIAM/datasetcleaned/archive"
archivos = glob.glob(os.path.join(ruta_archivos, "*.csv"))
dataframes = []

print("[*] Leyendo archivos y asignando etiquetas...")
for archivo in archivos:
    nombre_archivo = os.path.basename(archivo).lower()
    etiqueta_texto = "Desconocido"

    if "benign" in nombre_archivo:
        etiqueta_texto = "Benign"
    elif "mqtt" in nombre_archivo:
        etiqueta_texto = "MQTT"
    elif "mitm" in nombre_archivo:
        etiqueta_texto = "MITM"
    elif "recon" in nombre_archivo:
        etiqueta_texto = "Recon"
    elif "ddos" in nombre_archivo:
        etiqueta_texto = "DDoS"
    elif "dos" in nombre_archivo:
        etiqueta_texto = "DoS"

    if etiqueta_texto != "Desconocido":
        df_temp = pd.read_csv(archivo)
        df_temp["Etiqueta_String"] = etiqueta_texto
        dataframes.append(df_temp)

df_master = pd.concat(dataframes, ignore_index=True)
print(f"[*] Dataset Maestro creado con {len(df_master)} renglones.\n")

# ==========================================
# LIMPIEZA DE COLUMNAS NO NUMÉRICAS Y LEAKAGE
# ==========================================
columnas_basura = [
    "Etiqueta_String",
    "Timestamp",
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Source IP",
    "Destination IP",
    "Flow_ID",
    "SimillarHTTP",
]
columnas_a_tirar = [col for col in columnas_basura if col in df_master.columns]
columnas_texto = df_master.select_dtypes(include=["object", "string"]).columns.tolist()
todas_a_tirar = list(set(columnas_a_tirar + columnas_texto))

print(f"[*] Eliminando columnas no numéricas o identificadores: {todas_a_tirar}")
X = df_master.drop(todas_a_tirar, axis=1)
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
X = X.astype(np.float32)

le = LabelEncoder()
y = pd.Series(le.fit_transform(df_master["Etiqueta_String"]), index=X.index)
mapeo_clases = dict(zip(le.classes_, le.transform(le.classes_)))
diccionario_inverso = {v: k for k, v in mapeo_clases.items()}
n_clases = len(mapeo_clases)
print(f"[*] Mapeo final de clases: {mapeo_clases}\n")

# ==========================================
# FIX 1 ── MULTI-VIEW DESIGN DELIBERADO
# Cada columna va a exactamente UNA vista.
# Nada se derrama a "flags" por defecto.
# ==========================================
vista_tiempo = [
    c
    for c in X.columns
    if any(x in c.lower() for x in ["iat", "duration", "active", "idle", "time"])
]
vista_volumen = [
    c
    for c in X.columns
    if any(x in c.lower() for x in ["length", "byte", "size", "packet"])
    and c not in vista_tiempo
]  # sin solapamiento
vista_flags = [
    c
    for c in X.columns
    if any(
        x in c.lower()
        for x in ["flag", "urg", "psh", "ece", "cwr", "rst", "syn", "fin", "ack"]
    )
    and c not in vista_tiempo
    and c not in vista_volumen
]

# Vista de protocolo/red: puerto, proto, ttl, window, etc.
vista_red = [
    c
    for c in X.columns
    if any(
        x in c.lower()
        for x in [
            "port",
            "proto",
            "ttl",
            "window",
            "header",
            "down",
            "up",
            "flow",
            "seg",
            "subflow",
        ]
    )
    and c not in vista_tiempo
    and c not in vista_volumen
    and c not in vista_flags
]

# Columnas que no encajan en ninguna vista → agrupadas explícitamente
columnas_ya_asignadas = set(vista_tiempo + vista_volumen + vista_flags + vista_red)
vista_otros = [c for c in X.columns if c not in columnas_ya_asignadas]

# Solo añadimos vistas con al menos 1 columna
vistas = {}
if vista_tiempo:
    vistas["Tiempo"] = vista_tiempo
if vista_volumen:
    vistas["Volumen"] = vista_volumen
if vista_flags:
    vistas["Flags"] = vista_flags
if vista_red:
    vistas["Red"] = vista_red
if vista_otros:
    vistas["Otros"] = vista_otros

print("[*] Distribución de columnas por vista:")
for nombre, cols in vistas.items():
    print(f"    {nombre}: {len(cols)} columnas")

# ==========================================
# FIX 2 ── SPLIT ESTRATIFICADO (CORREGIDO)
# ==========================================
print(
    "\n[*] Aplicando Split Estratificado (El dataset está agrupado por archivos, necesitamos revolver para no perder clases)..."
)

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Reseteamos los índices para que la validación cruzada OOF (Fix 3) funcione sin errores
X_train_full = X_train_full.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_train_full = y_train_full.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

print(f"    Train: {len(X_train_full)} | Test: {len(X_test)}\n")

# [NUEVO] GARBAGE COLLECTION: Liberar RAM agresivamente antes del SMOTE
print("[*] Liberando memoria RAM de los datasets originales...")
try:
    del df_master
    del X 
except NameError:
    pass
gc.collect()

# [NUEVO] SMOTE: Inyección de datos sintéticos controlada
print("[*] Aplicando SMOTE para inyectar datos sintéticos a clases minoritarias...")

# Estrategia: Le decimos exactamente cuántos renglones queremos de las clases débiles.
# El índice 1 es DDoS (lo subimos a 20,000)
# El índice 3 es MITM (lo subimos a 10,000)
# Esto salva la RAM y le da a XGBoost suficientes datos para aprender sin explotar.
smote_strategy = {
    1: 20000, 
    3: 10000  
}

smote = SMOTE(sampling_strategy=smote_strategy, random_state=42)

# SMOTE clona y muta matemáticamente los renglones
X_train_full, y_train_full = smote.fit_resample(X_train_full, y_train_full)

print(f"[*] Tamaño del set de entrenamiento TRAS el SMOTE: {len(X_train_full)} renglones.\n")

# ==========================================
# FIX 3 ── OUT-OF-FOLD (OOF) para generar meta-features
# Usamos el 100 % del training para ambos niveles sin leakage.
# ==========================================
N_FOLDS = 5
kf = StratifiedKFold(
    n_splits=N_FOLDS, shuffle=False
)  # shuffle=False respeta el orden temporal

# Reservamos el último fold para calibración conforme
folds_list = list(kf.split(X_train_full, y_train_full))
calibration_fold_idx = folds_list[-1][1]  # índices del último fold → calibración
train_fold_indices = [
    idx for fold in folds_list[:-1] for idx in fold[1]
]  # folds 0-3 → OOF

X_oof = X_train_full.iloc[train_fold_indices].reset_index(drop=True)
y_oof = y_train_full.iloc[train_fold_indices].reset_index(drop=True)
X_calib = X_train_full.iloc[calibration_fold_idx].reset_index(drop=True)
y_calib = y_train_full.iloc[calibration_fold_idx].reset_index(drop=True)

print(f"[*] OOF set (entrenamiento base + meta): {len(X_oof)} muestras")
print(f"[*] Calibración conforme: {len(X_calib)} muestras")

# ==========================================
# FIX 4 ── HYPERPARAMETER TUNING EN XGBOOST
# RandomizedSearchCV rápido para los principales parámetros.
# ==========================================
print("\n[*] Buscando mejores hiperparámetros XGBoost con RandomizedSearch (vista Volumen)...")
param_dist = {
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [100, 200],
    'min_child_weight': [1, 5, 10]
}

xgb_base = xgb.XGBClassifier(
    objective='multi:softprob',
    tree_method='hist',
    random_state=42,
    verbosity=0,
    eval_metric='mlogloss',
)

vista_referencia = vistas.get('Volumen') or list(vistas.values())[0]

pesos_ref = compute_sample_weight(class_weight='balanced', y=y_oof)

search = RandomizedSearchCV(
    xgb_base,
    param_distributions=param_dist,
    n_iter=5, # Limitado a 5 iteraciones para ahorrar tiempo
    scoring='f1_macro',
    cv=StratifiedKFold(n_splits=3, shuffle=False),
    random_state=42,
    n_jobs=1,
    verbose=1,
)
search.fit(X_oof[vista_referencia], y_oof, sample_weight=pesos_ref)
best_params = search.best_params_
print(f"[*] Mejores hiperparámetros encontrados: {best_params}\n")

# ==========================================
# FIX 3 (cont.) ── ENTRENAMIENTO OOF DE MODELOS BASE
# Para cada vista: entrenamos en K-1 folds, predecimos en el fold restante.
# Al final tenemos meta-features para TODAS las muestras de X_oof.
# ==========================================
print("[*] Entrenando modelos base con OOF cross-fitting...")

# Almacenamos los meta-features OOF y los modelos finales
oof_meta_features = np.zeros((len(X_oof), n_clases * len(vistas)))
calib_meta_features = np.zeros((len(X_calib), n_clases * len(vistas)))
test_meta_features = np.zeros((len(X_test), n_clases * len(vistas)))

modelos_base = {}

# Los folds OOF son los primeros 4 de los 5 totales
oof_kf = StratifiedKFold(n_splits=N_FOLDS - 1, shuffle=False)

for v_idx, (nombre_vista, columnas) in enumerate(vistas.items()):
    print(f"  -> Vista: {nombre_vista}")
    col_inicio = v_idx * n_clases
    col_fin = col_inicio + n_clases

    probs_oof_vista = np.zeros((len(X_oof), n_clases))

    for fold, (tr_idx, val_idx) in enumerate(oof_kf.split(X_oof, y_oof)):
        pesos_fold = compute_sample_weight(
            class_weight="balanced", y=y_oof.iloc[tr_idx]
        )
        modelo_fold = xgb.XGBClassifier(
            objective="multi:softprob",
            tree_method="hist",
            random_state=42,
            verbosity=0,
            eval_metric="mlogloss",
            **best_params,
        )
        modelo_fold.fit(
            X_oof.iloc[tr_idx][columnas],
            y_oof.iloc[tr_idx],
            sample_weight=pesos_fold,
        )
        probs_oof_vista[val_idx] = modelo_fold.predict_proba(
            X_oof.iloc[val_idx][columnas]
        )

    oof_meta_features[:, col_inicio:col_fin] = probs_oof_vista

    # Modelo FINAL para esta vista: entrenado con todo X_oof
    pesos_full = compute_sample_weight(class_weight="balanced", y=y_oof)
    modelo_final = xgb.XGBClassifier(
        objective="multi:softprob",
        tree_method="hist",
        random_state=42,
        verbosity=0,
        eval_metric="mlogloss",
        **best_params,
    )
    modelo_final.fit(X_oof[columnas], y_oof, sample_weight=pesos_full)
    modelos_base[nombre_vista] = modelo_final

    # Meta-features para calibración y test (modelo final, sin leakage)
    calib_meta_features[:, col_inicio:col_fin] = modelo_final.predict_proba(
        X_calib[columnas]
    )
    test_meta_features[:, col_inicio:col_fin] = modelo_final.predict_proba(
        X_test[columnas]
    )

# ==========================================
# 5. METAMODELO
# ==========================================
print("\n[*] Entrenando Metamodelo (Regresión Logística)...")
metamodelo = LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")
metamodelo.fit(oof_meta_features, y_oof)

# ==========================================
# FIX 5 ── CALIBRACIÓN CONFORME MONDRIAN (Class-Conditional)
# ==========================================
print("[*] Calibrando ConformalClassifier sobre fold reservado (Mondrian)...")

probs_calib = metamodelo.predict_proba(calib_meta_features)
n_calib = len(y_calib)

# Non-conformity score para la clase verdadera de cada muestra.
prob_clase_correcta = probs_calib[np.arange(n_calib), y_calib.values]
alphas_calibracion = 1 - prob_clase_correcta

# NUEVO: Obtener predicciones del metamodelo para usarlas como bins
y_calib_pred = np.argmax(probs_calib, axis=1)

cc = ConformalClassifier()
cc.fit(alphas_calibracion, bins=y_calib_pred)

# ==========================================
# POLÍTICA DE DECISIÓN CONFORME (estricto, pero no en exceso)
# ==========================================
CONFIDENCE_BASE = 0.95
CONFIDENCE_LADDER = [0.95, 0.92, 0.90]
FALLBACK_MIN_PROBA = 0.55
BATCH_SIZE = 50000


def predict_set_batched(alphas, confidence, batch_size=BATCH_SIZE, progress_label=None):
    n = len(alphas)
    salida = np.zeros((n, n_clases), dtype=bool)
    t0_local = time.time()

    if progress_label:
        print(
            f"[*] {progress_label}: {n} muestras, conf={confidence:.2f}, batch_size={batch_size}"
        )

    for inicio in range(0, n, batch_size):
        fin = min(inicio + batch_size, n)
        salida[inicio:fin] = cc.predict_set(alphas[inicio:fin], confidence=confidence)

        if progress_label:
            procesadas = fin
            pct = (procesadas / n) * 100
            elapsed = time.time() - t0_local
            velocidad = procesadas / max(elapsed, 1e-9)
            restante = (n - procesadas) / max(velocidad, 1e-9)
            print(
                f"    [Batch] {procesadas}/{n} ({pct:.1f}%) | {velocidad:,.0f} filas/s | ETA {restante / 60:.1f} min"
            )

    if progress_label:
        print(
            f"[*] {progress_label} completado en {(time.time() - t0_local) / 60:.1f} min"
        )

    return salida


def predict_set_batched(alphas, bins, confidence, batch_size=BATCH_SIZE, progress_label=None):
    n = len(alphas)
    salida = np.zeros((n, n_clases), dtype=bool)
    t0_local = time.time()

    if progress_label:
        print(f"[*] {progress_label}: {n} muestras, conf={confidence:.2f}, batch_size={batch_size}")

    for inicio in range(0, n, batch_size):
        fin = min(inicio + batch_size, n)
        # NUEVO: Se requiere pasar los bins por lotes
        salida[inicio:fin] = cc.predict_set(alphas[inicio:fin], bins=bins[inicio:fin], confidence=confidence)

        if progress_label:
            procesadas = fin
            pct = (procesadas / n) * 100
            elapsed = time.time() - t0_local
            velocidad = procesadas / max(elapsed, 1e-9)
            restante = (n - procesadas) / max(velocidad, 1e-9)
            print(f"    [Batch] {procesadas}/{n} ({pct:.1f}%) | {velocidad:,.0f} filas/s | ETA {restante / 60:.1f} min")

    if progress_label:
        print(f"[*] {progress_label} completado en {(time.time() - t0_local) / 60:.1f} min")

    return salida


def aplicar_politica_adaptativa(alphas, probabilidades, bins, batch_size=BATCH_SIZE):
    conjuntos = predict_set_batched(
        alphas,
        bins=bins, # PASAR BINS
        confidence=CONFIDENCE_LADDER[0],
        batch_size=batch_size,
        progress_label="Conformal base",
    )
    confianza_usada = np.full(len(alphas), CONFIDENCE_LADDER[0], dtype=np.float32)
    mascara_fallback = np.zeros(len(alphas), dtype=bool)

    for conf in CONFIDENCE_LADDER[1:]:
        vacios = conjuntos.sum(axis=1) == 0
        n_vacios = int(vacios.sum())
        if n_vacios == 0:
            break

        print(f"[*] Refinando {n_vacios} vacíos con confianza {conf:.2f}...")
        sub_alphas = alphas[vacios]
        sub_bins = bins[vacios] # FILTRAR BINS
        sub_sets = predict_set_batched(
            sub_alphas,
            bins=sub_bins, # PASAR BINS AL REFINAMIENTO
            confidence=conf,
            batch_size=batch_size,
            progress_label=f"Conformal refinado conf={conf:.2f}",
        )
        conjuntos[vacios] = sub_sets
        confianza_usada[vacios] = conf

    vacios_finales = conjuntos.sum(axis=1) == 0
    n_vacios_finales = int(vacios_finales.sum())

    if n_vacios_finales > 0:
        top_class = np.argmax(probabilidades[vacios_finales], axis=1)
        top_proba = probabilidades[vacios_finales, top_class]
        acepta = top_proba >= FALLBACK_MIN_PROBA

        idx_vacios = np.where(vacios_finales)[0]
        idx_acepta = idx_vacios[acepta]

        if len(idx_acepta) > 0:
            clases_aceptadas = np.argmax(probabilidades[idx_acepta], axis=1)
            conjuntos[idx_acepta, clases_aceptadas] = True
            mascara_fallback[idx_acepta] = True
            print(f"[*] Fallback top-1 aplicado en {len(idx_acepta)} muestras (p >= {FALLBACK_MIN_PROBA:.2f}).")

    return conjuntos, confianza_usada, mascara_fallback


# ==========================================
# 6. EVALUACIÓN FINAL
# ==========================================
y_pred_final = metamodelo.predict(test_meta_features)

print("\n=== Reporte de Clasificación del Ensamble ===")
print(
    classification_report(
        y_test,
        y_pred_final,
        labels=list(range(n_clases)),
        target_names=[diccionario_inverso[i] for i in range(n_clases)],
        zero_division=0,
    )
)


# ==========================================
# 7. INFERENCIA CON INCERTIDUMBRE CONFORME
# ==========================================
def analizar_nuevo_flujo(nuevo_renglon_df):
    probs_base = []
    print("\n[+] Analizando nuevo flujo interceptado...")
    for v_idx, (nombre_vista, modelo) in enumerate(modelos_base.items()):
        columnas = vistas[nombre_vista]
        probs = modelo.predict_proba(nuevo_renglon_df[columnas])
        probs_base.append(probs)

        clase_favorecida = np.argmax(probs[0])
        seguridad = probs[0][clase_favorecida] * 100
        nombre_ataque_vista = diccionario_inverso.get(clase_favorecida)
        print(f"    - Vista {nombre_vista}: {nombre_ataque_vista} ({seguridad:.1f}%)")

    meta_input = np.hstack(probs_base)
    probabilidades_finales = metamodelo.predict_proba(meta_input)
    clase_tradicional = np.argmax(probabilidades_finales[0])
    nombre_tradicional = diccionario_inverso.get(clase_tradicional)

    nivel_confianza = CONFIDENCE_BASE
    alphas_nuevo_flujo = 1 - probabilidades_finales
    bins_flujo = np.array([clase_tradicional])
    p_values = cc.predict_p(alphas_nuevo_flujo, bins=bins_flujo)
    conjuntos_prediccion = cc.predict_set(
        alphas_nuevo_flujo, bins=bins_flujo, confidence=nivel_confianza
    )

    confianza_usada_flujo = nivel_confianza
    if conjuntos_prediccion[0].sum() == 0:
        for conf_alt in CONFIDENCE_LADDER[1:]:
            candidato = cc.predict_set(alphas_nuevo_flujo, bins=bins_flujo, confidence=conf_alt)
            if candidato[0].sum() > 0:
                conjuntos_prediccion = candidato
                confianza_usada_flujo = conf_alt
                break

    uso_fallback = False
    if conjuntos_prediccion[0].sum() == 0:
        clase_top1 = int(np.argmax(probabilidades_finales[0]))
        proba_top1 = float(probabilidades_finales[0][clase_top1])
        if proba_top1 >= FALLBACK_MIN_PROBA:
            conjuntos_prediccion[0, clase_top1] = True
            uso_fallback = True

    print(f"    [DEBUG] P-values: {np.round(p_values[0], 4)}")

    clases_en_conjunto = [
        diccionario_inverso[i]
        for i, incluido in enumerate(conjuntos_prediccion[0])
        if incluido
    ]
    tamano_conjunto = len(clases_en_conjunto)

    print(
        f"\n[=== VEREDICTO (base {nivel_confianza * 100:.0f}% | usada {confianza_usada_flujo * 100:.0f}%) ===]"
    )
    print(f"-> Predicción Tradicional : {nombre_tradicional}")
    print(f"-> Conjunto Conforme      : {clases_en_conjunto}")

    if uso_fallback:
        print(
            f"-> ESTADO: [AMARILLO] Fallback top-1 activado (p >= {FALLBACK_MIN_PROBA:.2f})."
        )
    elif tamano_conjunto == 1:
        print("-> ESTADO: [VERDE]    Incertidumbre baja. El modelo está seguro.")
    elif tamano_conjunto > 1:
        print(
            f"-> ESTADO: [AMARILLO] Incertidumbre Media. Duda entre {tamano_conjunto} opciones."
        )
    else:
        print("-> ESTADO: [ROJO]     ANOMALÍA / OOD — flujo desconocido.")


# --- PRUEBA DE INFERENCIA (clase MITM = 3) ---
renglon_prueba = X_test[y_test == 3].sample(1)
analizar_nuevo_flujo(renglon_prueba)

# ==========================================
# 8. MÉTRICAS DE EFICIENCIA CONFORME (Vovk et al.)
# ==========================================
print("\n[*] Calculando métricas de eficiencia conforme sobre X_test...")
nivel_eval = CONFIDENCE_BASE
alphas_test = 1 - metamodelo.predict_proba(test_meta_features)
probs_test = 1 - alphas_test

y_test_pred = np.argmax(metamodelo.predict_proba(test_meta_features), axis=1)

conjuntos_test, confianza_usada_test, mascara_fallback_test = (
    aplicar_politica_adaptativa(
        alphas_test,
        probs_test,
        bins=y_test_pred, # PASAR LOS BINS AQUÍ
        batch_size=BATCH_SIZE,
    )
)

tamanos = conjuntos_test.sum(axis=1)

criterio_n = np.mean(tamanos)
criterio_m = np.mean(tamanos > 1) * 100
criterio_e = np.mean(np.maximum(tamanos - 1, 0))
pct_vacios = np.mean(tamanos == 0) * 100
pct_single = np.mean(tamanos == 1) * 100

aciertos_conforme = conjuntos_test[np.arange(len(y_test)), y_test.values]
cobertura_empirica = np.mean(aciertos_conforme) * 100

print(
    f"\n[=== REPORTE DE EFICIENCIA CONFORME (Confianza: {nivel_eval * 100:.0f}%) ===]"
)
print(
    f"-> Cobertura Empírica           : {cobertura_empirica:.2f}%  (debe ser >= {nivel_eval * 100:.0f}%)"
)
print(f"-> Criterio N (Set Size Avg)    : {criterio_n:.4f} etiquetas/alerta")
print(f"-> Criterio M (Conjuntos >1)    : {criterio_m:.2f}%")
print(f"-> Criterio E (Exceso Promedio) : {criterio_e:.4f}")
print(f"-> Conjuntos Exactos (size=1)   : {pct_single:.2f}%")
print(f"-> Conjuntos Vacíos  (OOD)      : {pct_vacios:.2f}%")
print(f"-> Fallback top-1 aplicado      : {np.mean(mascara_fallback_test) * 100:.2f}%")
print(f"-> Confianza usada promedio     : {np.mean(confianza_usada_test) * 100:.2f}%")

# ==========================================
# 9. EXPORTAR A PRODUCCIÓN
# ==========================================
cerebro_crepes = {
    "label_encoder": le,
    "vistas_columnas": vistas,
    "modelos_base": modelos_base,  # dict {nombre_vista: modelo_final}
    "metamodelo": metamodelo,
    "calibrador_conforme": cc,
    "best_xgb_params": best_params,
}

joblib.dump(cerebro_crepes, "ids_crepes_multivista_v2.joblib")
print("\n[+] Cerebro exportado como 'ids_crepes_multivista_v2.joblib'")
