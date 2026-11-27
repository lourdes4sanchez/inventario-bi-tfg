
"""Etapa 06: evaluacion e interpretacion de modelos."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits


# ============================================================
# 1. CONFIGURACION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

P = ROOT / 'data/processed'
M = ROOT / 'outputs/metrics'
F = ROOT / 'outputs/figures'
MOD = ROOT / 'models'

M.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'axes.spines.top': False,
    'axes.spines.right': False
})

print("=" * 65)
print("ETAPA 06 - EVALUACION E INTERPRETACION")
print("=" * 65, flush=True)


# ============================================================
# 2. CARGA DE RESULTADOS
# ============================================================

validacion = pd.read_csv(
    M / 'metricas_validacion.csv'
)

evaluacion = pd.read_parquet(
    P / 'evaluacion_final.parquet'
)

config = json.loads(
    (M / 'configuracion_modelado.json').read_text(
        encoding='utf-8'
    )
)

ganador = config['ganador']

assert len(evaluacion) == config['evaluacion']
assert evaluacion.sku.is_unique
assert evaluacion.real.between(1, 31).all()
assert evaluacion.prediccion.between(1, 31).all()

evaluacion['error'] = (
    evaluacion.prediccion - evaluacion.real
)

evaluacion['error_absoluto'] = (
    evaluacion.error.abs()
)

print(f"Modelo seleccionado: {ganador}")
print(f"SKU evaluados: {len(evaluacion):,}", flush=True)


# ============================================================
# 3. METRICAS COMPARABLES
# ============================================================

def metricas(real, pred):

    return {
        'cantidad_sku': len(real),

        'mae': float(
            mean_absolute_error(real, pred)
        ),

        'rmse': float(
            np.sqrt(mean_squared_error(real, pred))
        ),

        'r2': float(
            r2_score(real, pred)
        ),

        'sesgo_medio': float(
            np.mean(pred - real)
        ),

        'precision_7d': float(
            precision_score(
                real <= 7,
                pred <= 7,
                zero_division=0
            )
        ),

        'recall_7d': float(
            recall_score(
                real <= 7,
                pred <= 7,
                zero_division=0
            )
        ),

        'f1_7d': float(
            f1_score(
                real <= 7,
                pred <= 7,
                zero_division=0
            )
        )
    }


comparacion = pd.DataFrame([

    dict(
        modelo='baseline',
        **metricas(
            evaluacion.real,
            evaluacion.baseline
        )
    ),

    dict(
        modelo=ganador,
        **metricas(
            evaluacion.real,
            evaluacion.prediccion
        )
    )
])

comparacion.to_csv(
    M / 'comparacion_evaluacion_final.csv',
    index=False
)

print("\nCOMPARACION EN EVALUACION FINAL")
print(comparacion.to_string(index=False))


# ============================================================
# 4. COMPARACION GRAFICA DE MODELOS
# ============================================================

nombres = {
    'baseline': 'Baseline',
    'random_forest': 'Random Forest',
    'hist_gradient_boosting': 'Histogram Gradient Boosting'
}

colores = {
    'baseline': '#9399A2',
    'random_forest': '#648CB6',
    'hist_gradient_boosting': '#398575'
}

val = validacion.sort_values('mae', ascending=False)

plt.figure(figsize=(11, 6))

bars = plt.barh(
    val.modelo.map(nombres),
    val.mae,
    color=val.modelo.map(colores)
)

plt.bar_label(bars, fmt='%.2f', padding=4)

plt.xlim(0, val.mae.max() * 1.2)
plt.xlabel('Error absoluto medio (dias)')
plt.title('Comparacion de modelos en validacion')
plt.tight_layout()

plt.savefig(
    F / '14_comparacion_mae.png',
    dpi=300
)

plt.close()


# ============================================================
# 5. COMPARACION DE ALERTAS CRITICAS
# ============================================================

x = np.arange(len(validacion))
w = 0.25

plt.figure(figsize=(11, 6))

for i, (col, label, color) in enumerate([

    ('precision_7d', 'Precision', '#35689A'),
    ('recall_7d', 'Recall', '#398575'),
    ('f1_7d', 'F1-score', '#C58B52')

]):

    plt.bar(
        x + (i - 1) * w,
        validacion[col] * 100,
        width=w,
        label=label,
        color=color
    )

plt.xticks(
    x,
    validacion.modelo.map(nombres),
    rotation=10
)

plt.ylim(0, 100)
plt.ylabel('Porcentaje')
plt.title('Deteccion de casos criticos en siete dias')
plt.legend()
plt.tight_layout()

plt.savefig(
    F / '15_metricas_casos_criticos.png',
    dpi=300
)

plt.close()


# ============================================================
# 6. DISTRIBUCION DE ERRORES
# ============================================================

plt.figure(figsize=(11, 6))

plt.hist(
    evaluacion.error,
    bins=60,
    color='#35689A',
    edgecolor='white'
)

plt.axvline(
    0,
    color='black',
    linestyle='--'
)

plt.xlabel('Prediccion menos valor observado (dias)')
plt.ylabel('Cantidad de SKU')
plt.title('Distribucion de errores en evaluacion final')
plt.tight_layout()

plt.savefig(
    F / '16_distribucion_errores.png',
    dpi=300
)

plt.close()

estadisticas = evaluacion[
    ['error', 'error_absoluto']
].describe()

estadisticas.to_csv(
    M / 'estadisticas_errores.csv'
)

print("\nESTADISTICAS DE ERRORES")
print(estadisticas.to_string())


# ============================================================
# 7. VALORES OBSERVADOS VS PREDICHOS
# ============================================================

plt.figure(figsize=(9, 7))

hb = plt.hexbin(
    evaluacion.real,
    evaluacion.prediccion,
    gridsize=35,
    bins='log',
    cmap='Blues',
    mincnt=1
)

plt.colorbar(
    hb,
    label='Cantidad de SKU (escala logaritmica)'
)

plt.plot(
    [1, 31],
    [1, 31],
    color='#C58B52',
    linestyle='--',
    label='Prediccion ideal'
)

plt.xlabel('Tiempo objetivo observado (codigo 1-31)')
plt.ylabel('Tiempo objetivo estimado (codigo 1-31)')
plt.title('Valores observados frente a predicciones')
plt.legend()
plt.tight_layout()

plt.savefig(
    F / '17_real_vs_predicho.png',
    dpi=300
)

plt.close()


# ============================================================
# 8. MATRIZ DE CONFUSION
# ============================================================

real_critico = evaluacion.real <= 7
pred_critico = evaluacion.prediccion <= 7

cm = confusion_matrix(
    real_critico,
    pred_critico,
    labels=[False, True]
)

tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(8, 7))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        'No critico',
        'Critico'
    ]
).plot(
    ax=ax,
    cmap='Blues',
    values_format='d',
    colorbar=False
)

ax.set_xlabel('Clasificacion predicha')
ax.set_ylabel('Clasificacion observada')
ax.set_title('Matriz de confusion: horizonte de 7 dias')

plt.tight_layout()

plt.savefig(
    F / '18_matriz_confusion.png',
    dpi=300
)

plt.close()

pd.DataFrame(
    cm,
    index=['real_no_critico', 'real_critico'],
    columns=['pred_no_critico', 'pred_critico']
).to_csv(
    M / 'matriz_confusion_7d.csv'
)

print("\nMATRIZ DE CONFUSION")
print(f"Verdaderos negativos: {tn:,}")
print(f"Falsos positivos: {fp:,}")
print(f"Falsos negativos: {fn:,}")
print(f"Verdaderos positivos: {tp:,}")


# ============================================================
# 9. RENDIMIENTO POR MERCADO
# ============================================================

mercados = []

for site, grupo in evaluacion.groupby('site_id'):

    mercados.append(
        dict(
            mercado=site,
            **metricas(
                grupo.real,
                grupo.prediccion
            )
        )
    )

mercados = pd.DataFrame(mercados)

mercados.to_csv(
    M / 'metricas_por_mercado.csv',
    index=False
)

print("\nRENDIMIENTO POR MERCADO")
print(mercados.to_string(index=False))

plt.figure(figsize=(9, 6))

bars = plt.bar(
    mercados.mercado,
    mercados.mae,
    color='#35689A'
)

plt.bar_label(bars, fmt='%.2f', padding=4)
plt.ylim(0, mercados.mae.max() * 1.2)
plt.ylabel('MAE (dias)')
plt.title('Error absoluto medio por mercado')
plt.tight_layout()

plt.savefig(
    F / '19_mae_por_mercado.png',
    dpi=300
)

plt.close()


# ============================================================
# 10. RENDIMIENTO POR HORIZONTE
# ============================================================

evaluacion['horizonte_real'] = pd.cut(

    evaluacion.real,

    bins=[0, 7, 15, 30, 31],

    labels=[
        '1 a 7 dias',
        '8 a 15 dias',
        '16 a 30 dias',
        'No alcanzado en 30 dias'
    ]
)

horizontes = (
    evaluacion.groupby(
        'horizonte_real',
        observed=True
    )
    .agg(
        cantidad_sku=('sku', 'size'),
        mae=('error_absoluto', 'mean'),
        sesgo_medio=('error', 'mean')
    )
    .reset_index()
)

horizontes.to_csv(
    M / 'metricas_por_horizonte.csv',
    index=False
)

print("\nRENDIMIENTO POR HORIZONTE")
print(horizontes.to_string(index=False))

plt.figure(figsize=(11, 6))

bars = plt.bar(
    horizontes.horizonte_real.astype(str),
    horizontes.mae,
    color='#648CB6'
)

plt.bar_label(bars, fmt='%.2f', padding=4)
plt.ylim(0, horizontes.mae.max() * 1.2)
plt.xticks(rotation=15)
plt.ylabel('MAE (dias)')
plt.title('Error segun horizonte observado')
plt.tight_layout()

plt.savefig(
    F / '20_mae_por_horizonte.png',
    dpi=300
)

plt.close()


# ============================================================
# 11. IMPORTANCIA DE VARIABLES POR PERMUTACION
# ============================================================

if ganador != 'baseline':

    print(
        "\nCALCULANDO IMPORTANCIA DE VARIABLES",
        flush=True
    )

    datos = pd.read_parquet(
        P / 'dataset_modelado.parquet'
    )

    muestra = evaluacion[
        ['sku']
    ].sample(
        n=min(15000, len(evaluacion)),
        random_state=42
    )

    muestra = muestra.merge(
        datos,
        on='sku',
        validate='one_to_one'
    )

    modelo = joblib.load(
        MOD / f'{ganador}.joblib'
    )

    X = muestra[config['variables']]
    y = muestra.dias_objetivo

    with threadpool_limits(limits=2):

        importancia = permutation_importance(

            modelo,
            X,
            y,

            scoring='neg_mean_absolute_error',
            n_repeats=3,
            random_state=42,
            n_jobs=1
        )

    imp = pd.DataFrame({

        'variable': config['variables'],

        'importancia_media':
            importancia.importances_mean,

        'desviacion':
            importancia.importances_std

    }).sort_values(
        'importancia_media',
        ascending=False
    )

    imp.to_csv(
        M / 'importancia_variables.csv',
        index=False
    )

    print("\nIMPORTANCIA DE VARIABLES")
    print(imp.to_string(index=False))

    top = imp.head(15).sort_values(
        'importancia_media'
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        top.variable,
        top.importancia_media,
        xerr=top.desviacion,
        color='#398575',
        capsize=3
    )

    plt.xlabel('Incremento del MAE por permutacion')
    plt.title('Importancia predictiva de las variables')
    plt.tight_layout()

    plt.savefig(
        F / '21_importancia_variables.png',
        dpi=300
    )

    plt.close()


# ============================================================
# 12. INDICADORES DE APOYO A DECISIONES
# ============================================================

mae_base = comparacion.iloc[0].mae
mae_modelo = comparacion.iloc[1].mae

criticos_base = evaluacion.baseline <= 7

tp_base = int(
    (real_critico & criticos_base).sum()
)

resumen = {

    'modelo': ganador,

    'sku_evaluados': len(evaluacion),

    'mae_baseline': float(mae_base),

    'mae_modelo': float(mae_modelo),

    'reduccion_mae_porcentaje': float(
        (mae_base - mae_modelo) / mae_base * 100
    ),

    'criticos_observados': int(real_critico.sum()),

    'alertas_emitidas_modelo': int(pred_critico.sum()),

    'verdaderos_positivos': int(tp),

    'falsos_positivos': int(fp),

    'falsos_negativos': int(fn),

    'verdaderos_negativos': int(tn),

    'criticos_detectados_baseline': tp_base,

    'criticos_detectados_modelo': int(tp),

    'diferencia_criticos_detectados': int(tp - tp_base),

    'error_hasta_3_dias_porcentaje': float(
        (evaluacion.error_absoluto <= 3).mean() * 100
    ),

    'error_hasta_7_dias_porcentaje': float(
        (evaluacion.error_absoluto <= 7).mean() * 100
    ),

    'sesgo_medio': float(evaluacion.error.mean()),

    'tipo_evaluacion': (
        'Retrospectiva con stock simulado '
        'y ventas historicas observadas'
    )
}

(M / 'resumen_evaluacion.json').write_text(

    json.dumps(
        resumen,
        indent=4,
        ensure_ascii=False
    ),

    encoding='utf-8'
)

evaluacion.to_parquet(
    P / 'evaluacion_detallada.parquet',
    index=False
)

print("\nRESUMEN DE EVALUACION")

print(
    json.dumps(
        resumen,
        indent=4,
        ensure_ascii=False
    )
)

print("\n" + "=" * 65)
print("EVALUACION DE MODELOS FINALIZADA")
print("=" * 65, flush=True)
