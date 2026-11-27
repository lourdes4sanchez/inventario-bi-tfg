
"""Etapa 07: prediccion y priorizacion de inventarios."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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

print("=" * 65)
print("ETAPA 07 - PREDICCION Y PRIORIZACION")
print("=" * 65, flush=True)

inicio = time.perf_counter()


# ============================================================
# 2. CARGA DE DATOS Y MODELO
# ============================================================

df = pd.read_parquet(
    P / 'dataset_prediccion.parquet'
)

meta = pd.read_parquet(
    P / 'metadata_limpia.parquet',
    columns=['sku', 'item_id', 'item_title']
)

config = json.loads(
    (M / 'configuracion_modelado.json').read_text(
        encoding='utf-8'
    )
)

ganador = config['ganador']
variables = config['variables']

assert len(df) == 551472
assert df.sku.is_unique
assert df.target_stock.gt(0).all()
assert df.cobertura.between(0, 1).all()
assert set(variables).issubset(df.columns)

print(f"Modelo seleccionado: {ganador}")
print(f"SKU disponibles: {len(df):,}")
print(f"Variables utilizadas: {len(variables)}")

if ganador != 'baseline':

    modelo = joblib.load(
        MOD / f'{ganador}.joblib'
    )


# ============================================================
# 3. LINEA BASE
# ============================================================

def baseline(x):

    rate = x.ventas_media.to_numpy()
    stock = x.target_stock.to_numpy()

    pred = np.divide(
        stock,
        rate,
        out=np.full(len(x), 31.0),
        where=rate > 0
    )

    return np.clip(
        np.ceil(pred),
        1,
        31
    )


df['prediccion_baseline'] = baseline(df)

sin_historial = df.dias_observados.eq(0)

df.loc[
    sin_historial,
    'prediccion_baseline'
] = np.nan


# ============================================================
# 4. PREDICCION POR LOTES
# ============================================================

completos = df.cobertura.eq(1)

incompletos = (
    df.cobertura.lt(1)
    & df.dias_observados.gt(0)
)

df['dias_estimados'] = np.nan

df['metodo_prediccion'] = 'Sin estimacion'

df.loc[
    incompletos,
    'dias_estimados'
] = df.loc[
    incompletos,
    'prediccion_baseline'
]

df.loc[
    incompletos,
    'metodo_prediccion'
] = 'Baseline - historial incompleto'

indices = df.index[completos].to_numpy()

lote = 50000

print("\nGENERANDO PREDICCIONES", flush=True)

for i in range(0, len(indices), lote):

    ix = indices[i:i + lote]

    X = df.loc[ix, variables]

    if ganador == 'baseline':

        pred = baseline(df.loc[ix])

    else:

        with threadpool_limits(limits=2):

            pred = modelo.predict(X)

    df.loc[ix, 'dias_estimados'] = np.clip(
        pred,
        1,
        31
    )

    df.loc[
        ix,
        'metodo_prediccion'
    ] = ganador

    print(
        f"Procesados: "
        f"{min(i + lote, len(indices)):,}"
        f"/{len(indices):,}",
        flush=True
    )


# ============================================================
# 5. CALIDAD DEL HISTORIAL
# ============================================================

df['calidad_historial'] = np.select(

    [
        completos,
        incompletos
    ],

    [
        'Completo',
        'Incompleto'
    ],

    default='Sin historial'
)

df['requiere_revision_datos'] = (
    df.calidad_historial.ne('Completo')
).astype('int8')


# ============================================================
# 6. CLASIFICACION DE PRIORIDAD
# ============================================================

df['prioridad'] = np.select(

    [
        df.dias_estimados.le(7),

        df.dias_estimados.gt(7)
        & df.dias_estimados.le(15),

        df.dias_estimados.gt(15)
        & df.dias_estimados.le(30),

        df.dias_estimados.gt(30)
    ],

    [
        'Critica',
        'Alta',
        'Media',
        'Baja'
    ],

    default='Sin estimacion'
)

orden = {
    'Critica': 1,
    'Alta': 2,
    'Media': 3,
    'Baja': 4,
    'Sin estimacion': 5
}

df['orden_prioridad'] = (
    df.prioridad.map(orden)
)

acciones = {

    'Critica':
        'Revisar inventario y reposicion inmediata',

    'Alta':
        'Evaluar necesidades de reposicion',

    'Media':
        'Realizar seguimiento periodico',

    'Baja':
        'Mantener seguimiento habitual',

    'Sin estimacion':
        'Verificar disponibilidad de datos'
}

df['accion_sugerida'] = (
    df.prioridad.map(acciones)
)

df['alerta_critica'] = (
    df.prioridad.eq('Critica')
).astype('int8')

df['alerta_baseline'] = (
    df.prediccion_baseline.le(7)
).astype('int8')

df['diferencia_baseline'] = (
    df.dias_estimados
    - df.prediccion_baseline
)


# ============================================================
# 7. INCORPORACION DE DATOS DESCRIPTIVOS
# ============================================================

df = df.merge(

    meta,

    on='sku',

    how='left',

    validate='one_to_one'
)

df['fecha_corte'] = '2021-03-31'
df['inicio_horizonte'] = '2021-04-01'
df['fin_horizonte'] = '2021-04-30'

df['mercado'] = df.site_id.map({

    'MLA': 'Argentina',

    'MLB': 'Brasil',

    'MLM': 'Mexico'

}).fillna('Otro')


# ============================================================
# 8. VALIDACION DE RESULTADOS
# ============================================================

assert len(df) == 551472
assert df.sku.is_unique
assert df.item_id.notna().all()

assert df.loc[
    ~sin_historial.to_numpy(),
    'dias_estimados'
].between(1, 31).all()

assert df.prioridad.notna().all()

assert df.orden_prioridad.between(
    1,
    5
).all()

assert df.loc[
    df.calidad_historial.eq('Incompleto'),
    'metodo_prediccion'
].eq(
    'Baseline - historial incompleto'
).all()

df = df.sort_values(

    [
        'orden_prioridad',
        'dias_estimados',
        'sku'
    ],

    ascending=[
        True,
        True,
        True
    ]

).reset_index(drop=True)


# ============================================================
# 9. EXPORTACION DEL DATASET FINAL
# ============================================================

columnas = [

    'sku',
    'item_id',
    'item_title',
    'site_id',
    'mercado',
    'item_domain_id',

    'target_stock',
    'ventas_totales',
    'ventas_media',
    'ventas_7d',
    'ventas_14d',
    'dias_desde_ultima_venta',
    'tendencia_ventas',

    'dias_observados',
    'cobertura',
    'calidad_historial',
    'requiere_revision_datos',

    'dias_estimados',
    'prediccion_baseline',
    'diferencia_baseline',
    'metodo_prediccion',

    'prioridad',
    'orden_prioridad',
    'alerta_critica',
    'alerta_baseline',
    'accion_sugerida',

    'fecha_corte',
    'inicio_horizonte',
    'fin_horizonte'
]

final = df[columnas].copy()

final.to_parquet(

    P / 'predicciones_inventarios.parquet',

    index=False
)

final.head(1000).to_csv(

    M / 'muestra_predicciones_priorizadas.csv',

    index=False,

    encoding='utf-8-sig'
)

print(
    "\nDataset final guardado correctamente",
    flush=True
)


# ============================================================
# 10. DISTRIBUCION POR PRIORIDAD
# ============================================================

prioridades = (

    final.groupby(
        'prioridad',
        observed=True
    )

    .agg(

        cantidad_sku=('sku', 'size'),

        stock_objetivo_total=(
            'target_stock',
            'sum'
        ),

        dias_estimados_promedio=(
            'dias_estimados',
            'mean'
        )

    )

    .reindex(list(orden))

    .reset_index()
)

prioridades['cantidad_sku'] = (

    prioridades.cantidad_sku

    .fillna(0)

    .astype(int)
)

prioridades['porcentaje'] = (

    prioridades.cantidad_sku

    / len(final)

    * 100
)

prioridades.to_csv(

    M / 'predicciones_por_prioridad.csv',

    index=False
)

print("\nDISTRIBUCION POR PRIORIDAD")
print(prioridades.to_string(index=False))


# ============================================================
# 11. DISTRIBUCION POR MERCADO
# ============================================================

mercados = (

    final.groupby(

        ['mercado', 'prioridad'],

        observed=True

    )

    .agg(

        cantidad_sku=('sku', 'size'),

        stock_objetivo_total=(
            'target_stock',
            'sum'
        )

    )

    .reset_index()
)

mercados.to_csv(

    M / 'predicciones_por_mercado.csv',

    index=False
)

print("\nDISTRIBUCION POR MERCADO")
print(mercados.to_string(index=False))


# ============================================================
# 12. CALIDAD Y METODO DE PREDICCION
# ============================================================

calidad = (

    final.groupby(

        [
            'calidad_historial',
            'metodo_prediccion'
        ],

        observed=True

    )

    .agg(

        cantidad_sku=('sku', 'size'),

        alertas_criticas=(
            'alerta_critica',
            'sum'
        )

    )

    .reset_index()
)

calidad.to_csv(

    M / 'calidad_predicciones.csv',

    index=False
)

print("\nCALIDAD DE PREDICCIONES")
print(calidad.to_string(index=False))


# ============================================================
# 13. CATEGORIAS CON MAYOR CANTIDAD DE ALERTAS
# ============================================================

categorias = (

    final.loc[
        final.alerta_critica.eq(1)
    ]

    .groupby(

        ['site_id', 'item_domain_id'],

        observed=True

    )

    .agg(

        cantidad_criticos=('sku', 'size'),

        stock_objetivo_total=(
            'target_stock',
            'sum'
        )

    )

    .reset_index()

    .sort_values(

        'cantidad_criticos',

        ascending=False
    )
)

categorias.to_csv(

    M / 'categorias_criticas.csv',

    index=False
)


# ============================================================
# 14. GRAFICO DE PRIORIDADES
# ============================================================

colores = {

    'Critica': '#C44747',

    'Alta': '#D68A35',

    'Media': '#C3A33A',

    'Baja': '#398575',

    'Sin estimacion': '#9399A2'
}

plt.figure(figsize=(11, 6))

bars = plt.bar(

    prioridades.prioridad,

    prioridades.cantidad_sku,

    color=prioridades.prioridad.map(colores)
)

plt.bar_label(

    bars,

    fmt='%d',

    padding=4
)

plt.ylim(

    0,

    prioridades.cantidad_sku.max() * 1.2
)

plt.ylabel('Cantidad de SKU')

plt.title(
    'Distribucion de SKU por nivel de prioridad'
)

plt.tight_layout()

plt.savefig(

    F / '22_distribucion_prioridades.png',

    dpi=300
)

plt.close()


# ============================================================
# 15. PRIORIDADES POR MERCADO
# ============================================================

tabla = pd.crosstab(

    final.mercado,

    final.prioridad

).reindex(

    columns=list(orden),

    fill_value=0
)

tabla.plot(

    kind='bar',

    stacked=True,

    figsize=(11, 7),

    color=[colores[c] for c in tabla.columns]
)

plt.ylabel('Cantidad de SKU')

plt.xlabel('Mercado')

plt.title(
    'Distribucion de prioridades por mercado'
)

plt.xticks(rotation=0)

plt.legend(title='Prioridad')

plt.tight_layout()

plt.savefig(

    F / '23_prioridades_por_mercado.png',

    dpi=300
)

plt.close()


# ============================================================
# 16. DISTRIBUCION DE DIAS ESTIMADOS
# ============================================================

plt.figure(figsize=(11, 6))

plt.hist(

    final.dias_estimados.dropna(),

    bins=30,

    range=(1, 31),

    color='#35689A',

    edgecolor='white'
)

for limite in [7, 15, 30]:

    plt.axvline(

        limite,

        color='#C44747',

        linestyle='--',

        alpha=0.7
    )

plt.xlabel(
    'Tiempo objetivo estimado (escala 1-31)'
)

plt.ylabel('Cantidad de SKU')

plt.title(
    'Distribucion del tiempo objetivo estimado'
)

plt.tight_layout()

plt.savefig(

    F / '24_distribucion_predicciones.png',

    dpi=300
)

plt.close()


# ============================================================
# 17. RESUMEN FINAL
# ============================================================

resumen = {

    'modelo_seleccionado': ganador,

    'sku_totales': len(final),

    'sku_con_estimacion': int(
        final.dias_estimados.notna().sum()
    ),

    'sku_historial_completo': int(
        final.calidad_historial.eq(
            'Completo'
        ).sum()
    ),

    'sku_historial_incompleto': int(
        final.calidad_historial.eq(
            'Incompleto'
        ).sum()
    ),

    'sku_sin_historial': int(
        final.calidad_historial.eq(
            'Sin historial'
        ).sum()
    ),

    'stock_objetivo_total': int(
        final.target_stock.sum()
    ),

    'dias_estimados_promedio': float(
        final.dias_estimados.mean()
    ),

    'alertas_criticas_sistema': int(
        final.alerta_critica.sum()
    ),

    'alertas_criticas_baseline': int(
        final.alerta_baseline.sum()
    ),

    'prioridades': {

        p: int(
            final.prioridad.eq(p).sum()
        )

        for p in orden
    },

    'fecha_corte': '2021-03-31',

    'horizonte': (
        '2021-04-01 a 2021-04-30'
    ),

    'tratamiento_historial_incompleto': (
        'Baseline con advertencia de calidad; '
        'rendimiento no validado en este grupo'
    ),

    'limitacion': (
        'Predicciones sin etiquetas reales '
        'de abril disponibles'
    ),

    'segundos_ejecucion': float(
        time.perf_counter() - inicio
    )
}

(M / 'resumen_predicciones.json').write_text(

    json.dumps(

        resumen,

        indent=4,

        ensure_ascii=False
    ),

    encoding='utf-8'
)

print("\nRESUMEN DE PREDICCIONES")

print(

    json.dumps(

        resumen,

        indent=4,

        ensure_ascii=False
    )
)

print("\n" + "=" * 65)

print("PREDICCION Y PRIORIZACION FINALIZADA")

print("=" * 65, flush=True)
