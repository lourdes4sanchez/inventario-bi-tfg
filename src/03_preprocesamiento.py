
"""
Trabajo Final de Grado
Universidad Siglo 21
Licenciatura en Ciencia de Datos

Sistema de Analítica Predictiva para la
Gestión de Inventarios en Mercado Libre.

Etapa 03: Validación y preprocesamiento.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import json

# ==================================================
# 1. CONFIGURACIÓN
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "outputs" / "metrics"

PROCESSED.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)

INICIO = pd.Timestamp("2021-02-01")
FIN = pd.Timestamp("2021-03-31")

DIAS = (FIN - INICIO).days + 1

print("=" * 65)
print("ETAPA 03 - VALIDACION Y PREPROCESAMIENTO")
print("=" * 65)

# ==================================================
# 2. CARGA DE DATOS COMPLEMENTARIOS
# ==================================================

metadata = pd.read_json(
    RAW / "items_static_metadata.jl",
    lines=True
)

test = pd.read_csv(
    RAW / "meli_test_data.csv"
)

assert metadata["sku"].is_unique
assert test["sku"].is_unique
assert metadata["sku"].notna().all()
assert test["sku"].notna().all()
assert (test["target_stock"] > 0).all()

assert test["sku"].isin(metadata["sku"]).all()

sku_index = pd.Index(
    metadata["sku"].sort_values().to_numpy()
)

N_SKU = len(sku_index)

print(f"\nSKU registrados: {N_SKU:,}")
print(f"Dias calendario: {DIAS}")

# ==================================================
# 3. MATRIZ DE COBERTURA TEMPORAL
# ==================================================

# Cada fila representa un SKU.
# Cada columna representa un dia calendario.
# El valor indica la cantidad de observaciones.

cobertura = np.zeros(
    (N_SKU, DIAS),
    dtype=np.int32
)

ventas = np.zeros(
    (N_SKU, DIAS),
    dtype=np.int64
)

actividad = np.zeros(
    (N_SKU, DIAS),
    dtype=np.float32
)

controles = {
    "filas_procesadas": 0,
    "sku_desconocidos": 0,
    "fechas_invalidas": 0,
    "ventas_negativas": 0,
    "precios_invalidos": 0,
    "actividad_invalida": 0,
    "precios_extremos": 0
}

anomalias_precio = []

# ==================================================
# 4. LECTURA POR BLOQUES
# ==================================================

parquet = pq.ParquetFile(
    RAW / "meli_train_data.parquet"
)

columnas = [
    "sku",
    "date",
    "sold_quantity",
    "current_price",
    "currency",
    "minutes_active"
]

for numero, batch in enumerate(
    parquet.iter_batches(
        batch_size=500_000,
        columns=columnas
    ),
    start=1
):

    df = batch.to_pandas()

    controles["filas_procesadas"] += len(df)

    fechas = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    dias = (fechas - INICIO).dt.days

    posiciones = sku_index.get_indexer(
        df["sku"]
    )

    sku_invalidos = posiciones < 0

    fechas_invalidas = (
        dias.isna() |
        (dias < 0) |
        (dias >= DIAS)
    )

    controles["sku_desconocidos"] += int(
        sku_invalidos.sum()
    )

    controles["fechas_invalidas"] += int(
        fechas_invalidas.sum()
    )

    controles["ventas_negativas"] += int(
        (df["sold_quantity"] < 0).sum()
    )

    controles["precios_invalidos"] += int(
        (
            ~np.isfinite(df["current_price"]) |
            (df["current_price"] <= 0)
        ).sum()
    )

    controles["actividad_invalida"] += int(
        (
            ~np.isfinite(df["minutes_active"]) |
            (df["minutes_active"] < 0) |
            (df["minutes_active"] > 1440)
        ).sum()
    )

    extremos = df["current_price"] >= 100_000_000

    controles["precios_extremos"] += int(
        extremos.sum()
    )

    if extremos.any():

        anomalias_precio.append(
            df.loc[
                extremos,
                [
                    "sku",
                    "date",
                    "current_price",
                    "currency",
                    "sold_quantity",
                    "minutes_active"
                ]
            ].copy()
        )

    validos = (
        ~sku_invalidos &
        ~fechas_invalidas.to_numpy()
    )

    filas = posiciones[validos]

    columnas_dia = (
        dias[validos]
        .to_numpy(dtype=np.int64)
    )

    np.add.at(
        cobertura,
        (filas, columnas_dia),
        1
    )

    np.add.at(
        ventas,
        (filas, columnas_dia),
        df.loc[
            validos,
            "sold_quantity"
        ].to_numpy(dtype=np.int64)
    )

    np.add.at(
        actividad,
        (filas, columnas_dia),
        df.loc[
            validos,
            "minutes_active"
        ].to_numpy(dtype=np.float32)
    )

    print(
        f"Bloque {numero:03d} | "
        f"Filas: {controles['filas_procesadas']:,}"
    )

# ==================================================
# 5. VALIDACIÓN DE CLAVES
# ==================================================

observado = cobertura > 0

controles["claves_sku_fecha_repetidas"] = int(
    (cobertura > 1).sum()
)

controles["registros_excedentes_por_clave"] = int(
    cobertura.sum(dtype=np.int64)
    - observado.sum()
)

controles["combinaciones_sku_fecha_observadas"] = int(
    observado.sum()
)

controles["combinaciones_sku_fecha_ausentes"] = int(
    (~observado).sum()
)

# ==================================================
# 6. COBERTURA POR MES
# ==================================================

dias_febrero = 28

observado_febrero = observado[:, :dias_febrero]

observado_marzo = observado[:, dias_febrero:]

dias_obs_febrero = observado_febrero.sum(axis=1)

dias_obs_marzo = observado_marzo.sum(axis=1)

dias_obs_total = observado.sum(axis=1)

resumen_sku = pd.DataFrame({

    "sku": sku_index.to_numpy(),

    "dias_observados_febrero": dias_obs_febrero,

    "dias_observados_marzo": dias_obs_marzo,

    "dias_observados_total": dias_obs_total,

    "ventas_febrero": ventas[:, :28].sum(axis=1),

    "ventas_marzo": ventas[:, 28:].sum(axis=1),

    "ventas_totales": ventas.sum(axis=1),

    "minutos_activos_febrero": (
        actividad[:, :28].sum(axis=1)
    ),

    "minutos_activos_marzo": (
        actividad[:, 28:].sum(axis=1)
    )

})

resumen_sku["cobertura_porcentaje"] = (
    resumen_sku["dias_observados_total"]
    / DIAS * 100
)

controles["sku_con_registros_febrero"] = int(
    (dias_obs_febrero > 0).sum()
)

controles["sku_con_registros_marzo"] = int(
    (dias_obs_marzo > 0).sum()
)

controles["sku_presentes_ambos_meses"] = int(
    (
        (dias_obs_febrero > 0) &
        (dias_obs_marzo > 0)
    ).sum()
)

controles["sku_febrero_completo"] = int(
    (dias_obs_febrero == 28).sum()
)

controles["sku_marzo_completo"] = int(
    (dias_obs_marzo == 31).sum()
)

controles["sku_periodo_completo"] = int(
    (dias_obs_total == 59).sum()
)

controles["sku_periodo_incompleto"] = int(
    (dias_obs_total < 59).sum()
)

controles["ventas_totales_reconstruidas"] = int(
    ventas.sum()
)

# ==================================================
# 7. COBERTURA DEL CONJUNTO DE PRUEBA
# ==================================================

test_cobertura = test.merge(
    resumen_sku,
    on="sku",
    how="left",
    validate="one_to_one"
)

controles["sku_test_periodo_completo"] = int(
    (
        test_cobertura["dias_observados_total"]
        == 59
    ).sum()
)

controles["sku_test_con_registros_ambos_meses"] = int(
    (
        (
            test_cobertura["dias_observados_febrero"]
            > 0
        ) &
        (
            test_cobertura["dias_observados_marzo"]
            > 0
        )
    ).sum()
)

# ==================================================
# 8. EXPORTACIÓN DE CONTROLES
# ==================================================

with open(
    METRICS / "controles_preprocesamiento.json",
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        controles,
        archivo,
        indent=4,
        ensure_ascii=False
    )

if anomalias_precio:

    pd.concat(
        anomalias_precio,
        ignore_index=True
    ).to_csv(
        METRICS / "anomalias_precio.csv",
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# 9. VERIFICACIÓN DE INTEGRIDAD
# ==================================================

print("\n" + "=" * 65)
print("RESULTADOS DE VALIDACION")
print("=" * 65)

for clave, valor in controles.items():
    print(f"{clave}: {valor:,}")

assert controles["filas_procesadas"] == (
    parquet.metadata.num_rows
)

assert controles["sku_desconocidos"] == 0
assert controles["fechas_invalidas"] == 0
assert controles["ventas_negativas"] == 0
assert controles["precios_invalidos"] == 0
assert controles["actividad_invalida"] == 0
assert controles["claves_sku_fecha_repetidas"] == 0

assert controles["ventas_totales_reconstruidas"] == (
    37_287_192
)

# ==================================================
# 10. PREPROCESAMIENTO DE METADATOS
# ==================================================

metadata_limpia = metadata[
    [
        "sku",
        "item_id",
        "item_title",
        "site_id",
        "item_domain_id"
    ]
].copy()

metadata_limpia["item_domain_id"] = (
    metadata_limpia["item_domain_id"]
    .fillna("DESCONOCIDO")
)

metadata_limpia.to_parquet(
    PROCESSED / "metadata_limpia.parquet",
    index=False
)

# ==================================================
# 11. EXPORTACIÓN DE MATRICES
# ==================================================

# Se conserva la mascara de observaciones.
# Un dia ausente NO equivale a un dia sin ventas.

np.savez_compressed(
    PROCESSED / "historial_diario.npz",
    sku=sku_index.to_numpy(),
    ventas=ventas,
    actividad=actividad,
    observado=observado,
    fechas=pd.date_range(
        INICIO,
        FIN
    ).to_numpy(dtype="datetime64[D]")
)

resumen_sku.to_parquet(
    PROCESSED / "resumen_temporal_sku.parquet",
    index=False
)

test_cobertura.to_parquet(
    PROCESSED / "test_cobertura.parquet",
    index=False
)

distribucion_cobertura = (
    resumen_sku["dias_observados_total"]
    .value_counts()
    .sort_index()
)

distribucion_cobertura.to_csv(
    METRICS / "distribucion_cobertura.csv"
)

print("\nDISTRIBUCION DE DIAS OBSERVADOS:")
print(distribucion_cobertura)

print("\nESTADISTICAS DE COBERTURA:")
print(
    resumen_sku[
        [
            "dias_observados_febrero",
            "dias_observados_marzo",
            "dias_observados_total",
            "cobertura_porcentaje"
        ]
    ].describe()
)

print("\n" + "=" * 65)
print("PREPROCESAMIENTO FINALIZADO CORRECTAMENTE")
print(f"Datos procesados: {PROCESSED}")
print(f"Controles guardados: {METRICS}")
print("=" * 65)
