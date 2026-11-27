
"""
Trabajo Final de Grado
Licenciatura en Ciencia de Datos
Universidad Siglo 21

Proyecto:
Sistema de Analítica Predictiva para la Gestión
de Inventarios en Mercado Libre.

Etapa 01: Auditoría inicial de datos.
"""

from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import json
import sys

# ==================================================
# 1. CONFIGURACIÓN DE RUTAS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "outputs" / "metrics"

OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = RAW / "meli_train_data.parquet"
TEST_PATH = RAW / "meli_test_data.csv"
METADATA_PATH = RAW / "items_static_metadata.jl"

resumen = []


# ==================================================
# 2. FUNCIONES DE AUDITORÍA
# ==================================================

def auditar_dataframe(df, nombre):

    print("\n" + "=" * 70)
    print(f"AUDITORÍA: {nombre}")
    print("=" * 70)

    print(f"Filas: {len(df):,}")
    print(f"Columnas: {len(df.columns)}")

    memoria = df.memory_usage(deep=True).sum() / 1024**2

    print(f"Memoria utilizada: {memoria:.2f} MB")

    print("\nCOLUMNAS:")
    print(df.columns.tolist())

    print("\nPRIMEROS CINCO REGISTROS:")
    print(df.head().to_string(index=False))

    print("\nTIPOS DE DATOS:")
    print(df.dtypes)

    nulos = df.isna().sum()

    auditoria = pd.DataFrame({
        "variable": df.columns,
        "tipo_dato": df.dtypes.astype(str).values,
        "valores_nulos": nulos.values,
        "porcentaje_nulos": (
            nulos.values / max(len(df), 1) * 100
        ).round(4)
    })

    print("\nCALIDAD DE DATOS:")
    print(auditoria.to_string(index=False))

    auditoria.to_csv(
        OUTPUT / f"{nombre}_auditoria_columnas.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Algunas columnas pueden contener listas o diccionarios.
    try:
        duplicados = int(df.duplicated().sum())
    except TypeError:
        duplicados = None

    print(f"\nRegistros duplicados: {duplicados}")

    sku_unicos = None

    if "sku" in df.columns:
        sku_unicos = int(df["sku"].nunique())
        print(f"SKU únicos: {sku_unicos:,}")

    numericas = df.select_dtypes(include=np.number)

    if not numericas.empty:

        estadisticas = numericas.describe().T

        print("\nESTADÍSTICAS DESCRIPTIVAS:")
        print(estadisticas)

        estadisticas.to_csv(
            OUTPUT / f"{nombre}_estadisticas.csv",
            encoding="utf-8-sig"
        )

    for columna in df.columns:

        if any(
            palabra in columna.lower()
            for palabra in ["date", "fecha", "timestamp"]
        ):

            fechas = pd.to_datetime(
                df[columna],
                errors="coerce"
            )

            print(f"\nPERÍODO TEMPORAL: {columna}")
            print(f"Fecha mínima: {fechas.min()}")
            print(f"Fecha máxima: {fechas.max()}")

    resumen.append({
        "archivo": nombre,
        "filas": len(df),
        "columnas": len(df.columns),
        "memoria_mb": round(memoria, 2),
        "duplicados": duplicados,
        "sku_unicos": sku_unicos
    })


# ==================================================
# 3. VERIFICACIÓN DE ARCHIVOS
# ==================================================

print("=" * 70)
print("AUDITORÍA INICIAL - MERCADO LIBRE")
print("=" * 70)

print(f"Fecha de ejecución: {datetime.now()}")
print(f"Versión de Python: {sys.version}")
print(f"Versión de Pandas: {pd.__version__}")

for archivo in [TRAIN_PATH, TEST_PATH, METADATA_PATH]:

    if not archivo.exists():
        raise FileNotFoundError(archivo)

    tamano = archivo.stat().st_size / 1024**2

    print(f"\nArchivo: {archivo.name}")
    print(f"Tamaño: {tamano:.2f} MiB")


# ==================================================
# 4. AUDITORÍA DEL ARCHIVO DE ENTRENAMIENTO
# ==================================================

print("\nLeyendo estructura del archivo Parquet...")

parquet = pq.ParquetFile(TRAIN_PATH)

print(f"Filas según Parquet: {parquet.metadata.num_rows:,}")
print(f"Grupos de filas: {parquet.num_row_groups}")
print("\nESQUEMA ORIGINAL:")
print(parquet.schema)

print("\nCargando datos históricos...")

train = pd.read_parquet(TRAIN_PATH)

auditar_dataframe(train, "train")

sku_train = (
    set(train["sku"].dropna().unique())
    if "sku" in train.columns else set()
)

del train


# ==================================================
# 5. AUDITORÍA DEL ARCHIVO DE PRUEBA
# ==================================================

print("\nCargando archivo de prueba...")

test = pd.read_csv(TEST_PATH)

auditar_dataframe(test, "test")

sku_test = (
    set(test["sku"].dropna().unique())
    if "sku" in test.columns else set()
)

del test


# ==================================================
# 6. AUDITORÍA DE METADATOS
# ==================================================

print("\nCargando metadatos de productos...")

metadata = pd.read_json(
    METADATA_PATH,
    lines=True
)

auditar_dataframe(metadata, "metadata")

sku_metadata = (
    set(metadata["sku"].dropna().unique())
    if "sku" in metadata.columns else set()
)

del metadata


# ==================================================
# 7. RELACIÓN ENTRE ARCHIVOS
# ==================================================

print("\n" + "=" * 70)
print("RELACIÓN ENTRE CONJUNTOS DE DATOS")
print("=" * 70)

relaciones = {
    "sku_train": len(sku_train),
    "sku_test": len(sku_test),
    "sku_metadata": len(sku_metadata),
    "coincidencias_train_test": len(
        sku_train & sku_test
    ),
    "coincidencias_train_metadata": len(
        sku_train & sku_metadata
    ),
    "coincidencias_test_metadata": len(
        sku_test & sku_metadata
    ),
    "sku_test_sin_historial": len(
        sku_test - sku_train
    )
}

for clave, valor in relaciones.items():
    print(f"{clave}: {valor:,}")


# ==================================================
# 8. EXPORTACIÓN DE RESULTADOS
# ==================================================

pd.DataFrame(resumen).to_csv(
    OUTPUT / "resumen_auditoria.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    OUTPUT / "relaciones_sku.json",
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        relaciones,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 70)
print("AUDITORÍA FINALIZADA CORRECTAMENTE")
print(f"Resultados guardados en: {OUTPUT}")
print("=" * 70)

