
"""
Trabajo Final de Grado
Universidad Siglo 21
Licenciatura en Ciencia de Datos

Sistema de Analítica Predictiva para la
Gestión de Inventarios en Mercado Libre.

Etapa 02: Análisis exploratorio de datos.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ==================================================
# 1. CONFIGURACIÓN
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "outputs" / "figures"
METRICS = ROOT / "outputs" / "metrics"

FIGURES.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def guardar_grafico(nombre):
    plt.tight_layout()
    plt.savefig(
        FIGURES / nombre,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


print("=" * 65)
print("ETAPA 02 - ANÁLISIS EXPLORATORIO")
print("=" * 65)

# ==================================================
# 2. CARGA DE METADATOS Y DATOS DE PRUEBA
# ==================================================

metadata = pd.read_json(
    RAW / "items_static_metadata.jl",
    lines=True
)

test = pd.read_csv(
    RAW / "meli_test_data.csv"
)

# ==================================================
# 3. DISTRIBUCIÓN GEOGRÁFICA
# ==================================================

mercados = metadata["site_id"].value_counts()

print("\nPRODUCTOS POR MERCADO:")
print(mercados)

mercados.to_csv(
    METRICS / "productos_por_mercado.csv"
)

mercados.plot(
    kind="bar",
    color="#35689A"
)

plt.title("Distribución de SKU por mercado")
plt.xlabel("Mercado")
plt.ylabel("Cantidad de SKU")
plt.xticks(rotation=0)

guardar_grafico("01_productos_por_mercado.png")

# ==================================================
# 4. PRINCIPALES CATEGORÍAS
# ==================================================

categorias = (
    metadata["item_domain_id"]
    .value_counts()
    .head(15)
)

categorias.to_csv(
    METRICS / "principales_categorias.csv"
)

categorias.sort_values().plot(
    kind="barh",
    color="#35689A"
)

plt.title("Quince categorías con mayor cantidad de SKU")
plt.xlabel("Cantidad de SKU")
plt.ylabel("Categoría")

guardar_grafico("02_principales_categorias.png")

# ==================================================
# 5. VALORES FALTANTES
# ==================================================

nulos = (
    metadata.isna().mean() * 100
).sort_values()

nulos.to_csv(
    METRICS / "nulos_metadata.csv"
)

nulos.plot(
    kind="barh",
    color="#C58B52"
)

plt.title("Valores faltantes en metadatos")
plt.xlabel("Porcentaje de valores faltantes")
plt.xlim(0, 100)

guardar_grafico("03_valores_faltantes.png")

# ==================================================
# 6. DISTRIBUCIÓN DEL STOCK OBJETIVO
# ==================================================

print("\nESTADÍSTICAS DEL STOCK OBJETIVO:")
print(test["target_stock"].describe())

test["target_stock"].describe().to_csv(
    METRICS / "stock_objetivo_estadisticas.csv"
)

plt.hist(
    np.log1p(test["target_stock"]),
    bins=50,
    color="#35689A",
    edgecolor="white"
)

plt.title("Distribución del stock objetivo")
plt.xlabel("Logaritmo natural de (1 + stock objetivo)")
plt.ylabel("Frecuencia")

guardar_grafico("04_distribucion_stock.png")

# ==================================================
# 7. STOCK OBJETIVO POR MERCADO
# ==================================================

test_metadata = test.merge(
    metadata[["sku", "site_id"]],
    on="sku",
    how="left",
    validate="one_to_one"
)

stock_mercado = (
    test_metadata.groupby("site_id")["target_stock"]
    .agg(["count", "mean", "median", "min", "max"])
)

print("\nSTOCK OBJETIVO POR MERCADO:")
print(stock_mercado)

stock_mercado.to_csv(
    METRICS / "stock_por_mercado.csv"
)

stock_mercado["median"].plot(
    kind="bar",
    color="#528F83"
)

plt.title("Mediana del stock objetivo por mercado")
plt.xlabel("Mercado")
plt.ylabel("Unidades")
plt.xticks(rotation=0)

guardar_grafico("05_stock_por_mercado.png")

# ==================================================
# 8. PROCESAMIENTO HISTÓRICO POR BLOQUES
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
    "listing_type",
    "shipping_logistic_type",
    "shipping_payment",
    "minutes_active"
]

ventas_diarias = []
actividad_diaria = []
ventas_sku = []
ventas_mercado = []
resumen_precios = []

frecuencias = {
    "currency": {},
    "listing_type": {},
    "shipping_logistic_type": {},
    "shipping_payment": {}
}

controles = {
    "filas_procesadas": 0,
    "ventas_cero": 0,
    "ventas_negativas": 0,
    "precios_no_positivos": 0,
    "precios_mayores_100_millones": 0,
    "minutos_fuera_rango": 0
}

sku_mercado = metadata.set_index("sku")["site_id"]

print("\nProcesando ventas históricas por bloques...")

for numero, batch in enumerate(
    parquet.iter_batches(
        batch_size=500_000,
        columns=columnas
    ),
    start=1
):

    df = batch.to_pandas()

    controles["filas_procesadas"] += len(df)

    controles["ventas_cero"] += int(
        (df["sold_quantity"] == 0).sum()
    )

    controles["ventas_negativas"] += int(
        (df["sold_quantity"] < 0).sum()
    )

    controles["precios_no_positivos"] += int(
        (df["current_price"] <= 0).sum()
    )

    controles["precios_mayores_100_millones"] += int(
        (df["current_price"] >= 100_000_000).sum()
    )

    controles["minutos_fuera_rango"] += int(
        (
            (df["minutes_active"] < 0) |
            (df["minutes_active"] > 1440)
        ).sum()
    )

    ventas_diarias.append(
        df.groupby("date")["sold_quantity"].sum()
    )

    actividad_diaria.append(
        df.groupby("date")["minutes_active"]
        .agg(["sum", "count"])
    )

    ventas_sku.append(
        df.groupby("sku")["sold_quantity"].sum()
    )

    df["site_id"] = df["sku"].map(sku_mercado)

    ventas_mercado.append(
        df.groupby(
            ["date", "site_id"]
        )["sold_quantity"].sum()
    )

    resumen_precios.append(
        df.groupby("currency")["current_price"]
        .agg(["count", "sum", "min", "max"])
    )

    for columna in frecuencias:

        conteos = df[columna].value_counts()

        for categoria, cantidad in conteos.items():

            frecuencias[columna][categoria] = (
                frecuencias[columna].get(categoria, 0)
                + int(cantidad)
            )

    print(
        f"Bloque {numero:03d} | "
        f"Filas procesadas: "
        f"{controles['filas_procesadas']:,}"
    )

# ==================================================
# 9. CONSOLIDACIÓN DE RESULTADOS
# ==================================================

serie_ventas = (
    pd.concat(ventas_diarias)
    .groupby(level=0)
    .sum()
    .sort_index()
)

serie_ventas.index = pd.to_datetime(
    serie_ventas.index
)

serie_ventas.to_csv(
    METRICS / "ventas_diarias.csv"
)

actividad = (
    pd.concat(actividad_diaria)
    .groupby(level=0)
    .sum()
    .sort_index()
)

actividad["media_minutos"] = (
    actividad["sum"] / actividad["count"]
)

actividad.to_csv(
    METRICS / "actividad_diaria.csv"
)

ventas_por_sku = (
    pd.concat(ventas_sku)
    .groupby(level=0)
    .sum()
)

ventas_por_sku.to_csv(
    METRICS / "ventas_acumuladas_sku.csv"
)

ventas_por_mercado = (
    pd.concat(ventas_mercado)
    .groupby(level=[0, 1])
    .sum()
    .unstack(fill_value=0)
)

ventas_por_mercado.index = pd.to_datetime(
    ventas_por_mercado.index
)

ventas_por_mercado.to_csv(
    METRICS / "ventas_diarias_mercado.csv"
)

precios = (
    pd.concat(resumen_precios)
    .groupby(level=0)
    .agg({
        "count": "sum",
        "sum": "sum",
        "min": "min",
        "max": "max"
    })
)

precios["mean"] = (
    precios["sum"] / precios["count"]
)

precios.to_csv(
    METRICS / "precios_por_moneda.csv"
)

# ==================================================
# 10. EVOLUCIÓN TEMPORAL DE VENTAS
# ==================================================

plt.plot(
    serie_ventas.index,
    serie_ventas.values,
    color="#35689A",
    label="Ventas diarias"
)

plt.plot(
    serie_ventas.index,
    serie_ventas.rolling(7).mean(),
    color="#C58B52",
    label="Media móvil de 7 días"
)

plt.title("Evolución temporal de las ventas")
plt.xlabel("Fecha")
plt.ylabel("Unidades vendidas")
plt.legend()
plt.xticks(rotation=30)

guardar_grafico("06_evolucion_ventas.png")

# ==================================================
# 11. VENTAS POR MERCADO
# ==================================================

ventas_por_mercado.plot(
    figsize=(11, 6)
)

plt.title("Evolución de ventas por mercado")
plt.xlabel("Fecha")
plt.ylabel("Unidades vendidas")
plt.xticks(rotation=30)

guardar_grafico("07_ventas_por_mercado.png")

# ==================================================
# 12. DISTRIBUCIÓN DE VENTAS ACUMULADAS
# ==================================================

plt.hist(
    np.log1p(
        ventas_por_sku[ventas_por_sku >= 0]
    ),
    bins=60,
    color="#35689A",
    edgecolor="white"
)

plt.title("Distribución de ventas acumuladas por SKU")
plt.xlabel("Logaritmo natural de (1 + ventas)")
plt.ylabel("Cantidad de SKU")

guardar_grafico("08_ventas_acumuladas_sku.png")

# ==================================================
# 13. ACTIVIDAD DE LAS PUBLICACIONES
# ==================================================

plt.plot(
    pd.to_datetime(actividad.index),
    actividad["media_minutos"],
    color="#528F83"
)

plt.title("Actividad diaria promedio de publicaciones")
plt.xlabel("Fecha")
plt.ylabel("Minutos activos")
plt.xticks(rotation=30)

guardar_grafico("09_actividad_publicaciones.png")

# ==================================================
# 14. VARIABLES CATEGÓRICAS
# ==================================================

for columna, conteos in frecuencias.items():

    serie = pd.Series(
        conteos,
        dtype="int64"
    ).sort_values(ascending=False)

    serie.to_csv(
        METRICS / f"frecuencia_{columna}.csv"
    )

    print(f"\nFRECUENCIAS: {columna}")
    print(serie)

    serie.sort_values().plot(
        kind="barh",
        color="#35689A"
    )

    plt.title(f"Distribución de {columna}")
    plt.xlabel("Cantidad de observaciones")

    guardar_grafico(
        f"10_frecuencia_{columna}.png"
    )

# ==================================================
# 15. CONTROLES DE CALIDAD
# ==================================================

controles["porcentaje_ventas_cero"] = (
    controles["ventas_cero"] /
    controles["filas_procesadas"] * 100
)

controles["ventas_totales"] = int(
    serie_ventas.sum()
)

controles["sku_sin_ventas_acumuladas"] = int(
    (ventas_por_sku == 0).sum()
)

pd.Series(controles).to_csv(
    METRICS / "controles_calidad_eda.csv"
)

print("\n" + "=" * 65)
print("RESULTADOS DEL ANÁLISIS EXPLORATORIO")
print("=" * 65)

for clave, valor in controles.items():
    print(f"{clave}: {valor:,}")

print("\nPRECIOS POR MONEDA:")
print(precios)

print("\nESTADÍSTICAS DE VENTAS DIARIAS:")
print(serie_ventas.describe())

print("\nESTADÍSTICAS DE VENTAS POR SKU:")
print(ventas_por_sku.describe())

print("\nANÁLISIS EXPLORATORIO FINALIZADO")
print(f"Gráficos guardados en: {FIGURES}")
print(f"Resultados guardados en: {METRICS}")
