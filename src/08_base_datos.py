
"""Etapa 08: construccion de la base de datos SQLite."""

from pathlib import Path
import sqlite3
import json
import time
import pandas as pd
import numpy as np


# ============================================================
# 1. CONFIGURACION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

P = ROOT / 'data/processed'
M = ROOT / 'outputs/metrics'
D = ROOT / 'database'

D.mkdir(parents=True, exist_ok=True)
M.mkdir(parents=True, exist_ok=True)

DB = D / 'inventarios.db'
TEMP = D / 'inventarios_temporal.db'

inicio = time.perf_counter()

print("=" * 65)
print("ETAPA 08 - BASE DE DATOS SQLITE")
print("=" * 65, flush=True)


# ============================================================
# 2. CARGA DE DATOS
# ============================================================

df = pd.read_parquet(
    P / 'predicciones_inventarios.parquet'
)

metricas = pd.read_csv(
    M / 'metricas_validacion.csv'
)

config = json.loads(
    (M / 'configuracion_modelado.json').read_text(
        encoding='utf-8'
    )
)

assert len(df) == 551472
assert df.sku.is_unique
assert df.target_stock.gt(0).all()

print(f"SKU disponibles: {len(df):,}")
print(f"Modelo seleccionado: {config['ganador']}")


# ============================================================
# 3. ESQUEMA RELACIONAL
# ============================================================

schema = """

CREATE TABLE mercados (

    site_id TEXT PRIMARY KEY,

    nombre TEXT NOT NULL

);

CREATE TABLE categorias (

    site_id TEXT NOT NULL,

    item_domain_id TEXT NOT NULL,

    PRIMARY KEY (
        site_id,
        item_domain_id
    ),

    FOREIGN KEY (site_id)
        REFERENCES mercados(site_id)

);

CREATE TABLE productos (

    sku INTEGER PRIMARY KEY,

    item_id TEXT NOT NULL,

    item_title TEXT,

    site_id TEXT NOT NULL,

    item_domain_id TEXT NOT NULL,

    FOREIGN KEY (
        site_id,
        item_domain_id
    )
    REFERENCES categorias (
        site_id,
        item_domain_id
    )

);

CREATE TABLE historial_resumido (

    sku INTEGER PRIMARY KEY,

    ventas_totales REAL NOT NULL
        CHECK (ventas_totales >= 0),

    ventas_media REAL,

    ventas_7d REAL,

    ventas_14d REAL,

    dias_desde_ultima_venta REAL,

    tendencia_ventas REAL,

    dias_observados INTEGER NOT NULL
        CHECK (
            dias_observados BETWEEN 0 AND 28
        ),

    cobertura REAL NOT NULL
        CHECK (
            cobertura BETWEEN 0 AND 1
        ),

    calidad_historial TEXT NOT NULL
        CHECK (
            calidad_historial IN (
                'Completo',
                'Incompleto',
                'Sin historial'
            )
        ),

    requiere_revision_datos INTEGER NOT NULL
        CHECK (
            requiere_revision_datos IN (0, 1)
        ),

    FOREIGN KEY (sku)
        REFERENCES productos(sku)

);

CREATE TABLE modelos (

    modelo TEXT PRIMARY KEY,

    segundos REAL,

    mae REAL,

    rmse REAL,

    r2 REAL,

    precision_7d REAL,

    recall_7d REAL,

    f1_7d REAL,

    seleccionado INTEGER NOT NULL
        CHECK (
            seleccionado IN (0, 1)
        )

);

CREATE TABLE predicciones (

    sku INTEGER PRIMARY KEY,

    modelo TEXT,

    target_stock INTEGER NOT NULL
        CHECK (target_stock > 0),

    dias_estimados REAL
        CHECK (
            dias_estimados BETWEEN 1 AND 31
        ),

    prediccion_baseline REAL
        CHECK (
            prediccion_baseline BETWEEN 1 AND 31
        ),

    diferencia_baseline REAL,

    metodo_prediccion TEXT NOT NULL,

    prioridad TEXT NOT NULL
        CHECK (
            prioridad IN (
                'Critica',
                'Alta',
                'Media',
                'Baja',
                'Sin estimacion'
            )
        ),

    orden_prioridad INTEGER NOT NULL
        CHECK (
            orden_prioridad BETWEEN 1 AND 5
        ),

    alerta_critica INTEGER NOT NULL
        CHECK (
            alerta_critica IN (0, 1)
        ),

    alerta_baseline INTEGER NOT NULL
        CHECK (
            alerta_baseline IN (0, 1)
        ),

    accion_sugerida TEXT NOT NULL,

    fecha_corte TEXT NOT NULL,

    inicio_horizonte TEXT NOT NULL,

    fin_horizonte TEXT NOT NULL,

    FOREIGN KEY (sku)
        REFERENCES productos(sku),

    FOREIGN KEY (modelo)
        REFERENCES modelos(modelo)

);

"""

(D / 'schema.sql').write_text(
    schema,
    encoding='utf-8'
)


# ============================================================
# 4. PREPARACION DE TABLAS
# ============================================================

mercados = (

    df[
        ['site_id', 'mercado']
    ]

    .drop_duplicates()

    .rename(
        columns={'mercado': 'nombre'}
    )
)

categorias = df[

    [
        'site_id',
        'item_domain_id'
    ]

].drop_duplicates()

productos = df[

    [
        'sku',
        'item_id',
        'item_title',
        'site_id',
        'item_domain_id'
    ]

].copy()

historial = df[

    [
        'sku',
        'ventas_totales',
        'ventas_media',
        'ventas_7d',
        'ventas_14d',
        'dias_desde_ultima_venta',
        'tendencia_ventas',
        'dias_observados',
        'cobertura',
        'calidad_historial',
        'requiere_revision_datos'
    ]

].copy()

modelos = metricas.copy()

modelos['seleccionado'] = (

    modelos.modelo.eq(
        config['ganador']
    )

).astype(int)

predicciones = df[

    [
        'sku',
        'target_stock',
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

].copy()

predicciones['modelo'] = np.where(

    df.calidad_historial.eq('Completo'),

    config['ganador'],

    'baseline'
)

predicciones.loc[

    df.calidad_historial.eq('Sin historial'),

    'modelo'

] = None

tablas = {

    'mercados': mercados,

    'categorias': categorias,

    'productos': productos,

    'historial_resumido': historial,

    'modelos': modelos,

    'predicciones': predicciones
}


# ============================================================
# 5. CREACION DE LA BASE TEMPORAL
# ============================================================

# Se utiliza una base temporal para evitar
# sobrescribir una base valida si ocurre un error.

if TEMP.exists():

    TEMP.unlink()

conn = sqlite3.connect(TEMP)

try:

    conn.execute(
        "PRAGMA foreign_keys = ON"
    )

    conn.executescript(schema)

    print("\nCARGANDO TABLAS", flush=True)

    for nombre, datos in tablas.items():

        datos.to_sql(

            nombre,

            conn,

            if_exists='append',

            index=False,

            chunksize=10000
        )

        print(

            f"{nombre}: "
            f"{len(datos):,} registros",

            flush=True
        )


    # ========================================================
    # 6. INDICES
    # ========================================================

    indices = """

    CREATE INDEX idx_productos_mercado
        ON productos(site_id);

    CREATE INDEX idx_productos_categoria
        ON productos(site_id, item_domain_id);

    CREATE INDEX idx_productos_item
        ON productos(item_id);

    CREATE INDEX idx_predicciones_prioridad
        ON predicciones(
            orden_prioridad,
            dias_estimados,
            sku
        );

    CREATE INDEX idx_predicciones_criticas
        ON predicciones(alerta_critica);

    CREATE INDEX idx_historial_calidad
        ON historial_resumido(calidad_historial);

    """

    conn.executescript(indices)

    print(
        "\nIndices creados correctamente",
        flush=True
    )


    # ========================================================
    # 7. VISTAS PARA EL DASHBOARD
    # ========================================================

    vistas = """

    CREATE VIEW vw_inventarios AS

    SELECT

        p.sku,

        p.item_id,

        p.item_title,

        p.site_id,

        m.nombre AS mercado,

        p.item_domain_id,

        h.ventas_totales,

        h.ventas_media,

        h.ventas_7d,

        h.ventas_14d,

        h.dias_desde_ultima_venta,

        h.tendencia_ventas,

        h.dias_observados,

        h.cobertura,

        h.calidad_historial,

        h.requiere_revision_datos,

        r.modelo,

        r.target_stock,

        r.dias_estimados,

        r.prediccion_baseline,

        r.diferencia_baseline,

        r.metodo_prediccion,

        r.prioridad,

        r.orden_prioridad,

        r.alerta_critica,

        r.alerta_baseline,

        r.accion_sugerida,

        r.fecha_corte,

        r.inicio_horizonte,

        r.fin_horizonte

    FROM productos p

    JOIN mercados m
        ON p.site_id = m.site_id

    JOIN historial_resumido h
        ON p.sku = h.sku

    JOIN predicciones r
        ON p.sku = r.sku;


    CREATE VIEW vw_resumen_prioridades AS

    SELECT

        prioridad,

        orden_prioridad,

        COUNT(*) AS cantidad_sku,

        SUM(target_stock)
            AS stock_objetivo_total,

        AVG(dias_estimados)
            AS estimacion_promedio

    FROM predicciones

    GROUP BY
        prioridad,
        orden_prioridad;


    CREATE VIEW vw_resumen_mercados AS

    SELECT

        mercado,

        COUNT(*) AS cantidad_sku,

        SUM(alerta_critica)
            AS alertas_criticas,

        SUM(target_stock)
            AS stock_objetivo_total,

        AVG(dias_estimados)
            AS estimacion_promedio

    FROM vw_inventarios

    GROUP BY mercado;


    CREATE VIEW vw_alertas_criticas AS

    SELECT *

    FROM vw_inventarios

    WHERE alerta_critica = 1;

    """

    conn.executescript(vistas)

    print(
        "Vistas creadas correctamente",
        flush=True
    )

    (D / 'indices_vistas.sql').write_text(

        indices + '\n' + vistas,

        encoding='utf-8'
    )


    # ========================================================
    # 8. VALIDACION DE INTEGRIDAD
    # ========================================================

    print(
        "\nVALIDANDO INTEGRIDAD",
        flush=True
    )

    integridad = conn.execute(

        "PRAGMA integrity_check"

    ).fetchall()

    errores_fk = conn.execute(

        "PRAGMA foreign_key_check"

    ).fetchall()

    assert integridad == [('ok',)]

    assert len(errores_fk) == 0

    conteos = {}

    for tabla, datos in tablas.items():

        cantidad = conn.execute(

            f"SELECT COUNT(*) FROM {tabla}"

        ).fetchone()[0]

        conteos[tabla] = cantidad

        assert cantidad == len(datos)

        print(
            f"{tabla}: OK ({cantidad:,})"
        )

    cantidad_vista = conn.execute(

        "SELECT COUNT(*) FROM vw_inventarios"

    ).fetchone()[0]

    assert cantidad_vista == len(df)

    criticos = conn.execute(

        """
        SELECT COUNT(*)
        FROM vw_alertas_criticas
        """

    ).fetchone()[0]

    assert criticos == int(
        df.alerta_critica.sum()
    )

    stock_total = conn.execute(

        """
        SELECT SUM(target_stock)
        FROM predicciones
        """

    ).fetchone()[0]

    assert stock_total == int(
        df.target_stock.sum()
    )

    print("Integridad SQLite: OK")
    print("Claves foraneas: OK")
    print("Consistencia de registros: OK")
    print("Consistencia de alertas: OK")
    print("Consistencia de stock: OK")


    # ========================================================
    # 9. CONSULTAS DE PRUEBA
    # ========================================================

    print("\nRESUMEN POR PRIORIDAD")

    resumen_prioridades = pd.read_sql_query(

        """
        SELECT *
        FROM vw_resumen_prioridades
        ORDER BY orden_prioridad
        """,

        conn
    )

    print(
        resumen_prioridades.to_string(
            index=False
        )
    )

    print("\nRESUMEN POR MERCADO")

    resumen_mercados = pd.read_sql_query(

        """
        SELECT *
        FROM vw_resumen_mercados
        ORDER BY cantidad_sku DESC
        """,

        conn
    )

    print(
        resumen_mercados.to_string(
            index=False
        )
    )

    print("\nMUESTRA DE ALERTAS CRITICAS")

    muestra = pd.read_sql_query(

        """
        SELECT
            sku,
            mercado,
            item_title,
            target_stock,
            dias_estimados,
            prioridad
        FROM vw_alertas_criticas
        ORDER BY dias_estimados, sku
        LIMIT 10
        """,

        conn
    )

    print(
        muestra.to_string(
            index=False
        )
    )


    # ========================================================
    # 10. EXPORTACION DE EVIDENCIAS
    # ========================================================

    resumen_prioridades.to_csv(

        M / 'sqlite_resumen_prioridades.csv',

        index=False
    )

    resumen_mercados.to_csv(

        M / 'sqlite_resumen_mercados.csv',

        index=False
    )

    muestra.to_csv(

        M / 'sqlite_muestra_alertas.csv',

        index=False,

        encoding='utf-8-sig'
    )

    objetos = pd.read_sql_query(

        """
        SELECT
            type,
            name,
            tbl_name,
            sql
        FROM sqlite_master
        WHERE name NOT LIKE 'sqlite_%'
        ORDER BY type, name
        """,

        conn
    )

    objetos.to_csv(

        M / 'sqlite_estructura.csv',

        index=False
    )

    conn.execute("ANALYZE")

    conn.commit()

finally:

    conn.close()


# ============================================================
# 11. PUBLICACION DE LA BASE VALIDADA
# ============================================================

TEMP.replace(DB)

tamano_mb = DB.stat().st_size / (1024 ** 2)

resumen = {

    'archivo': DB.name,

    'version_sqlite': sqlite3.sqlite_version,

    'cantidad_tablas': len(tablas),

    'registros_por_tabla': conteos,

    'cantidad_vistas': 4,

    'cantidad_indices_explicitos': 6,

    'sku_totales': cantidad_vista,

    'alertas_criticas': criticos,

    'stock_objetivo_total': stock_total,

    'integridad': 'ok',

    'errores_claves_foraneas': len(errores_fk),

    'tamano_mib': round(tamano_mb, 2),

    'segundos_ejecucion': round(
        time.perf_counter() - inicio,
        2
    )
}

(M / 'resumen_base_datos.json').write_text(

    json.dumps(

        resumen,

        indent=4,

        ensure_ascii=False
    ),

    encoding='utf-8'
)

print("\nRESUMEN DE BASE DE DATOS")

print(

    json.dumps(

        resumen,

        indent=4,

        ensure_ascii=False
    )
)

print("\nBase guardada en:", DB)

print("\n" + "=" * 65)

print("BASE DE DATOS FINALIZADA")

print("=" * 65, flush=True)
