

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

