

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

    