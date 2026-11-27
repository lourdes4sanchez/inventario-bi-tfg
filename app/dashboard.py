
from pathlib import Path
from contextlib import closing
import sqlite3
import json
import math
import pandas as pd
import streamlit as st


# ============================================================
# ETAPA 09 - DASHBOARD DE ANALITICA PREDICTIVA
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DB = ROOT / "database/inventarios.db"
M = ROOT / "outputs/metrics"
F = ROOT / "outputs/figures"

st.set_page_config(
    page_title="Inventory BI | Analitica Predictiva",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.25);
    border-top: 4px solid #E8C500;
    padding: 18px;
    border-radius: 10px;
}

[data-testid="stMetricValue"] {
    font-size: 30px;
}
</style>
""", unsafe_allow_html=True)

if not DB.exists():
    st.error("No se encontro la base de datos. Ejecute la etapa 08.")
    st.stop()


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

@st.cache_data(ttl=300, show_spinner=False)
def consultar(sql, parametros=()):

    uri = DB.resolve().as_uri() + "?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as conn:

        conn.execute("PRAGMA query_only = ON")

        return pd.read_sql_query(
            sql,
            conn,
            params=parametros
        )


def numero(valor):
    return f"{int(valor):,}".replace(",", ".")


def decimal(valor, digitos=2):
    return f"{valor:.{digitos}f}".replace(".", ",")


def mostrar_figura(nombre):

    archivo = F / nombre

    if archivo.exists():
        st.image(str(archivo), width="stretch")
    else:
        st.warning(f"Figura no disponible: {nombre}")


def preparar_tabla(df):

    return df.rename(columns={
        "sku": "SKU",
        "item_title": "Producto",
        "mercado": "Mercado",
        "item_domain_id": "Categoría",
        "target_stock": "Stock objetivo",
        "dias_estimados": "Estimación (1-31)",
        "prediccion_baseline": "Baseline",
        "prioridad": "Prioridad",
        "calidad_historial": "Calidad del historial",
        "metodo_prediccion": "Método",
        "accion_sugerida": "Acción sugerida"
    })


mercados = consultar(
    "SELECT nombre FROM mercados ORDER BY nombre"
)["nombre"].tolist()


# ============================================================
# MENU DE NAVEGACION
# ============================================================

with st.sidebar:

    st.title("INVENTORY BI")

    st.caption("Sistema de analítica predictiva")

    st.divider()

    pagina = st.radio(
        "Navegación",
        [
            "Resumen ejecutivo",
            "Gestión de inventarios",
            "Análisis individual",
            "Rendimiento predictivo"
        ]
    )

    st.divider()

    st.markdown("**Período analizado**")
    st.write("Febrero - marzo de 2021")

    st.markdown("**Horizonte predictivo**")
    st.write("1 al 30 de abril de 2021")

    st.divider()

    st.caption("Universidad Siglo 21")
    st.caption("Licenciatura en Ciencias de Datos")

    st.caption(
        "Prototipo académico independiente. "
        "No constituye una aplicación oficial de Mercado Libre."
    )


# ============================================================
# MODULO 1 - RESUMEN EJECUTIVO
# ============================================================

if pagina == "Resumen ejecutivo":

    st.title("Resumen ejecutivo")

    st.write(
        "Monitoreo de inventarios y priorización "
        "predictiva de productos."
    )

    mercado = st.selectbox(
        "Mercado",
        ["Todos"] + mercados,
        key="mercado_resumen"
    )

    filtro = ""
    parametros = ()

    if mercado != "Todos":
        filtro = "WHERE mercado = ?"
        parametros = (mercado,)

    kpi = consultar(
        f"""
        SELECT
            COUNT(*) AS total,
            SUM(alerta_critica) AS criticos,
            SUM(target_stock) AS stock,
            SUM(
                CASE WHEN prioridad IN ('Critica', 'Alta')
                THEN 1 ELSE 0 END
            ) AS prioritarios,
            SUM(requiere_revision_datos) AS incompletos
        FROM vw_inventarios
        {filtro}
        """,
        parametros
    ).iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("SKU analizados", numero(kpi.total))
    c2.metric("Alertas críticas", numero(kpi.criticos))
    c3.metric("Críticos y altos", numero(kpi.prioritarios))
    c4.metric("Stock objetivo", numero(kpi.stock))

    st.divider()

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Distribución por prioridad")

        prioridades = consultar(
            f"""
            SELECT
                prioridad,
                orden_prioridad,
                COUNT(*) AS cantidad
            FROM vw_inventarios
            {filtro}
            GROUP BY prioridad, orden_prioridad
            ORDER BY orden_prioridad
            """,
            parametros
        )

        prioridades["porcentaje"] = (
            prioridades.cantidad / kpi.total * 100
        )

        st.bar_chart(
            prioridades,
            x="prioridad",
            y="cantidad",
            color="#D4AF37"
        )

        st.dataframe(
            prioridades[
                ["prioridad", "cantidad", "porcentaje"]
            ].round(2),
            hide_index=True,
            width="stretch"
        )

    with c2:

        st.subheader("Alertas críticas por mercado")

        resumen = consultar(
            """
            SELECT *
            FROM vw_resumen_mercados
            ORDER BY cantidad_sku DESC
            """
        )

        resumen["porcentaje_critico"] = (
            resumen.alertas_criticas /
            resumen.cantidad_sku * 100
        )

        st.bar_chart(
            resumen,
            x="mercado",
            y="alertas_criticas",
            color="#C44747"
        )

        st.dataframe(
            resumen[
                [
                    "mercado",
                    "cantidad_sku",
                    "alertas_criticas",
                    "porcentaje_critico"
                ]
            ].round(2),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Comparación global de los tres mercados, "
            "independiente del filtro superior."
        )

    st.divider()

    st.subheader(
        "Categorías con mayor cantidad de alertas"
    )

    condicion = (
        filtro + " AND alerta_critica = 1"
        if filtro
        else "WHERE alerta_critica = 1"
    )

    categorias = consultar(
        f"""
        SELECT
            mercado,
            item_domain_id AS categoria,
            COUNT(*) AS alertas
        FROM vw_inventarios
        {condicion}
        GROUP BY mercado, item_domain_id
        ORDER BY alertas DESC
        LIMIT 10
        """,
        parametros
    )

    st.dataframe(
        categorias,
        hide_index=True,
        width="stretch"
    )

    if kpi.incompletos > 0:

        st.warning(
            f"{numero(kpi.incompletos)} SKU presentan "
            "historial incompleto y utilizan el baseline "
            "alternativo, no validado para este grupo."
        )

    st.info(
        "Las alertas corresponden a estimaciones para abril "
        "de 2021. No representan faltantes confirmados."
    )


# ============================================================
# MODULO 2 - GESTION DE INVENTARIOS
# ============================================================

elif pagina == "Gestión de inventarios":

    st.title("Gestión de inventarios")

    st.write(
        "Filtre, consulte y priorice productos "
        "según su tiempo objetivo estimado."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        mercado = st.selectbox(
            "Mercado",
            ["Todos"] + mercados,
            key="mercado_gestion"
        )

    with c2:

        prioridades = st.multiselect(
            "Prioridad",
            [
                "Critica",
                "Alta",
                "Media",
                "Baja",
                "Sin estimacion"
            ],
            default=["Critica", "Alta"]
        )

    with c3:

        calidad = st.selectbox(
            "Calidad del historial",
            [
                "Todos",
                "Completo",
                "Incompleto",
                "Sin historial"
            ]
        )

    c1, c2 = st.columns(2)

    with c1:

        if mercado == "Todos":

            categorias = consultar(
                """
                SELECT DISTINCT item_domain_id
                FROM categorias
                ORDER BY item_domain_id
                """
            )

        else:

            categorias = consultar(
                """
                SELECT c.item_domain_id
                FROM categorias c
                JOIN mercados m
                    ON c.site_id = m.site_id
                WHERE m.nombre = ?
                ORDER BY c.item_domain_id
                """,
                (mercado,)
            )

        categoria = st.selectbox(
            "Categoría",
            ["Todas"] + categorias.item_domain_id.tolist()
        )

    with c2:

        busqueda = st.text_input(
            "Buscar producto o SKU",
            placeholder="Ejemplo: bicicleta o 2028"
        )

    condiciones = []
    parametros = []

    if mercado != "Todos":
        condiciones.append("mercado = ?")
        parametros.append(mercado)

    if prioridades:

        signos = ",".join(["?"] * len(prioridades))

        condiciones.append(
            f"prioridad IN ({signos})"
        )

        parametros.extend(prioridades)

    if calidad != "Todos":
        condiciones.append("calidad_historial = ?")
        parametros.append(calidad)

    if categoria != "Todas":
        condiciones.append("item_domain_id = ?")
        parametros.append(categoria)

    if busqueda.strip():

        texto = busqueda.strip()

        if texto.isdecimal() and len(texto) <= 12:

            condiciones.append("sku = ?")
            parametros.append(int(texto))

        else:

            texto = (
                texto.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )

            condiciones.append(
                "item_title LIKE ? ESCAPE '\\'"
            )

            parametros.append(f"%{texto}%")

    where = (
        "WHERE " + " AND ".join(condiciones)
        if condiciones else ""
    )

    resumen = consultar(
        f"""
        SELECT
            COUNT(*) AS total,
            COALESCE(SUM(alerta_critica), 0) AS criticos,
            COALESCE(SUM(target_stock), 0) AS stock
        FROM vw_inventarios
        {where}
        """,
        tuple(parametros)
    ).iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Resultados encontrados",
        numero(resumen.total)
    )

    c2.metric(
        "Alertas críticas",
        numero(resumen.criticos)
    )

    c3.metric(
        "Stock objetivo acumulado",
        numero(resumen.stock)
    )

    if resumen.total == 0:

        st.info(
            "No se encontraron productos "
            "con los filtros seleccionados."
        )

    else:

        cantidad = st.selectbox(
            "Registros por página",
            [50, 100, 250, 500],
            index=1
        )

        paginas = max(
            1,
            math.ceil(resumen.total / cantidad)
        )

        pagina_actual = st.number_input(
            "Página",
            min_value=1,
            max_value=paginas,
            value=1,
            step=1,
            key=f"pagina_{tuple(parametros)}_{cantidad}"
        )

        offset = (int(pagina_actual) - 1) * cantidad

        datos = consultar(
            f"""
            SELECT
                sku,
                item_title,
                mercado,
                item_domain_id,
                target_stock,
                dias_estimados,
                prioridad,
                calidad_historial,
                metodo_prediccion,
                accion_sugerida
            FROM vw_inventarios
            {where}
            ORDER BY
                orden_prioridad,
                dias_estimados,
                sku
            LIMIT ? OFFSET ?
            """,
            tuple(parametros + [cantidad, offset])
        )

        st.caption(
            f"Página {pagina_actual} de {paginas}"
        )

        tabla = preparar_tabla(datos)

        st.dataframe(
            tabla,
            hide_index=True,
            width="stretch",
            height=500,
            column_config={
                "Estimación (1-31)":
                    st.column_config.NumberColumn(
                        format="%.2f"
                    )
            }
        )

        st.download_button(
            "Descargar página en CSV",
            data=tabla.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="inventarios_filtrados.csv",
            mime="text/csv"
        )

    st.caption(
        "Crítica: hasta 7 días. "
        "Alta: más de 7 y hasta 15. "
        "Media: más de 15 y hasta 30. "
        "Baja: estimación superior a 30. "
        "Sin prioridades seleccionadas se muestran todas."
    )


# ============================================================
# MODULO 3 - ANALISIS INDIVIDUAL
# ============================================================

elif pagina == "Análisis individual":

    st.title("Análisis individual de productos")

    st.write(
        "Consulte el comportamiento histórico, "
        "la estimación y la prioridad de un SKU."
    )

    limites = consultar(
        """
        SELECT MIN(sku) AS minimo, MAX(sku) AS maximo
        FROM productos
        """
    ).iloc[0]

    sku = st.number_input(
        "Ingrese el SKU",
        min_value=int(limites.minimo),
        max_value=int(limites.maximo),
        value=55,
        step=1
    )

    datos = consultar(
        """
        SELECT *
        FROM vw_inventarios
        WHERE sku = ?
        """,
        (int(sku),)
    )

    if datos.empty:

        st.warning(
            "El SKU no pertenece al conjunto "
            "de predicciones disponible."
        )

    else:

        p = datos.iloc[0]

        st.subheader(
            str(p.item_title)
            if pd.notna(p.item_title)
            else "Producto sin título"
        )

        st.caption(
            f"SKU: {p.sku} | "
            f"Mercado: {p.mercado} | "
            f"Categoría: {p.item_domain_id}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Stock objetivo",
            numero(p.target_stock)
        )

        estimacion = (
            "Sin datos"
            if pd.isna(p.dias_estimados)
            else decimal(p.dias_estimados)
        )

        c2.metric(
            "Estimación (1-31)",
            estimacion
        )

        c3.metric("Prioridad", p.prioridad)

        c4.metric(
            "Cobertura histórica",
            decimal(p.cobertura * 100) + "%"
        )

        st.divider()

        if p.prioridad == "Critica":
            st.error(p.accion_sugerida)

        elif p.prioridad == "Alta":
            st.warning(p.accion_sugerida)

        else:
            st.info(p.accion_sugerida)

        if p.calidad_historial != "Completo":

            st.warning(
                "Revise la calidad del historial antes "
                "de utilizar esta estimación."
            )

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("Comportamiento histórico")

            st.metric(
                "Ventas en ventana de 28 días",
                numero(p.ventas_totales)
            )

            st.metric(
                "Ventas últimos 7 días",
                numero(p.ventas_7d)
                if pd.notna(p.ventas_7d)
                else "Sin datos"
            )

            st.metric(
                "Ventas últimos 14 días",
                numero(p.ventas_14d)
                if pd.notna(p.ventas_14d)
                else "Sin datos"
            )

            st.metric(
                "Días observados",
                f"{p.dias_observados}/28"
            )

            st.caption(
                "Ventanas acumuladas y superpuestas; "
                "no constituyen una serie diaria."
            )

        with c2:

            st.subheader("Comparación de estimaciones")

            comparacion = pd.DataFrame({
                "Método": [
                    "Baseline",
                    "Sistema predictivo"
                ],
                "Estimación": [
                    p.prediccion_baseline,
                    p.dias_estimados
                ]
            })

            st.bar_chart(
                comparacion,
                x="Método",
                y="Estimación",
                color="#35689A"
            )

            st.write(
                "**Método aplicado:**",
                p.metodo_prediccion
            )

            st.write(
                "**Calidad del historial:**",
                p.calidad_historial
            )

            st.caption(
                "El código objetivo 31 representa "
                "el objetivo no alcanzado en 30 días. "
                "Una predicción superior a 30 no confirma "
                "que el evento quede fuera del horizonte."
            )

        st.divider()

        st.subheader("Detalle del registro")

        detalle = pd.DataFrame({
            "Variable": datos.columns,
            "Valor": [
                str(v) if pd.notna(v)
                else "No disponible"
                for v in datos.iloc[0]
            ]
        })

        st.dataframe(
            detalle,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Descargar ficha del producto",
            data=datos.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name=f"sku_{sku}.csv",
            mime="text/csv"
        )


# ============================================================
# MODULO 4 - RENDIMIENTO PREDICTIVO
# ============================================================

elif pagina == "Rendimiento predictivo":

    st.title("Rendimiento predictivo")

    st.write(
        "Evaluación estadística, interpretación "
        "y limitaciones del modelo seleccionado."
    )

    resumen = json.loads(
        (M / "resumen_evaluacion.json").read_text(
            encoding="utf-8"
        )
    )

    evaluacion = pd.read_csv(
        M / "comparacion_evaluacion_final.csv"
    )

    modelo = evaluacion.loc[
        evaluacion.modelo.eq(resumen["modelo"])
    ].iloc[0]

    st.success(
        "Modelo seleccionado: Histogram Gradient Boosting"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "MAE",
        decimal(modelo.mae) + " días"
    )

    c2.metric(
        "Reducción del MAE",
        decimal(
            resumen["reduccion_mae_porcentaje"]
        ) + "%"
    )

    c3.metric(
        "Recall crítico",
        decimal(modelo.recall_7d * 100) + "%"
    )

    c4.metric(
        "F1-score",
        decimal(modelo.f1_7d, 4)
    )

    st.caption(
        "Evaluación retrospectiva sobre "
        f"{numero(resumen['sku_evaluados'])} SKU."
    )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Comparación de modelos",
        "Errores y alertas",
        "Variables predictoras",
        "Limitaciones"
    ])

    with tab1:

        st.subheader("Métricas de validación")

        validacion = consultar(
            """
            SELECT *
            FROM modelos
            ORDER BY mae
            """
        )

        st.dataframe(
            validacion.round(4),
            hide_index=True,
            width="stretch"
        )

        c1, c2 = st.columns(2)

        with c1:
            mostrar_figura("14_comparacion_mae.png")

        with c2:
            mostrar_figura("15_metricas_casos_criticos.png")

        st.subheader("Evaluación final independiente")

        st.dataframe(
            evaluacion.round(4),
            hide_index=True,
            width="stretch"
        )

    with tab2:

        st.subheader("Detección de casos críticos")

        c1, c2 = st.columns(2)

        c1.metric(
            "Casos críticos detectados",
            numero(resumen["criticos_detectados_modelo"])
        )

        c2.metric(
            "Detecciones adicionales frente al baseline",
            numero(resumen["diferencia_criticos_detectados"])
        )

        c1, c2 = st.columns(2)

        with c1:
            mostrar_figura("18_matriz_confusion.png")

        with c2:
            mostrar_figura("16_distribucion_errores.png")

        c1, c2 = st.columns(2)

        with c1:
            mostrar_figura("19_mae_por_mercado.png")

        with c2:
            mostrar_figura("20_mae_por_horizonte.png")

        mostrar_figura("17_real_vs_predicho.png")

    with tab3:

        st.subheader("Importancia por permutación")

        mostrar_figura("21_importancia_variables.png")

        importancia = pd.read_csv(
            M / "importancia_variables.csv"
        )

        st.dataframe(
            importancia.round(6),
            hide_index=True,
            width="stretch"
        )

        st.info(
            "La importancia por permutación mide "
            "contribución predictiva, no causalidad. "
            "Las variables correlacionadas pueden "
            "compartir importancia."
        )

    with tab4:

        st.subheader("Alcance y limitaciones metodológicas")

        st.markdown("""
- Datos históricos de febrero y marzo de 2021.
- Stock simulado durante la evaluación retrospectiva.
- Separación por identificador de producto, no temporal.
- Ausencia de etiquetas reales de abril.
- Variable objetivo limitada a una escala de 1 a 31.
- Error absoluto medio cercano a siete días.
- El modelo no identifica todos los casos críticos.
- Baseline alternativo para historiales incompletos,
  no validado específicamente en ese grupo.
- Las prioridades no son probabilidades calibradas.
- No se midieron beneficios económicos reales.
- La aplicación no automatiza pedidos de reposición.
        """)

        st.warning(
            "El sistema debe utilizarse como apoyo "
            "a decisiones bajo supervisión humana."
        )


# ============================================================
# PIE DE PAGINA
# ============================================================

st.divider()

st.caption(
    "Trabajo Final de Grado | Universidad Siglo 21 | "
    "Licenciatura en Ciencias de Datos | "
    "Prototipo tecnológico de analítica predictiva"
)
