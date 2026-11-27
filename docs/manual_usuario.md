
# Manual de usuario

## INVENTARIO BI

Sistema de Analítica Predictiva para la Gestión de Inventarios en Mercado Libre.

Universidad Siglo 21.
Licenciatura en Ciencias de Datos.
Trabajo Final de Grado.
Modalidad: Prototipo Tecnológico.
Año: 2026.

## 1. Introducción

INVENTARIO BI es una herramienta de apoyo a decisiones que permite consultar estimaciones predictivas relacionadas con el agotamiento de inventarios, identificar productos prioritarios y analizar el rendimiento del modelo implementado.

El sistema está orientado a perfiles de analistas de datos, responsables de inventarios y usuarios vinculados con la planificación de stock.

## 2. Acceso al sistema

Ejecutar desde la carpeta raíz del proyecto:

    python -m streamlit run app/dashboard.py

Ingresar desde el navegador a:

    http://127.0.0.1:8501

El sistema funciona en un entorno local y no requiere credenciales de acceso propias.

## 3. Navegación principal

La barra lateral permite acceder a cuatro módulos:

- Resumen ejecutivo.
- Gestión de inventarios.
- Análisis individual.
- Rendimiento predictivo.

Cada módulo presenta información específica para diferentes niveles de análisis.

## 4. Resumen ejecutivo

Este módulo proporciona una visión general de los resultados predictivos.

### Indicadores principales

- Cantidad de SKU analizados.
- Cantidad de alertas críticas.
- Cantidad de productos con prioridad crítica o alta.
- Stock objetivo acumulado.
- Calidad del historial disponible.

### Procedimiento de utilización

1. Seleccionar Resumen ejecutivo.
2. Elegir el mercado de interés.
3. Consultar los indicadores principales.
4. Analizar la distribución de prioridades.
5. Identificar las categorías con mayor cantidad de alertas críticas.

El gráfico comparativo entre mercados presenta información global, independientemente del mercado seleccionado.

## 5. Gestión de inventarios

Este módulo permite consultar y priorizar productos mediante filtros interactivos.

### Filtros disponibles

- Mercado.
- Prioridad.
- Calidad del historial.
- Categoría.
- Búsqueda por SKU o título del producto.

### Procedimiento de utilización

1. Seleccionar Gestión de inventarios.
2. Elegir el mercado correspondiente.
3. Seleccionar las prioridades de interés.
4. Aplicar filtros adicionales cuando corresponda.
5. Consultar los productos resultantes.
6. Navegar entre las páginas disponibles.
7. Descargar los resultados de la página actual en formato CSV.

Los registros se ordenan según su prioridad, estimación de días y SKU.

La descarga corresponde a la página visualizada y no necesariamente a la totalidad de los resultados filtrados.

## 6. Interpretación de prioridades

| Prioridad | Estimación | Acción sugerida |
|---|---|---|
| Crítica | Hasta 7 días | Revisar inventario y reposición inmediata |
| Alta | Más de 7 y hasta 15 días | Evaluar necesidades de reposición |
| Media | Más de 15 y hasta 30 días | Realizar seguimiento periódico |
| Baja | Más de 30 días | Mantener seguimiento habitual |
| Sin estimación | Información insuficiente | Verificar disponibilidad de datos |

Las prioridades se determinan mediante reglas aplicadas sobre las estimaciones predictivas.

No representan probabilidades calibradas de agotamiento ni confirmaciones de faltantes reales.

## 7. Análisis individual

Este módulo permite consultar información detallada de un producto identificado mediante su SKU.

### Información disponible

- Identificación del producto.
- Mercado y categoría.
- Stock objetivo.
- Estimación predictiva.
- Prioridad asignada.
- Cobertura del historial.
- Indicadores históricos de ventas.
- Comparación con el método de referencia.
- Acción sugerida.

### Procedimiento de utilización

1. Seleccionar Análisis individual.
2. Ingresar el SKU correspondiente.
3. Consultar la información del producto.
4. Revisar la estimación y prioridad.
5. Analizar la calidad del historial.
6. Comparar el resultado con el baseline.
7. Descargar la ficha individual cuando sea necesario.

### Ejemplo de referencia

SKU: 55.

Mercado: Argentina.

Stock objetivo: 1 unidad.

Estimación: 1 día.

Prioridad: Crítica.

Cobertura histórica: 100 %.

Este ejemplo corresponde a un registro existente en la base de datos del prototipo.

## 8. Rendimiento predictivo

Este módulo presenta información sobre el desempeño del modelo seleccionado.

Permite consultar:

- Comparación de modelos.
- Métricas de evaluación.
- Distribución de errores.
- Matriz de confusión.
- Rendimiento por mercado.
- Rendimiento por horizonte.
- Importancia de variables.
- Limitaciones metodológicas.

### Interpretación de métricas

MAE:
Error absoluto medio entre el valor observado y el estimado.

RMSE:
Raíz del error cuadrático medio. Penaliza en mayor medida los errores elevados.

R²:
Indicador del rendimiento explicativo respecto de una referencia basada en la media.

Precision:
Proporción de alertas críticas emitidas que corresponden a casos críticos observados durante la evaluación retrospectiva.

Recall:
Proporción de casos críticos observados que fueron identificados por el modelo.

F1-score:
Media armónica entre precision y recall.

### Resultados de referencia

- Modelo: HistGradientBoostingRegressor.
- MAE: 6,93 días.
- Reducción del MAE frente al baseline: 30,31 %.
- Precision: 68,27 %.
- Recall: 40,32 %.
- F1-score: 0,5070.

Estos resultados corresponden a una evaluación retrospectiva sobre 90.890 SKU.

## 9. Calidad de los datos

El sistema diferencia los productos según la disponibilidad de información histórica.

### Historial completo

Dispone de los 28 días de observación requeridos para la aplicación del modelo seleccionado.

### Historial incompleto

Presenta registros históricos faltantes.

En estos casos se utiliza el método baseline y se incorpora una advertencia de calidad.

El rendimiento predictivo del método alternativo no fue validado específicamente para este subconjunto.

### Sin historial

No dispone de observaciones suficientes para generar una estimación mediante el procedimiento establecido.

## 10. Consideraciones para la toma de decisiones

Antes de utilizar una recomendación del sistema se debe considerar:

- La calidad del historial disponible.
- El stock objetivo utilizado.
- El margen de error del modelo.
- La fecha de los datos.
- Las condiciones comerciales y operativas externas.
- La disponibilidad real de inventario.

El sistema no ejecuta compras, pedidos ni reposiciones automáticas.

Las decisiones finales corresponden al responsable de inventarios.

## 11. Limitaciones de utilización

Los datos corresponden a febrero y marzo de 2021.

Las estimaciones se orientan al horizonte de abril de 2021.

No se dispone de etiquetas reales para comprobar los resultados de dicho horizonte.

El valor objetivo 31 representa que la cantidad objetivo no fue alcanzada dentro del horizonte de 30 días durante la construcción de las etiquetas.

No debe interpretarse como un agotamiento observado exactamente en el día 31.

El sistema constituye un prototipo académico independiente y no una herramienta oficial de Mercado Libre.

## 12. Cierre de la aplicación

Para finalizar la ejecución:

1. Cerrar la pestaña del navegador.
2. Regresar a la terminal donde se ejecuta Streamlit.
3. Presionar Ctrl + C.

El cierre de la aplicación no elimina los datos ni los resultados almacenados.
