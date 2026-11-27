
# INVENTARIO BI

## Sistema de Analítica Predictiva para la Gestión de Inventarios en Mercado Libre

### Trabajo Final de Grado

- Universidad Siglo 21
- Licenciatura en Ciencias de Datos
- Modalidad: Prototipo Tecnológico
- Autora: Lourdes Sánchez
- Año: 2026

## 1. Descripción del proyecto

INVENTARIO BI es un prototipo tecnológico de analítica
predictiva orientado al apoyo de decisiones relacionadas
con la gestión de inventarios en comercio electrónico.

El sistema utiliza datos históricos de ventas y
características de productos para estimar el tiempo
necesario para alcanzar una cantidad objetivo de unidades
vendidas, identificar prioridades de atención y presentar
los resultados mediante una interfaz interactiva.

Se trata de un desarrollo académico independiente.
No constituye una aplicación oficial de Mercado Libre
ni se encuentra integrado a sus sistemas operativos.

## 2. Objetivo

Desarrollar un prototipo de sistema de analítica predictiva
que permita estimar el tiempo hasta el agotamiento de
inventario a partir de datos históricos de ventas y
características de productos, generando información
orientada al apoyo de decisiones de gestión de stock
en un contexto de comercio electrónico.

El agotamiento se operacionaliza mediante el tiempo
necesario para alcanzar una cantidad objetivo de ventas.

## 3. Fuente de datos

Mercado Libre Data Challenge 2021.

Fuente de acceso:
https://www.kaggle.com/datasets/hubot01/meli-data-challenge-2021

Características:

- 37.660.279 registros históricos de ventas y actividad.
- 660.916 SKU en los datos históricos.
- 551.472 SKU destinados a la aplicación predictiva.
- Mercados: Argentina, Brasil y México.
- Período histórico: febrero y marzo de 2021.
- Horizonte predictivo: abril de 2021.

Los archivos originales no se incluyen en el repositorio.
Su obtención y utilización están sujetas a las condiciones
de acceso y licencia correspondientes.

## 4. Metodología

El desarrollo combina CRISP-DM como metodología de
ciencia de datos y una adaptación individual de Scrum
para la organización incremental del proyecto.

Las etapas comprenden:

1. Comprensión del problema.
2. Comprensión y auditoría de datos.
3. Análisis exploratorio.
4. Preparación e ingeniería de variables.
5. Entrenamiento y selección de modelos.
6. Evaluación predictiva.
7. Generación de estimaciones y prioridades.
8. Persistencia de resultados.
9. Desarrollo de interfaces.
10. Pruebas y documentación.

## 5. Tecnologías utilizadas

- Python 3.13.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- PyArrow
- Joblib
- SQLite
- Streamlit
- Visual Studio Code
- Git y GitHub

## 6. Modelos predictivos

Se compararon tres enfoques:

- Baseline basado en la velocidad histórica de ventas.
- Random Forest Regressor.
- HistGradientBoostingRegressor.

El modelo seleccionado fue HistGradientBoostingRegressor,
considerando principalmente el error absoluto medio
obtenido durante la validación.

## 7. Resultados de evaluación final

Evaluación retrospectiva sobre 90.890 SKU.

| Indicador | Resultado |
|---|---:|
| MAE del baseline | 9,95 días |
| MAE del modelo seleccionado | 6,93 días |
| Reducción del MAE | 30,31 % |
| RMSE | 9,20 días |
| R² | 0,2863 |
| Precisión de alertas críticas | 68,27 % |
| Recall de alertas críticas | 40,32 % |
| F1-score | 0,5070 |

La evaluación utiliza cantidades objetivo simuladas y
ventas históricas observadas.

La reducción del MAE corresponde a una comparación
predictiva retrospectiva y no representa una reducción
comprobada de costos o faltantes reales de inventario.

## 8. Resultados de aplicación predictiva

| Indicador | Resultado |
|---|---:|
| SKU analizados | 551.472 |
| SKU con estimación | 551.472 |
| Historial completo | 534.241 |
| Historial incompleto | 17.231 |
| Stock objetivo acumulado | 9.964.808 |
| Alertas críticas | 125.576 |

### Distribución por prioridad

| Prioridad | Cantidad de SKU |
|---|---:|
| Crítica | 125.576 |
| Alta | 135.032 |
| Media | 230.843 |
| Baja | 60.021 |
| Total | 551.472 |

Las prioridades representan reglas de clasificación
aplicadas sobre las estimaciones del sistema.

No constituyen confirmaciones de agotamiento real.

## 9. Funcionalidades del prototipo

La aplicación cuenta con cuatro módulos principales:

### Resumen ejecutivo

Visualización de indicadores generales, distribución
de prioridades y alertas por mercado.

### Gestión de inventarios

Consulta de productos mediante filtros de mercado,
categoría, prioridad y calidad del historial.
Incluye búsqueda y paginación de resultados.

### Análisis individual

Consulta detallada de un SKU, comportamiento histórico,
estimación predictiva, prioridad y comparación con
el método de referencia.

### Rendimiento predictivo

Presentación de métricas, comparación de modelos,
análisis de errores, importancia de variables
y limitaciones metodológicas.

## 10. Arquitectura

Datos originales
    -> Auditoría y preprocesamiento
    -> Ingeniería de variables
    -> Entrenamiento y evaluación
    -> Generación de predicciones
    -> Base de datos SQLite
    -> Dashboard Streamlit
    -> Apoyo a decisiones

La base de datos contiene seis tablas relacionales,
cuatro vistas y seis índices explícitos.

## 11. Estructura del proyecto

    TFG-LOURDES/
    |-- .streamlit/
    |-- app/
    |   |-- dashboard.py
    |-- data/
    |   |-- raw/
    |   |-- processed/
    |-- database/
    |-- docs/
    |-- models/
    |-- notebooks/
    |-- outputs/
    |   |-- figures/
    |   |-- metrics/
    |-- src/
    |-- tests/
    |   |-- test_prototipo.py
    |-- .gitignore
    |-- requirements.txt
    |-- README.md

Los datos, modelos entrenados y bases de datos generadas
se excluyen del control de versiones.

## 12. Instalación y ejecución

Instalar las dependencias:

    python -m pip install -r requirements.txt

Obtener los datos originales y colocarlos en data/raw/.

Ejecutar los scripts de procesamiento, entrenamiento,
evaluación y generación de la base de datos en el orden
establecido en la guía de instalación.

Iniciar la aplicación:

    python -m streamlit run app/dashboard.py

Acceder desde el navegador:

    http://127.0.0.1:8501

## 13. Pruebas automatizadas

Ejecutar:

    python tests/test_prototipo.py

Resultados registrados durante el desarrollo:

- Pruebas ejecutadas: 28.
- Pruebas aprobadas: 28.
- Fallos: 0.
- Errores: 0.
- Porcentaje de aprobación: 100 %.

Las pruebas verifican la integridad de los datos,
consistencia de resultados, consultas, reglas de
priorización y restricciones de acceso a SQLite.

El porcentaje de aprobación de las pruebas técnicas
no equivale a la precisión predictiva del modelo.

## 14. Seguridad

El prototipo se ejecuta localmente y utiliza consultas
parametrizadas y conexiones de solo lectura para
la visualización de información.

No incluye autenticación multiusuario ni integración
con sistemas productivos externos.

## 15. Limitaciones

- Los datos corresponden al año 2021.
- El stock objetivo de entrenamiento fue simulado.
- No se dispone de etiquetas reales de abril de 2021.
- La evaluación no constituye una validación temporal
  independiente.
- El objetivo predictivo se encuentra limitado a 31.
- El modelo no identifica todos los casos críticos.
- Los historiales incompletos utilizan un método
  alternativo cuyo rendimiento no fue validado
  específicamente para ese subconjunto.
- No se comprobaron beneficios económicos reales.
- El prototipo no automatiza decisiones de reposición.

## 16. Documentación

La documentación complementaria se organiza en docs/:

- Guía de instalación.
- Manual de usuario.
- Diccionario de datos.
- Registro de pruebas funcionales.

## 17. Finalidad académica

Proyecto desarrollado como Trabajo Final de Grado
de la Licenciatura en Ciencias de Datos,
Universidad Siglo 21, durante 2026.
