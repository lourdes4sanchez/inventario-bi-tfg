
# Guía de instalación y ejecución

## INVENTARIO BI

Sistema de Analítica Predictiva para la Gestión de Inventarios en Mercado Libre.

Trabajo Final de Grado.
Universidad Siglo 21.
Licenciatura en Ciencias de Datos.
Modalidad: Prototipo Tecnológico.

## 1. Requisitos técnicos

Entorno utilizado durante el desarrollo:

- Sistema operativo: Windows.
- Python: 3.13.12.
- Git: 2.56.0.windows.4.
- SQLite: 3.50.4.
- Editor: Visual Studio Code.
- Navegador web.

Se recomienda disponer de 16 GB de memoria RAM y al menos 10 GB de almacenamiento libre.

Estos valores son recomendaciones orientativas, no requisitos mínimos certificados.

## 2. Instalación de dependencias

Abrir una terminal en la carpeta raíz del proyecto.

Crear un entorno virtual:

    python -m venv .venv

Activar el entorno en PowerShell:

    .\.venv\Scripts\Activate.ps1

Instalar las dependencias:

    python -m pip install -r requirements.txt

Verificar las dependencias:

    python -m pip check

## 3. Preparación de directorios

Desde PowerShell:

    New-Item -ItemType Directory -Force -Path data/raw,data/processed,models,database,outputs/figures,outputs/metrics

## 4. Obtención de los datos

El proyecto utiliza el conjunto de datos correspondiente al Mercado Libre Data Challenge 2021.

Fuente de acceso:

https://www.kaggle.com/datasets/hubot01/meli-data-challenge-2021

Descargar y descomprimir los archivos, respetando las condiciones de acceso y licencia correspondientes.

Colocar los siguientes archivos en data/raw/:

- meli_train_data.parquet
- meli_test_data.csv
- items_static_metadata.jl

Los archivos originales no se distribuyen junto con el repositorio.

## 5. Reconstrucción del prototipo

Ejecutar los siguientes scripts de manera secuencial.

### Etapa 01. Auditoría de datos

    python src/01_auditoria_datos.py

### Etapa 02. Análisis exploratorio

    python src/02_analisis_exploratorio.py

### Etapa 03. Preprocesamiento

    python src/03_preprocesamiento.py

### Etapa 04. Ingeniería de variables

    python src/04_ingenieria_variables.py

### Etapa 05. Entrenamiento de modelos

    python src/05_entrenamiento_modelos.py

### Etapa 06. Evaluación predictiva

    python src/06_evaluacion_modelos.py

### Etapa 07. Generación de predicciones

    python src/07_prediccion_inventarios.py

### Etapa 08. Base de datos SQLite

    python src/08_base_datos.py

Cada etapa debe finalizar correctamente antes de iniciar la siguiente.

El procesamiento y entrenamiento pueden requerir varios minutos dependiendo del equipo utilizado.

## 6. Verificación de la base de datos

Al finalizar la etapa 08 debe existir el archivo:

    database/inventarios.db

Resultados de referencia del desarrollo original:

- 551.472 SKU.
- 125.576 alertas críticas.
- 6 tablas relacionales.
- 4 vistas.
- 6 índices explícitos.
- Integridad SQLite: OK.
- Errores de claves foráneas: 0.
- Tamaño de la base: 232,97 MiB.

## 7. Ejecución de la aplicación

Desde la carpeta raíz:

    python -m streamlit run app/dashboard.py

Abrir el navegador en:

    http://127.0.0.1:8501

La aplicación se ejecuta localmente.

No es necesario instalar extensiones adicionales en el navegador.

## 8. Ejecución de pruebas automatizadas

Abrir otra terminal y ejecutar:

    python tests/test_prototipo.py

Resultado de referencia:

- 28 pruebas ejecutadas.
- 28 pruebas aprobadas.
- 0 fallos.
- 0 errores.
- 100 % de aprobación.

Las pruebas utilizan los resultados de referencia del conjunto de datos y del modelo desarrollado.

Una modificación del dataset, del modelo o de sus parámetros puede requerir actualizar dichas pruebas.

El porcentaje de aprobación de las pruebas técnicas no representa la precisión predictiva del modelo.

## 9. Archivos generados

### data/processed/

Datos preparados y variables predictivas.

### models/

Modelos entrenados.

### database/

Base de datos y estructuras SQL.

### outputs/figures/

Gráficos del análisis y evaluación.

### outputs/metrics/

Indicadores, controles y evidencias técnicas.

## 10. Solución de problemas

### ModuleNotFoundError

Verificar la instalación de las dependencias y el entorno de Python utilizado.

### Base de datos inexistente

Completar las etapas de procesamiento y ejecutar el script 08_base_datos.py.

### Missing ScriptRunContext

No ejecutar dashboard.py directamente con Python.

Utilizar:

    python -m streamlit run app/dashboard.py

### Puerto ocupado

Ejecutar:

    python -m streamlit run app/dashboard.py --server.port 8502

En este caso, acceder a:

    http://127.0.0.1:8502

### Memoria insuficiente

Cerrar aplicaciones innecesarias antes de ejecutar el procesamiento y entrenamiento.

## 11. Consideraciones de seguridad

El prototipo está destinado a ejecución local.

La aplicación consulta SQLite mediante conexiones de solo lectura.

No dispone de autenticación multiusuario ni está diseñada para exposición pública directa.

Se recomienda mantener copias de respaldo de los datos originales, resultados y código fuente.

## 12. Reproducibilidad

El proyecto utiliza semillas aleatorias definidas durante la generación de stock simulado, partición de datos y entrenamiento de modelos.

Se documentan las versiones de las dependencias para facilitar la reproducción de los resultados.

Pueden existir diferencias asociadas al entorno de ejecución y las bibliotecas utilizadas.

La reconstrucción completa desde una instalación independiente aún no ha sido verificada.
