
from pathlib import Path
import sqlite3
import unittest
import json
import pandas as pd
import time

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "database/inventarios.db"
M = ROOT / "outputs/metrics"

M.mkdir(parents=True, exist_ok=True)


class PruebasPrototipo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.conn = sqlite3.connect(
            DB.resolve().as_uri() + "?mode=ro",
            uri=True
        )
        cls.conn.execute("PRAGMA foreign_keys = ON")
        cls.conn.execute("PRAGMA query_only = ON")

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def consultar(self, sql, parametros=()):
        return self.conn.execute(
            sql, parametros
        ).fetchone()[0]

    def test_01_integridad_sqlite(self):
        self.assertEqual(
            self.consultar("PRAGMA integrity_check"),
            "ok"
        )

    def test_02_claves_foraneas(self):
        errores = self.conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()
        self.assertEqual(len(errores), 0)

    def test_03_cantidad_tablas(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
        """), 6)

    def test_04_cantidad_vistas(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM sqlite_master
            WHERE type = 'view'
        """), 4)

    def test_05_cantidad_productos(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM productos
        """), 551472)

    def test_06_unicidad_sku(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) - COUNT(DISTINCT sku)
            FROM predicciones
        """), 0)

    def test_07_consistencia_tablas(self):
        for tabla in [
            "productos",
            "historial_resumido",
            "predicciones",
            "vw_inventarios"
        ]:
            self.assertEqual(
                self.consultar(
                    f"SELECT COUNT(*) FROM {tabla}"
                ),
                551472,
                tabla
            )

    def test_08_stock_objetivo(self):
        self.assertEqual(self.consultar("""
            SELECT SUM(target_stock)
            FROM predicciones
        """), 9964808)

    def test_09_stock_positivo(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM predicciones
            WHERE target_stock <= 0
            OR target_stock IS NULL
        """), 0)

    def test_10_rango_estimaciones(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM predicciones
            WHERE dias_estimados < 1
            OR dias_estimados > 31
            OR dias_estimados IS NULL
        """), 0)

    def test_11_alertas_criticas(self):
        self.assertEqual(self.consultar("""
            SELECT SUM(alerta_critica)
            FROM predicciones
        """), 125576)

    def test_12_coherencia_alertas(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM predicciones
            WHERE alerta_critica <>
                CASE
                    WHEN dias_estimados <= 7 THEN 1
                    ELSE 0
                END
        """), 0)

    def test_13_coherencia_prioridades(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM predicciones
            WHERE prioridad <>
                CASE
                    WHEN dias_estimados IS NULL
                        THEN 'Sin estimacion'
                    WHEN dias_estimados <= 7
                        THEN 'Critica'
                    WHEN dias_estimados <= 15
                        THEN 'Alta'
                    WHEN dias_estimados <= 30
                        THEN 'Media'
                    ELSE 'Baja'
                END
        """), 0)

    def test_14_distribucion_prioridades(self):
        esperado = {
            "Critica": 125576,
            "Alta": 135032,
            "Media": 230843,
            "Baja": 60021
        }

        obtenido = dict(self.conn.execute("""
            SELECT prioridad, COUNT(*)
            FROM predicciones
            GROUP BY prioridad
        """).fetchall())

        self.assertEqual(obtenido, esperado)

    def test_15_historial_completo(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM historial_resumido
            WHERE calidad_historial = 'Completo'
        """), 534241)

    def test_16_historial_incompleto(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM historial_resumido
            WHERE calidad_historial = 'Incompleto'
        """), 17231)

    def test_17_baseline_alternativo(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM vw_inventarios
            WHERE calidad_historial = 'Incompleto'
            AND (
                modelo IS NULL
                OR modelo <> 'baseline'
                OR requiere_revision_datos <> 1
                OR prediccion_baseline IS NULL
                OR dias_estimados IS NULL
                OR ABS(
                    dias_estimados - prediccion_baseline
                ) > 0.000001
            )
        """), 0)

    def test_18_cobertura_historica(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM historial_resumido
            WHERE cobertura < 0
            OR cobertura > 1
            OR dias_observados < 0
            OR dias_observados > 28
            OR ABS(
                cobertura - dias_observados / 28.0
            ) > 0.000001
        """), 0)

    def test_19_filtro_argentina(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM vw_inventarios
            WHERE mercado = ?
        """, ("Argentina",)), 49257)

    def test_20_filtro_criticos_argentina(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM vw_inventarios
            WHERE mercado = ?
            AND prioridad = ?
        """, ("Argentina", "Critica")), 10714)

    def test_21_consulta_individual(self):
        resultado = self.conn.execute("""
            SELECT mercado, target_stock,
                   dias_estimados, prioridad
            FROM vw_inventarios
            WHERE sku = ?
        """, (55,)).fetchone()

        self.assertEqual(
            resultado,
            ("Argentina", 1, 1.0, "Critica")
        )

    def test_22_sku_inexistente(self):
        self.assertEqual(self.consultar("""
            SELECT COUNT(*) FROM vw_inventarios
            WHERE sku = ?
        """, (-1,)), 0)

    def test_23_paginacion(self):
        consulta = """
            SELECT sku FROM vw_inventarios
            ORDER BY orden_prioridad,
                     dias_estimados, sku
            LIMIT ? OFFSET ?
        """

        p1 = self.conn.execute(
            consulta, (100, 0)
        ).fetchall()

        p2 = self.conn.execute(
            consulta, (100, 100)
        ).fetchall()

        self.assertEqual(len(p1), 100)
        self.assertEqual(len(p2), 100)
        self.assertTrue(
            set(p1).isdisjoint(set(p2))
        )

    def test_24_modelo_seleccionado(self):
        modelos = self.conn.execute("""
            SELECT modelo FROM modelos
            WHERE seleccionado = 1
        """).fetchall()

        self.assertEqual(
            modelos,
            [("hist_gradient_boosting",)]
        )

    def test_25_metricas_evaluacion(self):
        df = pd.read_csv(
            M / "comparacion_evaluacion_final.csv"
        )

        modelo = df.loc[
            df.modelo.eq("hist_gradient_boosting")
        ].iloc[0]

        baseline = df.loc[
            df.modelo.eq("baseline")
        ].iloc[0]

        self.assertEqual(
            int(modelo.cantidad_sku), 90890
        )

        self.assertAlmostEqual(
            modelo.mae, 6.932218, places=5
        )

        self.assertAlmostEqual(
            modelo.recall_7d, 0.403236, places=5
        )

        self.assertAlmostEqual(
            modelo.f1_7d, 0.507008, places=5
        )

        self.assertLess(modelo.mae, baseline.mae)

        reduccion = (
            (baseline.mae - modelo.mae)
            / baseline.mae * 100
        )

        self.assertAlmostEqual(
            reduccion, 30.311087, places=4
        )

    def test_26_matriz_confusion(self):
        resumen = json.loads(
            (M / "resumen_evaluacion.json")
            .read_text(encoding="utf-8")
        )

        vp = resumen["verdaderos_positivos"]
        vn = resumen["verdaderos_negativos"]
        fp = resumen["falsos_positivos"]
        fn = resumen["falsos_negativos"]

        self.assertEqual(vp, 9297)
        self.assertEqual(vn, 63513)
        self.assertEqual(fp, 4321)
        self.assertEqual(fn, 13759)

        self.assertEqual(
            vp + vn + fp + fn, 90890
        )

    def test_27_conexion_solo_lectura(self):
        conn = sqlite3.connect(
            DB.resolve().as_uri() + "?mode=ro",
            uri=True
        )

        try:
            with self.assertRaisesRegex(
                sqlite3.OperationalError,
                "readonly"
            ):
                conn.execute("""
                    CREATE TABLE prueba_escritura (
                        id INTEGER
                    )
                """)
        finally:
            conn.close()

    def test_28_archivos_prototipo(self):
        archivos = [
            ROOT / "app/dashboard.py",
            ROOT / ".streamlit/config.toml",
            DB,
            ROOT / "models/hist_gradient_boosting.joblib",
            M / "metricas_validacion.csv",
            M / "comparacion_evaluacion_final.csv",
            M / "resumen_evaluacion.json",
            M / "resumen_predicciones.json",
            M / "resumen_base_datos.json"
        ]

        for archivo in archivos:
            self.assertTrue(
                archivo.exists(),
                f"No existe: {archivo}"
            )
            self.assertGreater(
                archivo.stat().st_size, 0
            )


# ============================================================
# REGISTRO AUTOMATICO DE RESULTADOS
# ============================================================

class RegistroPruebas(unittest.TextTestResult):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.registros = []
        self.inicio = 0

    def startTest(self, test):
        self.inicio = time.perf_counter()
        super().startTest(test)

    def registrar(self, test, estado, detalle=""):
        self.registros.append({
            "prueba": test.id().split(".")[-1],
            "estado": estado,
            "segundos": round(
                time.perf_counter() - self.inicio, 4
            ),
            "detalle": detalle
        })

    def addSuccess(self, test):
        super().addSuccess(test)
        self.registrar(test, "APROBADA")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.registrar(
            test, "FALLIDA", str(err[1])
        )

    def addError(self, test, err):
        super().addError(test, err)
        self.registrar(
            test, "ERROR", str(err[1])
        )


# ============================================================
# EJECUCION PRINCIPAL
# ============================================================

if __name__ == "__main__":

    inicio = time.perf_counter()

    print("=" * 65)
    print("ETAPA 10 - PRUEBAS AUTOMATIZADAS")
    print("=" * 65)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        PruebasPrototipo
    )

    runner = unittest.TextTestRunner(
        verbosity=2,
        resultclass=RegistroPruebas
    )

    resultado = runner.run(suite)

    aprobadas = sum(
        r["estado"] == "APROBADA"
        for r in resultado.registros
    )

    resumen = {
        "pruebas_ejecutadas": resultado.testsRun,
        "pruebas_aprobadas": aprobadas,
        "fallos_registrados": len(resultado.failures),
        "errores_registrados": len(resultado.errors),
        "porcentaje_aprobacion": round(
            aprobadas / resultado.testsRun * 100, 2
        ) if resultado.testsRun else 0,
        "resultado_general": (
            "APROBADO"
            if resultado.wasSuccessful()
            else "REQUIERE CORRECCIONES"
        ),
        "segundos_ejecucion": round(
            time.perf_counter() - inicio, 2
        )
    }

    pd.DataFrame(
        resultado.registros
    ).to_csv(
        M / "resultados_pruebas.csv",
        index=False,
        encoding="utf-8-sig"
    )

    (M / "resumen_pruebas.json").write_text(
        json.dumps(
            resumen,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nRESUMEN DE PRUEBAS")

    print(json.dumps(
        resumen,
        indent=4,
        ensure_ascii=False
    ))

    print("\nArchivos de evidencia generados:")
    print(M / "resultados_pruebas.csv")
    print(M / "resumen_pruebas.json")

    print("=" * 65)
    print("ETAPA 10 - EJECUCION FINALIZADA")
    print("=" * 65)

    raise SystemExit(
        0 if resultado.wasSuccessful() else 1
    )
