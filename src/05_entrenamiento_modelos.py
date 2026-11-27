
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score
)
from threadpoolctl import threadpool_limits


# ============================================================
# 1. CONFIGURACION DE DIRECTORIOS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

P = ROOT / 'data/processed'
M = ROOT / 'outputs/metrics'
MOD = ROOT / 'models'

M.mkdir(parents=True, exist_ok=True)
MOD.mkdir(exist_ok=True)

print("=" * 65)
print("ETAPA 05 - ENTRENAMIENTO DE MODELOS")
print("=" * 65, flush=True)


# ============================================================
# 2. CARGA Y VALIDACION DE DATOS
# ============================================================

df = pd.read_parquet(P / 'dataset_modelado.parquet')

meta = pd.read_parquet(
    P / 'metadata_limpia.parquet',
    columns=['sku', 'item_id']
)

df = df.merge(
    meta,
    on='sku',
    validate='one_to_one'
)

assert len(df) == 604230
assert df.sku.is_unique
assert df.item_id.notna().all()

print(f"SKU disponibles: {len(df):,}", flush=True)


# ============================================================
# 3. SELECCION DE VARIABLES
# ============================================================

cat = [
    'site_id',
    'item_domain_id'
]

exclude = [
    'sku',
    'item_id',
    'dias_objetivo',
    'evento_observado',
    'dias_observados',
    'cobertura',
    'cobertura_7d',
    'cobertura_14d'
]

cols = [c for c in df if c not in exclude]
num = [c for c in cols if c not in cat]

X = df[cols]
y = df.dias_objetivo.to_numpy()
groups = df.item_id.to_numpy()

print(f"Variables utilizadas: {len(cols)}")
print(f"Variables numericas: {len(num)}")
print(f"Variables categoricas: {len(cat)}", flush=True)


# ============================================================
# 4. PARTICIONAMIENTO POR GRUPOS
# ============================================================

a, b = next(
    GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    ).split(X, y, groups)
)

v, t = next(
    GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=43
    ).split(
        X.iloc[b],
        y[b],
        groups[b]
    )
)

v, t = b[v], b[t]

assert not (
    set(groups[a]) & set(groups[v])
    or set(groups[a]) & set(groups[t])
    or set(groups[v]) & set(groups[t])
)

assert len(a) + len(v) + len(t) == len(df)

print("\nPARTICIONAMIENTO DE DATOS")
print(f"Entrenamiento: {len(a):,}")
print(f"Validacion: {len(v):,}")
print(f"Evaluacion final: {len(t):,}", flush=True)

particiones = pd.DataFrame({
    'sku': df.sku,
    'particion': np.select(
        [
            np.isin(np.arange(len(df)), a),
            np.isin(np.arange(len(df)), v)
        ],
        [
            'train',
            'validacion'
        ],
        default='evaluacion'
    )
})

particiones.to_parquet(
    P / 'particiones_modelado.parquet',
    index=False
)


# ============================================================
# 5. MODELO BASELINE
# ============================================================

def baseline(x):

    rate = x.ventas_media.to_numpy()
    stock = x.target_stock.to_numpy()

    pred = np.divide(
        stock,
        rate,
        out=np.full(len(x), 31.0, dtype=float),
        where=rate > 0
    )

    return np.clip(
        np.ceil(pred),
        1,
        31
    )


# ============================================================
# 6. METRICAS DE EVALUACION
# ============================================================

def scores(actual, pred):

    pred = np.clip(pred, 1, 31)

    return {
        'mae': float(
            mean_absolute_error(actual, pred)
        ),

        'rmse': float(
            np.sqrt(
                mean_squared_error(actual, pred)
            )
        ),

        'r2': float(
            r2_score(actual, pred)
        ),

        'precision_7d': float(
            precision_score(
                actual <= 7,
                pred <= 7,
                zero_division=0
            )
        ),

        'recall_7d': float(
            recall_score(
                actual <= 7,
                pred <= 7,
                zero_division=0
            )
        ),

        'f1_7d': float(
            f1_score(
                actual <= 7,
                pred <= 7,
                zero_division=0
            )
        )
    }


# ============================================================
# 7. EVALUACION DEL BASELINE
# ============================================================

results = []
predictions = {}
models = {}

print("\nEVALUANDO BASELINE", flush=True)

p = baseline(X.iloc[v])

predictions['baseline'] = p

results.append(
    dict(
        modelo='baseline',
        segundos=0,
        **scores(y[v], p)
    )
)

print(results[-1], flush=True)


# ============================================================
# 8. CONFIGURACION DE MODELOS
# ============================================================

algoritmos = [

    (
        'random_forest',

        RandomForestRegressor(
            n_estimators=60,
            max_depth=16,
            min_samples_leaf=15,
            max_features=0.8,
            n_jobs=2,
            random_state=42
        )
    ),

    (
        'hist_gradient_boosting',

        HistGradientBoostingRegressor(
            loss='absolute_error',
            max_iter=150,
            max_leaf_nodes=31,
            learning_rate=0.1,
            early_stopping=False,
            random_state=42
        )
    )
]


# ============================================================
# 9. ENTRENAMIENTO DE MODELOS
# ============================================================

for name, est in algoritmos:

    print("\n" + "=" * 65)
    print(f"ENTRENANDO: {name}")
    print("=" * 65, flush=True)

    if name == 'random_forest':

        pre = ColumnTransformer([

            (
                'num',

                SimpleImputer(
                    strategy='median',
                    add_indicator=True
                ),

                num
            ),

            (
                'cat',

                OneHotEncoder(
                    handle_unknown='ignore',
                    max_categories=32,
                    sparse_output=False
                ),

                cat
            )
        ])

    else:

        pre = ColumnTransformer([

            (
                'num',
                'passthrough',
                num
            ),

            (
                'cat',

                OrdinalEncoder(
                    handle_unknown='use_encoded_value',
                    unknown_value=np.nan,
                    max_categories=128
                ),

                cat
            )
        ])

        est.set_params(
            categorical_features=(
                [False] * len(num)
                + [True] * len(cat)
            )
        )

    model = Pipeline([
        ('pre', pre),
        ('model', est)
    ])

    start = time.perf_counter()

    with threadpool_limits(limits=2):

        model.fit(
            X.iloc[a],
            y[a]
        )

        p = np.clip(
            model.predict(X.iloc[v]),
            1,
            31
        )

    elapsed = time.perf_counter() - start

    models[name] = model
    predictions[name] = p

    row = dict(
        modelo=name,
        segundos=elapsed,
        **scores(y[v], p)
    )

    results.append(row)

    joblib.dump(
        model,
        MOD / f'{name}.joblib',
        compress=3
    )

    print(f"Modelo guardado: {name}")
    print(f"Tiempo: {elapsed:.2f} segundos")
    print(row, flush=True)


# ============================================================
# 10. COMPARACION Y SELECCION DEL MODELO
# ============================================================

res = pd.DataFrame(results).sort_values('mae')

res.to_csv(
    M / 'metricas_validacion.csv',
    index=False
)

winner = res.iloc[0].modelo

print("\n" + "=" * 65)
print("RESULTADOS DE VALIDACION")
print("=" * 65)

print(res.to_string(index=False))

print(
    "\nGANADOR POR MAE DE VALIDACION:",
    winner,
    flush=True
)


# ============================================================
# 11. EVALUACION FINAL INDEPENDIENTE
# ============================================================

with threadpool_limits(limits=2):

    if winner == 'baseline':

        p = baseline(X.iloc[t])

    else:

        p = np.clip(
            models[winner].predict(X.iloc[t]),
            1,
            31
        )

final = pd.DataFrame([

    dict(
        modelo=winner,
        **scores(y[t], p)
    )
])

final.to_csv(
    M / 'metricas_evaluacion_final.csv',
    index=False
)

evaluacion = pd.DataFrame({

    'sku': df.sku.iloc[t].to_numpy(),

    'site_id': df.site_id.iloc[t].to_numpy(),

    'real': y[t],

    'prediccion': p,

    'baseline': baseline(X.iloc[t])
})

evaluacion.to_parquet(
    P / 'evaluacion_final.parquet',
    index=False
)


# ============================================================
# 12. REGISTRO DE CONFIGURACION
# ============================================================

configuracion = {

    'ganador': winner,

    'variables': cols,

    'excluidas': exclude,

    'semilla': 42,

    'train': len(a),

    'validacion': len(v),

    'evaluacion': len(t),

    'objetivo': (
        'Dias limitados a 31; '
        '31 significa no alcanzado en 30 dias'
    )
}

(
    M / 'configuracion_modelado.json'
).write_text(

    json.dumps(
        configuracion,
        indent=2,
        ensure_ascii=False
    ),

    encoding='utf-8'
)


# ============================================================
# 13. RESULTADOS FINALES
# ============================================================

print("\n" + "=" * 65)
print("METRICAS DE EVALUACION FINAL")
print("=" * 65)

print(final.to_string(index=False))

print("\nModelos guardados en:", MOD)
print("Metricas guardadas en:", M)

print("\n" + "=" * 65)
print("ENTRENAMIENTO FINALIZADO")
print("=" * 65, flush=True)
