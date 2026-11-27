"""Etapa 04: ingenieria de variables y escenarios retrospectivos."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'data' / 'processed'
M = ROOT / 'outputs' / 'metrics'
F = ROOT / 'outputs' / 'figures'
M.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)
print('ETAPA 04 - INGENIERIA DE VARIABLES', flush=True)
with np.load(P / 'historial_diario.npz', allow_pickle=False) as d:
    sku, ventas, actividad, observado, fechas = [d[k] for k in ('sku','ventas','actividad','observado','fechas')]
metadata = pd.read_parquet(P / 'metadata_limpia.parquet')
test = pd.read_csv(ROOT / 'data/raw/meli_test_data.csv')
assert ventas.shape == actividad.shape == observado.shape == (660916,59)
assert fechas[0] == np.datetime64('2021-02-01') and fechas[-1] == np.datetime64('2021-03-31')
assert metadata.sku.is_unique and test.sku.is_unique

def div(a,b):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)

def features(pos,start,end):
    parts=[]
    for i in range(0,len(pos),50000):
        ix=pos[i:i+50000]
        o=observado[ix,start:end]
        v=np.where(o,ventas[ix,start:end],np.nan)
        a=np.where(o,actividad[ix,start:end],np.nan)
        n=o.sum(1); total=np.nansum(v,axis=1); total[n==0]=np.nan
        med=np.full(len(ix),np.nan); std=med.copy(); mx=med.copy(); ok=n>0
        med[ok]=np.nanmedian(v[ok],axis=1); std[ok]=np.nanstd(v[ok],axis=1); mx[ok]=np.nanmax(v[ok],axis=1)
        n7=o[:,-7:].sum(1); n14=o[:,-14:].sum(1)
        s7=np.nansum(v[:,-7:],axis=1); s14=np.nansum(v[:,-14:],axis=1)
        s7[n7==0]=np.nan; s14[n14==0]=np.nan
        m7=div(s7,n7); m14=div(s14,n14)
        positive=(v>0).sum(1); zeros=(v==0).sum(1)
        last=np.where(v>0,np.arange(end-start),-1).max(1)
        minutes=np.nansum(a,axis=1); minutes[n==0]=np.nan
        parts.append(pd.DataFrame(dict(sku=sku[ix],dias_observados=n,cobertura=n/28,ventas_totales=total,ventas_media=div(total,n),ventas_mediana=med,ventas_std=std,ventas_max=mx,ventas_7d=s7,ventas_14d=s14,media_7d=m7,media_14d=m14,cobertura_7d=n7/7,cobertura_14d=n14/14,dias_con_ventas=positive,dias_sin_ventas=zeros,frecuencia_ventas=div(positive,n),proporcion_ceros=div(zeros,n),dias_desde_ultima_venta=np.where(last>=0,end-start-1-last,np.nan),sin_venta_observada=(last==-1).astype('int8'),tendencia_ventas=m7-div(np.nansum(v[:,:-7],axis=1),o[:,:-7].sum(1)),minutos_activos_media=div(minutes,n),ventas_dia_activo=div(total,minutes/1440))))
        print(f'Variables: {min(i+50000,len(pos)):,}/{len(pos):,}',flush=True)
    return pd.concat(parts,ignore_index=True).merge(metadata[['sku','site_id','item_domain_id']],on='sku',validate='one_to_one',how='left')

def stock_features(df):
    df['log_stock_objetivo']=np.log1p(df.target_stock)
    df['log_ventas_totales']=np.log1p(df.ventas_totales)
    df['stock_sobre_venta_media']=div(df.target_stock,df.ventas_media)
    return df

pos=np.flatnonzero(observado[:,:28].all(1)&observado[:,28:58].all(1))
print(f'SKU retrospectivos: {len(pos):,}',flush=True)
train=features(pos,0,28)
rng=np.random.default_rng(42)
train['target_stock']=np.maximum(1,np.ceil(train.ventas_media.to_numpy()*rng.uniform(3,30,len(train)))).astype('int64')
train=stock_features(train)
labels=[]
for i in range(0,len(pos),50000):
    ix=pos[i:i+50000]
    hit=np.cumsum(ventas[ix,28:58],axis=1)>=train.target_stock.iloc[i:i+len(ix)].to_numpy()[:,None]
    labels.append(np.where(hit.any(1),hit.argmax(1)+1,31))
train['dias_objetivo']=np.concatenate(labels)
train['evento_observado']=(train.dias_objetivo<=30).astype('int8')
ix=pd.Index(sku).get_indexer(test.sku)
assert (ix>=0).all()
print(f'SKU de prediccion: {len(ix):,}',flush=True)
pred=stock_features(features(ix,31,59).merge(test[['sku','target_stock']],on='sku',validate='one_to_one'))
variables=[c for c in train if c not in ['sku','dias_objetivo','evento_observado']]
assert set(variables)==set(pred)-{'sku'}
assert train.sku.is_unique and pred.sku.is_unique and len(pred)==len(test)
assert train.dias_objetivo.between(1,31).all() and train.cobertura.eq(1).all()
assert train.target_stock.gt(0).all() and pred.target_stock.gt(0).all()
for df,name in [(train,'train'),(pred,'prediccion')]:
    quality=pd.DataFrame({'variable':df.columns,'tipo':df.dtypes.astype(str).values,'nulos':df.isna().sum().values,'porcentaje_nulos':df.isna().mean().values*100})
    quality.to_csv(M/f'calidad_variables_{name}.csv',index=False)
    print(quality.to_string(index=False))
train.to_parquet(P/'dataset_modelado.parquet',index=False)
pred.to_parquet(P/'dataset_prediccion.parquet',index=False)
dist=train.dias_objetivo.value_counts().sort_index()
dist.to_csv(M/'distribucion_variable_objetivo.csv')
train.target_stock.describe().to_csv(M/'stock_simulado_estadisticas.csv')
train.groupby('site_id').evento_observado.agg(['count','sum','mean']).to_csv(M/'eventos_por_mercado.csv')
plt.figure(figsize=(12,6)); plt.bar(dist.index,dist.values,color=['#C58B52' if x==31 else '#35689A' for x in dist.index]); plt.xlabel('Dias (31 = no alcanzado en 30 dias)'); plt.ylabel('Cantidad de SKU'); plt.title('Distribucion del tiempo hasta el stock objetivo'); plt.tight_layout(); plt.savefig(F/'11_distribucion_objetivo.png',dpi=300); plt.close()
for values,name,title,xlabel in [(np.log1p(train.target_stock),'12_stock_simulado.png','Stock retrospectivo simulado','Logaritmo natural de (1 + stock)'),(pred.cobertura*100,'13_cobertura_prediccion.png','Cobertura historica de prediccion','Porcentaje de dias observados')]:
    plt.figure(figsize=(10,6)); plt.hist(values,bins=50); plt.title(title); plt.xlabel(xlabel); plt.ylabel('Cantidad de SKU'); plt.tight_layout(); plt.savefig(F/name,dpi=300); plt.close()
summary=dict(semilla=42,ventana_historica=28,horizonte_prediccion=30,sku_modelado=len(train),sku_prediccion=len(pred),cantidad_variables_predictoras=len(variables),variables_predictoras=variables,eventos_observados=int(train.evento_observado.sum()),no_alcanzados_en_30_dias=int((train.evento_observado==0).sum()),porcentaje_eventos=float(train.evento_observado.mean()*100),prediccion_historial_completo=int(pred.cobertura.eq(1).sum()),prediccion_historial_incompleto=int(pred.cobertura.lt(1).sum()),prediccion_sin_datos_en_ventana=int(pred.dias_observados.eq(0).sum()),periodo_variables_train='2021-02-01 a 2021-02-28',periodo_etiquetas='2021-03-01 a 2021-03-30',periodo_variables_prediccion='2021-03-04 a 2021-03-31',periodo_prediccion='2021-04-01 a 2021-04-30',stock_retrospectivo='Simulado a partir de ventas medias de febrero',codigo_31='Stock objetivo no alcanzado en 30 dias')
(M/'resumen_ingenieria_variables.json').write_text(json.dumps(summary,indent=4,ensure_ascii=False),encoding='utf-8')
print(json.dumps(summary,indent=4,ensure_ascii=False)); print(dist.to_string()); print(train.target_stock.describe()); print('INGENIERIA DE VARIABLES FINALIZADA',flush=True)
