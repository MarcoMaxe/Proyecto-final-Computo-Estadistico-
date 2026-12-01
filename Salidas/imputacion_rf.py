"""
imputacion_rf.py - Random Forest (estilo MissForest) para variables categoricas y numericas
===========================================================================================
Usa EXACTAMENTE los mismos datos, escenarios y metricas que la red neuronal (comun.py), asi la
comparacion es justa. Requiere comun.py en la misma carpeta y haber ejecutado (con comun.py): split y prepare.

Etapas:
    python imputacion_rf.py tune        # (opcional) busqueda aleatoria de hiperparametros del bosque
    python imputacion_rf.py fit         # entrena el imputador y lo guarda
    python imputacion_rf.py evaluate    # esconde celdas, imputa y mide la precision (exporta CSV/Excel/imagenes)
    python imputacion_rf.py comparar    # junta los resultados de la red y del bosque en una sola tabla/imagen
    python imputacion_rf.py diagnostico # explica el accuracy variable por variable
    python imputacion_rf.py apply       # imputa los faltantes REALES (con tope de filas, el bosque es lento)

Como funciona:
    Para cada variable imputable se entrena un bosque (clasificador si es categorica, regresor si es numerica)
    que la predice a partir de TODAS las demas. Los vacios se rellenan primero con moda/media y se repite
    varias rondas. Los NULL de pase se marcan con un valor centinela y NUNCA se imputan.
    (v2) Cada bosque recibe ademas el perfil geografico DE SU PROPIA variable (frecuencia de cada categoria entre
    las viviendas observadas del mismo municipio x tamano de localidad; leave-one-out en el entrenamiento).
"""
import argparse
import json
import os
import random
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import comun as C

warnings.filterwarnings('ignore')

# ======================================================================
# CONFIGURACION DEL BOSQUE  (EDITA ESTA SECCION)
# ======================================================================
CFG_RF = {
    'n_rf_train': 50_000,            # filas con las que se entrena (el bosque es lento: usa una muestra)
    'train_miss_rates': (0.1, 0.3, 0.5),   # % de celdas escondidas al entrenar (un tercio de las filas por tasa)
    'base_params': {'n_estimators': 60, 'max_depth': 12, 'min_samples_leaf': 5,
                    'max_features_cat': 'sqrt', 'max_features_num': 0.33, 'max_iter': 2, 'pasadas': 2},
    'n_jobs': -1,                    # nucleos de CPU (-1 = todos)
    'impute_chunk': 50_000,          # filas por bloque al imputar (controla memoria)
    'n_trials': 6,                   # intentos de la busqueda aleatoria
    'tune_train': 20_000,
    'tune_val': 10_000,
    'apply_max_rows': 1_000_000,     # tope de filas en `apply` (None = toda la tabla; puede tardar muchisimo)
    'apply_chunk': 100_000,
    'seed': 2026,
    'etiqueta_dae': 'dae',           # prefijo de los resultados de la red que `comparar` debe usar
    'meta_objetivo': 0.95,           # meta de accuracy que usa `diagnostico` (p. ej. --set meta_objetivo=0.90)
}


def P(*parts):
    return C.P(C.CFG, *parts)


# ======================================================================
# 1. IMPUTADOR
# ======================================================================
class MissForestMixto:
    """Un bosque por variable imputable; admite categoricas (clasificador) y numericas (regresor)."""

    def __init__(self, meta, params, n_jobs=-1, seed=0):
        self.meta, self.p, self.n_jobs, self.seed = meta, params, n_jobs, seed
        self.modelos, self.orden = {}, []

    # --- matriz de caracteristicas: categoria/valor; pase = centinela; faltante = relleno inicial ---
    def _matriz(self, Xc, Xn, S):
        m = self.meta
        A = np.concatenate([Xc.astype('float32'), Xn.astype('float32')], axis=1)
        for j in range(m['d']):
            A[S[:, j] == 1, j] = m['moda'][j] if j < m['dc'] else 0.0     # relleno inicial: moda / media
            A[S[:, j] == 2, j] = C.SENTINELA_PASE                          # nulo de pase (correcto)
        return A

    def _modelo(self, j):
        p = self.p
        comunes = dict(n_estimators=p['n_estimators'], max_depth=p['max_depth'], min_samples_leaf=p['min_samples_leaf'],
                       n_jobs=self.n_jobs, random_state=self.seed)
        if j < self.meta['dc']:
            return RandomForestClassifier(max_features=p['max_features_cat'], **comunes)
        return RandomForestRegressor(max_features=p['max_features_num'], **comunes)

    def fit(self, Xc, Xn, S, g=None, S_orig=None):
        """S = estados con celdas extra escondidas; S_orig = estados originales (para el leave-one-out del perfil)."""
        m = self.meta
        A = self._matriz(Xc, Xn, S)
        d = m['d']
        PF = {}
        if m.get('geo') is not None:
            if g is None or S_orig is None:
                raise ValueError('El modelo usa perfil geografico: pasa g y S_orig a fit().')
            PF = {j: C.geo_perfil_variable(m, g, j, Xc, Xn, S_orig, loo=True) for j in m['imp_idx']}
        self.orden = sorted(m['imp_idx'], key=lambda j: int((S[:, j] == 1).sum()))
        for it in range(self.p['max_iter']):
            for j in self.orden:
                obs, oculta = S[:, j] == 0, S[:, j] == 1
                if obs.sum() < 50:
                    continue
                cols = [k for k in range(d) if k != j]
                F = A[:, cols]
                if j in PF:
                    F = np.concatenate([F, PF[j]], axis=1)
                y = A[obs, j].astype('int64') if j < m['dc'] else A[obs, j]
                mod = self._modelo(j)
                mod.fit(F[obs], y)
                if oculta.any():
                    A[oculta, j] = mod.predict(F[oculta])
                self.modelos[j] = mod                          # queda el de la ultima ronda
        return self

    def transform(self, Xc, Xn, S, chunk=50_000, g=None):
        """Devuelve (Pc, Pn): prediccion para las celdas con estado 1 (faltante) de variables imputables."""
        m = self.meta
        Pc = np.zeros((len(S), m['dc']), dtype='uint8')
        Pn = np.zeros((len(S), m['dn']), dtype='float32')
        for a in range(0, len(S), chunk):
            b = min(a + chunk, len(S))
            Sb = S[a:b]
            Xcb, Xnb = np.asarray(Xc[a:b]), np.asarray(Xn[a:b])
            A = self._matriz(Xcb, Xnb, Sb)
            usa_geo = m.get('geo') is not None
            if usa_geo and g is None:
                raise ValueError('El modelo usa perfil geografico: pasa g a transform().')
            gb, PFc = (np.asarray(g[a:b]) if usa_geo else None), {}
            for _ in range(self.p['pasadas']):
                for j in self.orden:
                    oculta = Sb[:, j] == 1
                    if not oculta.any() or j not in self.modelos:
                        continue
                    cols = [k for k in range(m['d']) if k != j]
                    X = A[oculta][:, cols]
                    if usa_geo:
                        if j not in PFc:
                            PFc[j] = C.geo_perfil_variable(m, gb, j, Xcb, Xnb, Sb, loo=False)
                        X = np.concatenate([X, PFc[j][oculta]], axis=1)
                    A[oculta, j] = self.modelos[j].predict(X)
            Pc[a:b] = np.clip(np.rint(A[:, :m['dc']]), 0, None).astype('uint8')
            Pn[a:b] = A[:, m['dc']:]
        return Pc, Pn


def matriz_entrenamiento(cfg, rcfg, meta):
    """Filas de entrenamiento a las que se les esconden celdas al azar (MCAR) con varias tasas.
    Devuelve (Xc, Xn, S con celdas escondidas, S original, g geografico o None)."""
    Xc, Xn, S = C.cargar_arrays(cfg, meta, 'tr', mmap=True, n=rcfg['n_rf_train'])
    G = C.cargar_g(cfg, meta, 'tr', mmap=True, n=rcfg['n_rf_train'])
    Xc, Xn, S = np.asarray(Xc), np.asarray(Xn), np.asarray(S)
    G = None if G is None else np.asarray(G)
    rng = np.random.default_rng(rcfg['seed'])
    S2 = S.copy()
    partes = np.array_split(np.arange(len(S)), len(rcfg['train_miss_rates']))
    for idx, tasa in zip(partes, rcfg['train_miss_rates']):
        M = C.crear_mascara(meta, Xc[idx], Xn[idx], S[idx], 'MCAR', 'porcentaje', tasa, rng)
        sub = S2[idx]
        sub[M] = 1
        S2[idx] = sub
    return Xc, Xn, S2, S, G          # S = estados originales (para el leave-one-out del perfil geografico)


def cargar_params():
    ruta = P('best_params_rf.json')
    if os.path.exists(ruta):
        print('Usando hiperparametros calibrados:', ruta)
        return json.load(open(ruta))
    print('No hay best_params_rf.json: usando base_params de CFG_RF')
    return dict(CFG_RF['base_params'])


# ======================================================================
# 2. ETAPAS
# ======================================================================
def stage_tune(cfg, rcfg):
    meta = C.leer_meta(cfg)
    r2 = dict(rcfg, n_rf_train=rcfg['tune_train'])
    Xc, Xn, S2, S0, G0 = matriz_entrenamiento(cfg, r2, meta)
    Vc, Vn, Vs = C.cargar_arrays(cfg, meta, 'va', n=rcfg['tune_val'])
    Vg = C.cargar_g(cfg, meta, 'va', n=rcfg['tune_val'])
    rng = np.random.default_rng(7)
    M = C.crear_mascara(meta, Vc, Vn, Vs, 'MCAR', 'porcentaje', 0.30, rng)
    Vh = Vs.copy()
    Vh[M] = 1
    Pc0, Pn0 = C.baseline_predicciones(meta, len(Vs))
    space = {'n_estimators': [30, 60, 100], 'max_depth': [8, 12, 16], 'min_samples_leaf': [1, 5, 20],
             'max_features_cat': ['sqrt', 0.5], 'max_features_num': [0.33, 0.6], 'max_iter': [1, 2, 3]}
    random.seed(0)
    filas = []
    for t in range(rcfg['n_trials']):
        p = {k: random.choice(v) for k, v in space.items()}
        p['pasadas'] = 2
        t0 = time.time()
        mod = MissForestMixto(meta, p, rcfg['n_jobs'], 0).fit(Xc, Xn, S2, G0, S0)
        Pc, Pn = mod.transform(Vc, Vn, Vh, g=Vg)
        _, g = C.evaluar_escenario(cfg, meta, Vc, Vn, Vs, M, Pc, Pn, {})
        obj = 0.5 * g.get('acc_micro', 0) + 0.5 * g.get('mejora_rmse_medio', 0)
        filas.append({**p, 'objetivo': obj, 'acc_micro': g.get('acc_micro'), 'mejora_rmse': g.get('mejora_rmse_medio'),
                      'segundos': round(time.time() - t0)})
        print(t, filas[-1])
    res = pd.DataFrame(filas).sort_values('objetivo', ascending=False)
    res.to_csv(P('tuning_rf_resultados.csv'), index=False)
    b = res.iloc[0]
    best = {'n_estimators': int(b['n_estimators']), 'max_depth': int(b['max_depth']),
            'min_samples_leaf': int(b['min_samples_leaf']), 'max_features_cat': b['max_features_cat'],
            'max_features_num': float(b['max_features_num']), 'max_iter': int(b['max_iter']), 'pasadas': 2}
    if isinstance(best['max_features_cat'], (np.floating, float)):
        best['max_features_cat'] = float(best['max_features_cat'])
    json.dump(best, open(P('best_params_rf.json'), 'w'))
    print('Mejores hiperparametros:', best)


def stage_fit(cfg, rcfg):
    meta = C.leer_meta(cfg)
    params = cargar_params()
    Xc, Xn, S2, S0, G0 = matriz_entrenamiento(cfg, rcfg, meta)
    print(f"Entrenando {len(meta['imp_idx'])} bosques con {len(S2):,} filas, {meta['d']} variables, "
          f"{100 * float((S2 == 1).mean()):.0f}% de celdas escondidas en promedio...")
    t0 = time.time()
    mod = MissForestMixto(meta, params, rcfg['n_jobs'], rcfg['seed']).fit(Xc, Xn, S2, G0, S0)
    print(f'Listo en {time.time() - t0:.0f} s')
    joblib.dump(mod, P('rf_imputador.pkl'), compress=3)


def stage_evaluate(cfg, rcfg):
    meta = C.leer_meta(cfg)
    Xc, Xn, S = C.cargar_arrays(cfg, meta, 'te')
    G = C.cargar_g(cfg, meta, 'te')
    n = len(S)
    mod = joblib.load(P('rf_imputador.pkl'))
    Pc0, Pn0 = C.baseline_predicciones(meta, n)
    filas_g, filas_v = [], []
    for mec, texto, nivel, modo, ruta in C.listar_escenarios(cfg):
        M = np.load(ruta)['mask'][:n]
        S_h = S.copy()
        S_h[M] = 1
        base = {'mecanismo': mec, 'modo': modo, 'nivel': nivel, 'nivel_txt': texto}
        rv, g = C.evaluar_escenario(cfg, meta, Xc, Xn, S, M, Pc0, Pn0, {**base, 'metodo': 'baseline', 'semilla': -1})
        filas_v.append(rv)
        filas_g.append({**g, 'segundos': 0.0})
        t0 = time.time()
        Pc, Pn = mod.transform(Xc, Xn, S_h, rcfg['impute_chunk'], g=G)
        seg = time.time() - t0
        rv, g = C.evaluar_escenario(cfg, meta, Xc, Xn, S, M, Pc, Pn, {**base, 'metodo': 'RF', 'semilla': -1})
        filas_v.append(rv)
        filas_g.append({**g, 'segundos': seg})
        print('evaluado', mec, texto, f'({seg:.0f} s)')
    res_g, res_v = pd.DataFrame(filas_g), pd.concat(filas_v, ignore_index=True)
    C.exportar_resultados(cfg, res_g, res_v, 'rf', 'Random Forest')
    pd.set_option('display.width', 200)
    print(C.resumen_metodos(res_g).round(3).to_string(index=False))


def stage_comparar(cfg, rcfg):
    """Junta resultados de la red y del bosque (mismas filas y mismas celdas escondidas)."""
    d = P('resultados')
    ed = rcfg['etiqueta_dae']
    faltan = [f for f in (f'{ed}_global.csv', f'{ed}_por_variable.csv', 'rf_global.csv', 'rf_por_variable.csv')
              if not os.path.exists(os.path.join(d, f))]
    if faltan:
        raise SystemExit(f'Faltan resultados: {faltan}. Ejecuta `evaluate` en imputacion_dae.py y en imputacion_rf.py '
                         f'con los MISMOS tamanos de datos.')
    g = pd.concat([pd.read_csv(os.path.join(d, f'{ed}_global.csv')),
                   pd.read_csv(os.path.join(d, 'rf_global.csv')).query("metodo != 'baseline'")], ignore_index=True)
    v = pd.concat([pd.read_csv(os.path.join(d, f'{ed}_por_variable.csv')),
                   pd.read_csv(os.path.join(d, 'rf_por_variable.csv')).query("metodo != 'baseline'")], ignore_index=True)
    C.exportar_resultados(cfg, g, v, 'comparacion', 'Red neuronal vs Random Forest')
    pd.set_option('display.width', 200)
    print(C.resumen_metodos(g).round(3).to_string(index=False))


def stage_apply(cfg, rcfg):
    meta = C.leer_meta(cfg)
    mod = joblib.load(P('rf_imputador.pkl'))
    dc = meta['dc']
    C.aplicar_imputacion(cfg, meta, lambda Xc, Xn, S, g: mod.transform(Xc[:, :dc], Xn, S, rcfg['impute_chunk'], g=g),
                         'imputado_rf', max_rows=rcfg['apply_max_rows'], chunk=rcfg['apply_chunk'])


def stage_diagnostico(cfg, rcfg):
    C.diagnostico_resultados(cfg, 'rf', 'RF', rcfg['meta_objetivo'])


STAGES = {'diagnostico': stage_diagnostico, 'tune': stage_tune, 'fit': stage_fit, 'evaluate': stage_evaluate, 'comparar': stage_comparar,
          'apply': stage_apply}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=STAGES)
    C.add_common_args(ap)
    args = ap.parse_args()
    C.apply_overrides(C.CFG, args.set, args.tag, extra=CFG_RF)
    STAGES[args.stage](C.CFG, CFG_RF)
