"""
imputacion_dae.py - Denoising Autoencoder para imputar variables categoricas y numericas
=========================================================================================
Requiere comun.py en la MISMA carpeta y haber ejecutado (con comun.py):  split  y  prepare.

Etapas:
    python imputacion_dae.py tune        # (opcional) busqueda aleatoria de hiperparametros
    python imputacion_dae.py train       # entrena el modelo final (varias semillas)
    python imputacion_dae.py evaluate    # esconde celdas, imputa y mide la precision (exporta CSV/Excel/imagenes)
    python imputacion_dae.py diagnostico # explica el accuracy: cuanto aporta cada variable frente a la moda
    python imputacion_dae.py apply       # imputa los faltantes REALES (no especificados) de toda la tabla

Como funciona (resumen):
    * Cada variable categorica se codifica en one-hot; cada numerica, estandarizada.
    * La red recibe [valores visibles | indicador de "observado" | indicador de "nulo de pase" | perfil geografico].
    * (v2) El perfil geografico resume las viviendas OBSERVADAS del mismo municipio y del mismo municipio x tamano
      de localidad (ver comun.py). En el entrenamiento se calcula con leave-one-out para no filtrar la respuesta.
    * En el entrenamiento se esconden celdas observadas al azar (10-50%) y la red aprende a reconstruirlas:
      entropia cruzada en categoricas, error cuadratico en numericas, SOLO en las celdas escondidas.
    * Los NULL de pase NUNCA se esconden ni se imputan: son correctos.

Cambiar tamanos / parametros sin editar archivos:
    python imputacion_dae.py train --set epochs=30 --set steps_per_epoch=3000
    (los tamanos de datos se eligen en comun.py prepare: --set n_train=10M)
"""
import argparse
import ast
import json
import os
import random
import time
import warnings

import numpy as np
import pandas as pd

import comun as C

warnings.filterwarnings('ignore')

# ======================================================================
# CONFIGURACION DE LA RED  (EDITA ESTA SECCION)
# ======================================================================
CFG_DAE = {
    'base_params': {'hidden': (256, 128), 'latent': 32, 'dropout': 0.0, 'l2': 0.0, 'lr': 1e-3, 'batch': 2048},
    'epochs': 100,                  # maximo de epocas (hay detencion temprana)
    'steps_per_epoch': None,        # None = una epoca es una pasada completa; con 10M+ filas usa 2000-5000
    'p_low': 0.10,                  # % minimo de celdas que se esconden al entrenar
    'p_high': 0.50,                 # % maximo
    'val_rows': 50_000,             # filas de validacion que se usan al entrenar
    'val_mask_rate': 0.30,          # % de celdas escondidas en la validacion
    'seeds_final': [0, 1, 2],       # el modelo final se entrena con varias semillas
    'n_trials': 12,                 # intentos de la busqueda aleatoria
    'tune_rows': 200_000,           # filas de entrenamiento al calibrar
    'tune_epochs': 25,
    'etiqueta': 'dae',              # nombre de los archivos del modelo y de los resultados (para probar variantes)
    'train_rows': None,             # usar solo las primeras N filas de entrenamiento (None = todas); sirve para pruebas
    'meta_objetivo': 0.95,          # meta de accuracy que usa `diagnostico` (p. ej. --set meta_objetivo=0.90)
    'ensamble': True,               # con varias semillas entrenadas: promedia sus predicciones (evaluate y apply)
}


def P(*parts):
    return C.P(C.CFG, *parts)


# ======================================================================
# 1. ESCONDER CELDAS (numpy: se prueba sin TensorFlow)
# ======================================================================
def bandera_imputables(meta):
    f = np.zeros(meta['d'], dtype=bool)
    f[meta['imp_idx']] = True
    return f


def esconder_lote(meta, Xc, Xn, S, rng, p_low, p_high, imp_flag, g=None, loo=False):
    """Esconde un % aleatorio de celdas OBSERVADAS de variables imputables. Devuelve (entrada, objetivo).
    g = grupo geografico de cada fila; loo=True (solo entrenamiento) quita de las tablas el aporte de la propia fila."""
    elegibles = (S == 0) & imp_flag[None, :]
    p = rng.uniform(p_low, p_high)
    ocultas = elegibles & (rng.random(S.shape) < p)
    S_in = S.copy()
    S_in[ocultas] = 1
    return C.codificar_entrada(meta, Xc, Xn, S_in, g=g, S_orig=S if loo else None), C.empaquetar_objetivo(Xc, Xn, ocultas)


def generador(meta, Xc, Xn, S, batch, p_low, p_high, seed=None, G=None):
    """Entrega lotes de bloques consecutivos (ya mezclados en disco) en orden aleatorio, para siempre.
    Lee de disco secuencialmente: sirve para decenas de millones de filas."""
    rng = np.random.default_rng(seed)
    n = len(S)
    batch = max(1, min(batch, n))
    imp_flag = bandera_imputables(meta)
    while True:
        off = int(rng.integers(0, batch))
        starts = np.arange(off, n - batch + 1, batch)
        if len(starts) == 0:
            starts = np.array([0])
        rng.shuffle(starts)
        for s in starts:
            g = np.asarray(G[s:s + batch]) if G is not None else None
            yield esconder_lote(meta, np.asarray(Xc[s:s + batch]), np.asarray(Xn[s:s + batch]),
                                np.asarray(S[s:s + batch]), rng, p_low, p_high, imp_flag, g=g, loo=True)


def datos_validacion(meta, Xc, Xn, S, tasa, seed=7, g=None):
    """La validacion NO usa leave-one-out: sus filas no estan en las tablas del perfil geografico."""
    rng = np.random.default_rng(seed)
    return esconder_lote(meta, np.asarray(Xc), np.asarray(Xn), np.asarray(S), rng, tasa, tasa, bandera_imputables(meta),
                         g=None if g is None else np.asarray(g), loo=False)


# ======================================================================
# 2. MODELO (Keras)
# ======================================================================
def crear_perdida(meta):
    """Entropia cruzada (categoricas) + error cuadratico (numericas), solo en celdas ESCONDIDAS."""
    import tensorflow as tf
    dc, dn = meta['dc'], meta['dn']
    K, off, D_cat = list(meta['K']), [int(x) for x in meta['off']], int(meta['D_cat'])

    def perdida(y_true, y_pred):
        cat_true = y_true[:, :dc]
        num_true = y_true[:, dc:dc + dn]
        ocultas = y_true[:, dc + dn:]
        total = 0.0
        for i in range(dc):
            logits = y_pred[:, off[i]:off[i] + K[i]]
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.cast(cat_true[:, i], tf.int32), logits=logits)
            total += tf.reduce_sum(ce * ocultas[:, i])
        if dn:
            total += tf.reduce_sum(ocultas[:, dc:] * tf.square(num_true - y_pred[:, D_cat:]))
        return total / tf.maximum(tf.reduce_sum(ocultas), 1.0)

    return perdida


def construir_dae(meta, params):
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers
    reg = regularizers.l2(params['l2']) if params['l2'] > 0 else None
    inp = keras.Input(shape=(meta['D_in'],))
    h = inp
    for u in params['hidden']:                                   # encoder
        h = layers.Dense(u, activation='relu', kernel_regularizer=reg)(h)
        if params['dropout'] > 0:
            h = layers.Dropout(params['dropout'])(h)
    z = layers.Dense(params['latent'], name='latente')(h)        # cuello de botella
    h = z
    for u in reversed(params['hidden']):                         # decoder
        h = layers.Dense(u, activation='relu', kernel_regularizer=reg)(h)
    out = layers.Dense(meta['D_out'])(h)                         # logits de cada categoria + numericas
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(params['lr']), loss=crear_perdida(meta))
    return model


def entrenar(cfg, dcfg, meta, params, Xc, Xn, S, val, epochs, seed=0, steps=None, verbose=0, G=None):
    import tensorflow as tf
    from tensorflow import keras
    tf.keras.utils.set_random_seed(seed)
    model = construir_dae(meta, params)
    D_y = meta['dc'] + meta['dn'] + meta['d']
    ds = tf.data.Dataset.from_generator(
        lambda: generador(meta, Xc, Xn, S, params['batch'], dcfg['p_low'], dcfg['p_high'], seed, G),
        output_signature=(tf.TensorSpec(shape=(None, meta['D_in']), dtype=tf.float32),
                          tf.TensorSpec(shape=(None, D_y), dtype=tf.float32))).prefetch(tf.data.AUTOTUNE)
    cb = [keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)]
    steps = steps or max(1, len(S) // min(params['batch'], len(S)))
    hist = model.fit(ds, steps_per_epoch=steps, validation_data=val, validation_batch_size=4096,
                     epochs=epochs, callbacks=cb, verbose=verbose)
    return model, hist


def cargar_val(cfg, dcfg, meta):
    Xc, Xn, S = C.cargar_arrays(cfg, meta, 'va', n=dcfg['val_rows'])
    g = C.cargar_g(cfg, meta, 'va', n=dcfg['val_rows'])
    return datos_validacion(meta, Xc, Xn, S, dcfg['val_mask_rate'], g=g)


def cargar_params():
    ruta = P('best_params_dae.json')
    if os.path.exists(ruta):
        print('Usando hiperparametros calibrados:', ruta)
        p = json.load(open(ruta))
        p['hidden'] = tuple(p['hidden'])
        return p
    print('No hay best_params_dae.json: usando base_params de CFG_DAE')
    return dict(CFG_DAE['base_params'])


# ======================================================================
# 3. ETAPAS
# ======================================================================
def stage_tune(cfg, dcfg):
    meta = C.leer_meta(cfg)
    Xc, Xn, S = C.cargar_arrays(cfg, meta, 'tr', mmap=True, n=dcfg['tune_rows'])
    G = C.cargar_g(cfg, meta, 'tr', mmap=True, n=dcfg['tune_rows'])
    val = cargar_val(cfg, dcfg, meta)
    space = {'hidden': [(128, 64), (256, 128), (512, 256)], 'latent': [16, 32, 64],
             'lr': [3e-3, 1e-3, 5e-4], 'dropout': [0.0, 0.1, 0.2], 'l2': [0.0, 1e-5, 1e-4], 'batch': [1024, 2048, 4096]}
    random.seed(0)
    filas = []
    for t in range(dcfg['n_trials']):
        p = {k: random.choice(v) for k, v in space.items()}
        t0 = time.time()
        _, h = entrenar(cfg, dcfg, meta, p, Xc, Xn, S, val, dcfg['tune_epochs'], seed=0, G=G)
        filas.append({**p, 'hidden': str(p['hidden']), 'val_loss': float(min(h.history['val_loss'])),
                      'segundos': round(time.time() - t0)})
        print(t, filas[-1])
    res = pd.DataFrame(filas).sort_values('val_loss')
    res.to_csv(P('tuning_dae_resultados.csv'), index=False)
    b = res.iloc[0].to_dict()
    best = {'hidden': list(ast.literal_eval(b['hidden'])), 'latent': int(b['latent']), 'dropout': float(b['dropout']),
            'l2': float(b['l2']), 'lr': float(b['lr']), 'batch': int(b['batch'])}
    json.dump(best, open(P('best_params_dae.json'), 'w'))
    print('Mejores hiperparametros:', best)


def stage_train(cfg, dcfg):
    meta = C.leer_meta(cfg)
    Xc, Xn, S = C.cargar_arrays(cfg, meta, 'tr', mmap=True, n=dcfg['train_rows'])    # se lee de disco por bloques
    G = C.cargar_g(cfg, meta, 'tr', mmap=True, n=dcfg['train_rows'])
    val = cargar_val(cfg, dcfg, meta)
    params = cargar_params()
    et = dcfg['etiqueta']
    steps = int(dcfg['steps_per_epoch']) if dcfg['steps_per_epoch'] else max(1, len(S) // min(params['batch'], len(S)))
    print(f"Entrenando con {len(S):,} filas | {meta['d']} variables | entrada {meta['D_in']} | lote {params['batch']} | "
          f"{steps} pasos por epoca | hasta {dcfg['epochs']} epocas | perfil geografico: "
          f"{'SI' if meta.get('geo') is not None else 'NO'}")
    for s in dcfg['seeds_final']:
        t0 = time.time()
        model, hist = entrenar(cfg, dcfg, meta, params, Xc, Xn, S, val, dcfg['epochs'], seed=s, steps=steps, verbose=1, G=G)
        model.save_weights(P(f'{et}_seed{s}.weights.h5'))
        json.dump({**params, 'hidden': list(params['hidden'])}, open(P(f'params_{et}_usados.json'), 'w'))
        pd.DataFrame(hist.history).to_csv(P(f'curva_{et}_seed{s}.csv'), index=False)
        print(f"semilla {s}: mejor val_loss = {min(hist.history['val_loss']):.4f} ({time.time() - t0:.0f} s)")
    graficar_curvas(cfg, et)


def graficar_curvas(cfg, et='dae'):
    import glob
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(P('resultados'), exist_ok=True)
    plt.figure(figsize=(6, 4))
    for f in sorted(glob.glob(P(f'curva_{et}_seed*.csv'))):
        h = pd.read_csv(f)
        plt.plot(h['loss'], color='tab:blue', alpha=0.6)
        plt.plot(h['val_loss'], color='tab:orange', alpha=0.6)
    plt.xlabel('epoca')
    plt.ylabel('perdida (en celdas escondidas)')
    plt.title('Curvas de aprendizaje: azul = entrenamiento, naranja = validacion')
    plt.tight_layout()
    plt.savefig(P('resultados', f'{et}_curvas_aprendizaje.png'), dpi=150)
    plt.close()


def cargar_modelos(cfg, dcfg):
    """Reconstruye la arquitectura con los parametros usados y carga los pesos de cada semilla."""
    meta = C.leer_meta(cfg)
    et = dcfg['etiqueta']
    ruta = P(f'params_{et}_usados.json')
    if not os.path.exists(ruta):
        return {}
    params = json.load(open(ruta))
    params['hidden'] = tuple(params['hidden'])
    modelos = {}
    for s in dcfg['seeds_final']:
        pesos = P(f'{et}_seed{s}.weights.h5')
        if os.path.exists(pesos):
            m = construir_dae(meta, params)
            m.load_weights(pesos)
            modelos[s] = m
    return modelos


def imputar_dae(model, meta, Xc, Xn, S, g=None, batch=16384):
    """Devuelve (Pc, Pn): categoria predicha y numerica estandarizada predicha para TODAS las celdas
    (se usan solo las celdas faltantes). `model` puede ser un modelo o una lista (ensamble: se promedian las salidas)."""
    modelos = list(model) if isinstance(model, (list, tuple)) else [model]
    n = len(S)
    Pc = np.zeros((n, meta['dc']), dtype='uint8')
    Pn = np.zeros((n, meta['dn']), dtype='float32')
    for i in range(0, n, batch):
        j = min(i + batch, n)
        inp = C.codificar_entrada(meta, np.asarray(Xc[i:j]), np.asarray(Xn[i:j]), np.asarray(S[i:j]),
                                  g=None if g is None else np.asarray(g[i:j]))
        salida = np.mean([m.predict(inp, batch_size=batch, verbose=0) for m in modelos], axis=0) if len(modelos) > 1 \
            else modelos[0].predict(inp, batch_size=batch, verbose=0)
        Pc[i:j], Pn[i:j] = C.decodificar(meta, salida)
    return Pc, Pn


def stage_evaluate(cfg, dcfg):
    meta = C.leer_meta(cfg)
    Xc, Xn, S = C.cargar_arrays(cfg, meta, 'te')
    G = C.cargar_g(cfg, meta, 'te')
    n = len(S)
    modelos = cargar_modelos(cfg, dcfg)
    if not modelos:
        raise SystemExit('No hay modelos entrenados: ejecuta `train` primero.')
    filas_g, filas_v = [], []
    Pc0, Pn0 = C.baseline_predicciones(meta, n)
    Pcm, Pnm = C.baseline_municipio_predicciones(meta, G) if G is not None else (None, None)
    if dcfg['ensamble'] and len(modelos) > 1:
        grupos = {-1: list(modelos.values())}              # un solo 'DAE': el ensamble de todas las semillas
        print(f'Ensamble de {len(modelos)} semillas: {sorted(modelos)}')
    else:
        grupos = {s: [m] for s, m in modelos.items()}
    for mec, texto, nivel, modo, ruta in C.listar_escenarios(cfg):
        M = np.load(ruta)['mask'][:n]
        S_h = S.copy()
        S_h[M] = 1                                               # las celdas escondidas pasan a 'faltante'
        base = {'mecanismo': mec, 'modo': modo, 'nivel': nivel, 'nivel_txt': texto}
        rv, g = C.evaluar_escenario(cfg, meta, Xc, Xn, S, M, Pc0, Pn0, {**base, 'metodo': 'baseline', 'semilla': -1})
        filas_v.append(rv)
        filas_g.append({**g, 'segundos': 0.0})
        if Pcm is not None:
            rv, g = C.evaluar_escenario(cfg, meta, Xc, Xn, S, M, Pcm, Pnm, {**base, 'metodo': 'moda_municipio', 'semilla': -1})
            filas_v.append(rv)
            filas_g.append({**g, 'segundos': 0.0})
        for s, ms in grupos.items():
            t0 = time.time()
            Pc, Pn = imputar_dae(ms, meta, Xc, Xn, S_h, G)
            seg = time.time() - t0
            rv, g = C.evaluar_escenario(cfg, meta, Xc, Xn, S, M, Pc, Pn, {**base, 'metodo': 'DAE', 'semilla': s})
            filas_v.append(rv)
            filas_g.append({**g, 'segundos': seg})
        print('evaluado', mec, texto)
    res_g, res_v = pd.DataFrame(filas_g), pd.concat(filas_v, ignore_index=True)
    C.exportar_resultados(cfg, res_g, res_v, dcfg['etiqueta'], f"Red neuronal ({dcfg['etiqueta']})")
    pd.set_option('display.width', 200)
    print(C.resumen_metodos(res_g).round(3).to_string(index=False))


def stage_apply(cfg, dcfg, max_rows=None):
    meta = C.leer_meta(cfg)
    modelos = list(cargar_modelos(cfg, dcfg).values())
    if not modelos:
        raise SystemExit('No hay modelos entrenados: ejecuta `train` primero.')
    model = modelos if dcfg['ensamble'] else modelos[0]
    print(f"Imputando con {len(modelos) if dcfg['ensamble'] else 1} modelo(s)")
    dc = meta['dc']
    C.aplicar_imputacion(cfg, meta, lambda Xc, Xn, S, g: imputar_dae(model, meta, Xc[:, :dc], Xn, S, g),
                         f"imputado_{dcfg['etiqueta']}", max_rows=max_rows)


def stage_diagnostico(cfg, dcfg):
    C.diagnostico_resultados(cfg, dcfg['etiqueta'], 'DAE', dcfg['meta_objetivo'])


STAGES = {'diagnostico': stage_diagnostico, 'tune': stage_tune, 'train': stage_train, 'evaluate': stage_evaluate, 'apply': stage_apply}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=STAGES)
    C.add_common_args(ap)
    args = ap.parse_args()
    C.apply_overrides(C.CFG, args.set, args.tag, extra=CFG_DAE)
    STAGES[args.stage](C.CFG, CFG_DAE)
