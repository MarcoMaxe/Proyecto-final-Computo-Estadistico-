"""
comun.py - Datos, validacion, faltantes artificiales y metricas (compartido por la red y el bosque)
=================================================================================================
Tu base .duckdb (~40 millones de filas) se abre en SOLO LECTURA. Lo que se crea queda en una base de
trabajo aparte (CFG['db_trabajo']) y en la carpeta `data/`.

REGLA DE ORO DE LOS VACIOS
    * NULL en la base  = "pase" (la pregunta no aplicaba)  -> es CORRECTO: NO se imputa NI se borra.
    * Codigo "no especificado" (9, 99, 999...)             -> es el FALTANTE REAL: ESTE es el que se imputa.
    * Valor fuera del diccionario                          -> dato invalido: se trata como faltante.

Etapas (en este archivo):

    python comun.py info       # revisa tabla origen, columnas y diccionario (no modifica nada)
    python comun.py perfil     # cuenta nulos (pase), no especificados e invalidos por variable
    python comun.py split      # crea tabla_final + vistas train/val/test en la base de trabajo
    python comun.py prepare    # elige tamanos, codifica, escala y crea los faltantes artificiales
    python comun.py demo       # crea una base .duckdb SINTETICA (con tu diccionario) para probar todo

Cambiar tamanos sin editar el archivo:   --set n_train=10M --set n_test=200k --set n_train=todo
Cambiar los faltantes artificiales:      --set modo_faltantes=celdas --set "niveles_faltantes=[10000,100000]"
                                         --set "niveles_faltantes=[5,10,25]"   (porcentajes)
Guardar experimentos por separado:       --tag prueba_pequena

PERFIL GEOGRAFICO (v2)
    Con CFG['usar_geo']=True se agrega a la entrada de los modelos un "perfil" del municipio (CVEGEO) y del
    municipio x tamano de localidad (TAMLOC): la frecuencia de cada categoria y la media de cada numerica entre
    las viviendas OBSERVADAS del mismo lugar, calculadas solo con el conjunto de entrenamiento y con
    suavizado hacia el nivel superior. En el entrenamiento se usa "leave-one-out" (a cada fila se le quita su
    propio aporte) para que no haya fuga de informacion. Requiere correr `split` y `prepare` de nuevo.
    Para comparar sin perfil:  --set usar_geo=False
"""
import argparse
import ast
import json
import os
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ======================================================================
# CONFIGURACION  (EDITA ESTA SECCION)
# ======================================================================
CFG = {
    # --- tu base de datos (SE ABRE EN SOLO LECTURA) ---
    'db_origen': 'EIC_2025_Simulada.duckdb',        # archivo .duckdb con tu tabla de ~40 millones de filas
    'esquema_origen': 'main',
    'tabla_origen': 'Viviendas_Simuladas',          # nombre de la tabla dentro de la base
    'key': None,                          # columna llave unica/grupo; None = se usa el rowid de DuckDB
    'filtro_sql': '',                     # (opcional) condicion SQL para limitar la poblacion

    # --- diccionario (los dos Excel que ya generaste) ---
    'ruta_diccionario': 'FD_viviendas.xlsx',
    'ruta_no_especificado': 'FD_viviendas_no_especificado.xlsx',
    'excluir': ['CVEGEO', 'CVE_MUN', 'LOC50K'],   # identificadores/geografia (TIPO_REG, COBERTURA, ESTRATO,
                                                  # UPM y FACTOR se excluyen solos: estan vacias o son constantes)
    # --- perfil geografico (v2): usa CVEGEO (municipio) y TAMLOC (tamano de localidad) como contexto ---
    'usar_geo': True,                     # False = comportamiento de la version anterior (sin geografia)
    'geo_col': 'CVEGEO',                  # clave del municipio (estado*1000 + municipio)
    'geo_nivel2': 'TAMLOC',               # segundo nivel: municipio x tamano de localidad
    'geo_alpha_mun': 15.0,                # suavizado municipio -> global (mas alto = mas conservador)
    'geo_alpha_loc': 15.0,                # suavizado municipio x localidad -> municipio

    'numericas': ['CUADORM', 'TOTCUART', 'NUMPERS', 'MNUMPERS', 'JEFE_EDAD', 'INGTRHOG'],
    'logaritmicas': ['INGTRHOG'],         # numericas con cola larga: se les aplica log1p
    'enteros': ['CUADORM', 'TOTCUART', 'NUMPERS', 'MNUMPERS', 'JEFE_EDAD', 'INGTRHOG'],   # se redondean al imputar
    'imputar': None,                      # None = todas las que tienen codigo no especificado; o una lista
    'ne_extra': {},                       # codigos extra: {'INGTRHOG': [999999]}  <- CONFIRMA con `perfil`
    'rangos_extra': {},                   # {'JEFE_EDAD': (12, 110)}  (si no, se usa min/max del diccionario)
    'reglas': ['CUADORM <= TOTCUART', 'MNUMPERS <= NUMPERS'],   # reglas de consistencia a vigilar
    'driver': 'TAMLOC',                   # variable SIEMPRE observada que "causa" el MAR
    'max_ne_ref': 0,                      # filas de referencia: maximo de celdas no especificadas permitidas

    # --- carpetas ---
    'workdir': 'data',
    'db_trabajo': 'data/trabajo.duckdb',
    'split_pct': (70, 85),                # train: grupo<70, val: 70..84, test: >=85
    'exportar_parquet': False,

    # --- CUANTAS FILAS USAR (None = todas las disponibles) ---
    'n_train': 2_000_000,
    'n_val': 100_000,
    'n_test': 50_000,                     # filas donde se esconden celdas y se mide la precision
    'prep_chunk': 500_000,                # filas por bloque al preparar (controla la memoria)

    # --- FALTANTES ARTIFICIALES (solo sobre celdas observadas de variables imputables) ---
    'mecanismos': ['MCAR', 'MAR', 'MNAR'],
    'modo_faltantes': 'porcentaje',       # 'porcentaje' | 'celdas'
    'niveles_faltantes': [0.05, 0.10, 0.20, 0.30, 0.40],   # fracciones/porcentajes, o numero total de celdas
    'pendiente_mecanismo': 1.5,           # que tan fuerte depende el MAR/MNAR (0 = como MCAR)
    'seed': 2026,

    # --- recursos de DuckDB ---
    'duckdb_mem': '8GB',
    'duckdb_tmp': 'duckdb_tmp',

    # --- aplicacion final ---
    'chunk': 200_000,
    'apply_a_duckdb': True,               # crea la tabla `tabla_imputada` en db_trabajo
    'apply_marcar_celdas': True,          # agrega columnas <variable>_imputado
}

SENTINELA_PASE = -999.0                    # valor que usa el bosque para marcar un nulo de pase


def P(cfg, *parts):
    return os.path.join(cfg['workdir'], *parts)


def keycol(cfg):
    return cfg['key'] or 'rowid_origen'


# ======================================================================
# UTILIDADES DE LINEA DE COMANDOS
# ======================================================================
def _parse_value(v):
    v = v.strip()
    if v.lower() in ('todo', 'todas', 'all', 'none'):
        return None
    m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*([kKmM])', v)
    if m:
        return int(float(m.group(1)) * (1_000 if m.group(2) in 'kK' else 1_000_000))
    try:
        return ast.literal_eval(v)
    except Exception:
        return v


def apply_overrides(cfg, sets=None, tag=None, extra=None):
    """--set clave=valor cambia CFG (o `extra`, p. ej. CFG_DAE) sin editar el archivo."""
    extras = [e for e in (extra if isinstance(extra, (list, tuple)) else [extra]) if e is not None]
    for s in sets or []:
        if '=' not in s:
            raise SystemExit(f'--set espera clave=valor, recibi: {s}')
        k, v = s.split('=', 1)
        k = k.strip()
        if k in cfg:
            cfg[k] = _parse_value(v)
        else:
            for e in extras:
                if k in e:
                    e[k] = _parse_value(v)
                    break
            else:
                raise SystemExit(f'Parametro desconocido: {k}')
    if tag:
        cfg['workdir'] = os.path.join(cfg['workdir'], tag)
    os.makedirs(cfg['workdir'], exist_ok=True)


def add_common_args(ap):
    ap.add_argument('--set', action='append', default=[], metavar='clave=valor',
                    help='cambia un parametro, p. ej. --set n_train=10M (repetible)')
    ap.add_argument('--tag', default=None, help='subcarpeta de data/ para separar experimentos')


# ======================================================================
# 1. DICCIONARIO -> METADATOS
# ======================================================================
_RE_NUM = re.compile(r'-?\d+(?:\.\d+)?')


def cargar_meta(cfg, verbose=False):
    """Lee los dos Excel y construye los metadatos de cada variable (tipo, categorias, codigos NE, rangos)."""
    dic = pd.read_excel(cfg['ruta_diccionario'])
    vcol, valcol = dic.columns[0], dic.columns[3]
    ne_df = pd.read_excel(cfg['ruta_no_especificado'])
    ne = {}
    for r in ne_df.itertuples(index=False):
        ne.setdefault(str(r[0]).strip(), []).append(float(r[1]))
    for k, lst in (cfg.get('ne_extra') or {}).items():
        ne.setdefault(k, []).extend(float(x) for x in lst)

    valores, orden = {}, []
    for v, g in dic.groupby(vcol, sort=False):
        v = str(v).strip()
        s = set()
        for t in g[valcol]:
            s.update(float(x) for x in _RE_NUM.findall(str(t)))
        valores[v] = s
        orden.append(v)

    excl = set(cfg['excluir'])
    auto = [v for v in orden if len(valores[v] - set(ne.get(v, []))) <= 1]       # vacias o constantes
    excl |= set(auto)
    incl = [v for v in orden if v not in excl]
    faltan = [v for v in cfg['numericas'] if v not in valores]
    if faltan:
        raise SystemExit(f'Variables numericas que no estan en el diccionario: {faltan}')
    num = [v for v in cfg['numericas'] if v in incl]
    cat = [v for v in incl if v not in num]
    vars_ = cat + num

    cats = {v: np.array(sorted(valores[v] - set(ne.get(v, [])))) for v in cat}
    rango = {}
    for v in num:
        vv = sorted(valores[v] - set(ne.get(v, [])))
        rango[v] = tuple((cfg.get('rangos_extra') or {}).get(v, (vv[0], vv[-1])))
    if cfg['imputar'] is None:
        imp = [v for v in vars_ if ne.get(v)]
    else:
        imp = [v for v in cfg['imputar'] if v in vars_]
    imp = [v for v in imp if v != cfg['driver']]
    if cfg['driver'] not in vars_:
        raise SystemExit(f"El driver '{cfg['driver']}' no es una variable incluida; cambia CFG['driver'].")

    K = [len(cats[v]) for v in cat]
    off = np.concatenate([[0], np.cumsum(K)[:-1]]).astype(int) if K else np.array([], int)
    dc, dn = len(cat), len(num)
    d = dc + dn
    meta = {
        'vars': vars_, 'cat': cat, 'num': num, 'cats': cats, 'ne': {v: ne.get(v, []) for v in vars_},
        'rango': rango, 'imp': imp, 'imp_idx': [vars_.index(v) for v in imp],
        'log': [v for v in cfg['logaritmicas'] if v in num], 'enteros': [v for v in cfg['enteros'] if v in num],
        'K': K, 'off': off, 'dc': dc, 'dn': dn, 'd': d, 'D_cat': int(sum(K)),
        'D_in': int(sum(K)) + dn + 2 * d, 'D_out': int(sum(K)) + dn,
        'excluidas': sorted(excl), 'driver': cfg['driver'],
        'media': None, 'std': None, 'moda': None, 'geo': None,
    }
    if verbose:
        print(f"Variables incluidas: {d} ({dc} categoricas, {dn} numericas) | imputables: {len(imp)} | "
              f"excluidas: {len(excl)}")
        print(f"Codificacion de la red: entrada={meta['D_in']} columnas, salida={meta['D_out']}")
    return meta


def guardar_meta(cfg, meta):
    joblib.dump(meta, P(cfg, 'meta.pkl'))


def leer_meta(cfg):
    return joblib.load(P(cfg, 'meta.pkl'))


# ======================================================================
# 2. SQL (DuckDB)
# ======================================================================
def _lista(xs):
    return ', '.join(str(int(x)) if float(x).is_integer() else repr(float(x)) for x in xs)


def sql_columnas(meta):
    """Columnas con tipo numerico (categoricas -> SMALLINT, numericas -> DOUBLE)."""
    return ', '.join([f'TRY_CAST({v} AS SMALLINT) AS {v}' for v in meta['cat']] +
                     [f'TRY_CAST({v} AS DOUBLE) AS {v}' for v in meta['num']])


def sql_ne(v, meta):
    codes = meta['ne'].get(v)
    return f'{v} IN ({_lista(codes)})' if codes else None


def sql_malo(v, meta):
    """Celda con valor (no NULL) que es 'no especificado' o esta fuera del diccionario."""
    if v in meta['cat']:
        cond = f"{v} NOT IN ({_lista(meta['cats'][v])})"
    else:
        lo, hi = meta['rango'][v]
        conds = [f'{v} < {lo}', f'{v} > {hi}']
        ne = sql_ne(v, meta)
        if ne:
            conds.insert(0, ne)
        cond = ' OR '.join(conds)
    return f'({v} IS NOT NULL AND ({cond}))'


def sql_cte(cfg, meta):
    kx = cfg['key'] or 'rowid'
    where = f"WHERE {cfg['filtro_sql']}" if cfg.get('filtro_sql') else ''
    origen = f"origen.{cfg['esquema_origen']}.{cfg['tabla_origen']}"
    geo = f", TRY_CAST({cfg['geo_col']} AS INTEGER) AS {cfg['geo_col']}" if cfg.get('usar_geo') else ''
    return f"SELECT {kx} AS {keycol(cfg)}, {sql_columnas(meta)}{geo} FROM {origen} {where}"


def sql_perfil(meta, fuente):
    sel = ['count(*) AS filas']
    for v in meta['vars']:
        sel.append(f'SUM(CASE WHEN {v} IS NULL THEN 1 ELSE 0 END) AS {v}__nulos')
        ne = sql_ne(v, meta)
        malo = sql_malo(v, meta)
        if ne:
            sel.append(f'SUM(CASE WHEN {ne} THEN 1 ELSE 0 END) AS {v}__ne')
            sel.append(f'SUM(CASE WHEN {malo} AND NOT ({ne}) THEN 1 ELSE 0 END) AS {v}__inval')
        else:
            sel.append(f'SUM(CASE WHEN {malo} THEN 1 ELSE 0 END) AS {v}__inval')
        if v in meta['num']:
            lo, hi = meta['rango'][v]
            sel.append(f'MIN(CASE WHEN {v} IS NOT NULL AND NOT {malo} THEN {v} END) AS {v}__min')
            sel.append(f'MAX(CASE WHEN {v} IS NOT NULL AND NOT {malo} THEN {v} END) AS {v}__max')
            sel.append(f'SUM(CASE WHEN {v} = {hi} THEN 1 ELSE 0 END) AS {v}__nhi')
    return f"SELECT {', '.join(sel)} FROM {fuente}"


def perfil_df(con, meta, fuente):
    """Devuelve un DataFrame con una fila por variable."""
    r = con.execute(sql_perfil(meta, fuente)).df().iloc[0]
    n = float(r['filas'])
    filas = []
    for v in meta['vars']:
        g = lambda k: float(r[f'{v}__{k}']) if f'{v}__{k}' in r.index and pd.notna(r[f'{v}__{k}']) else np.nan
        filas.append({
            'variable': v, 'tipo': 'numerica' if v in meta['num'] else 'categorica',
            'imputable': v in meta['imp'], 'codigos_ne': _lista(meta['ne'][v]) if meta['ne'][v] else '',
            'filas': int(n), 'nulos_pase': int(g('nulos')), 'pct_nulos_pase': 100 * g('nulos') / n,
            'no_especificados': int(g('ne')) if not np.isnan(g('ne')) else 0,
            'pct_no_especificado': 100 * (g('ne') if not np.isnan(g('ne')) else 0) / n,
            'invalidos': int(g('inval')), 'min_valido': g('min'), 'max_valido': g('max'), 'n_en_maximo_dic': g('nhi'),
        })
    return pd.DataFrame(filas)


def conectar_trabajo(cfg, read_only=False):
    import duckdb
    if not read_only:
        os.makedirs(os.path.dirname(cfg['db_trabajo']) or '.', exist_ok=True)
    con = duckdb.connect(cfg['db_trabajo'], read_only=read_only)
    if not read_only:
        con.execute(f"SET memory_limit='{cfg['duckdb_mem']}'")
        con.execute(f"SET temp_directory='{cfg['duckdb_tmp']}'")
    return con


def conectar_origen(cfg):
    """Conexion temporal (memoria) con TU base adjunta en SOLO LECTURA."""
    import duckdb
    con = duckdb.connect(':memory:')
    con.execute(f"SET memory_limit='{cfg['duckdb_mem']}'")
    con.execute(f"SET temp_directory='{cfg['duckdb_tmp']}'")
    con.execute(f"ATTACH '{cfg['db_origen']}' AS origen (READ_ONLY)")
    return con


def iter_query(con, sql, rows=500_000):
    """Recorre el resultado de una consulta por bloques (DataFrames) sin cargarlo completo en RAM.
    Prueba los nombres de la API de DuckDB segun la version instalada."""
    res = con.execute(sql)
    for nombre in ('fetch_record_batch', 'fetch_arrow_reader', 'to_arrow_reader'):
        f = getattr(res, nombre, None)
        if f is None:
            continue
        try:
            lector = f(rows)
        except TypeError:
            lector = f(batch_size=rows)
        for batch in lector:
            yield batch.to_pandas()
        return
    if hasattr(res, 'fetch_df_chunk'):                      # versiones sin lector Arrow
        vectores = max(1, rows // 2048)
        while True:
            df = res.fetch_df_chunk(vectores)
            if df is None or len(df) == 0:
                return
            yield df
    cols = [d[0] for d in res.description]                  # ultimo recurso (lento)
    while True:
        filas = res.fetchmany(rows)
        if not filas:
            return
        yield pd.DataFrame(filas, columns=cols)


# ======================================================================
# 3. ETAPAS: info, perfil, split
# ======================================================================
def stage_info(cfg):
    meta = cargar_meta(cfg, verbose=True)
    print('Excluidas:', meta['excluidas'])
    print('Numericas:', meta['num'])
    print('Imputables:', len(meta['imp']), '|', 'Solo predictoras (sin codigo NE):',
          [v for v in meta['vars'] if v not in meta['imp']])
    con = conectar_origen(cfg)
    origen = f"origen.{cfg['esquema_origen']}.{cfg['tabla_origen']}"
    n = con.execute(f'SELECT count(*) FROM {origen}').fetchone()[0]
    print(f'\nTabla origen: {origen} -> {n:,} filas')
    cols = set(con.execute(f'DESCRIBE SELECT * FROM {origen}').df()['column_name'])
    need = set(meta['vars']) | ({cfg['key']} if cfg['key'] else set())
    if cfg.get('usar_geo'):
        need |= {cfg['geo_col']}
        print(f"Perfil geografico ACTIVO: se usara {cfg['geo_col']} (municipio) x {cfg['geo_nivel2']}; "
              f"se agregan {meta['D_cat'] + meta['dn'] + 2} columnas a la entrada al correr `prepare`.")
    print('Columnas del diccionario que NO existen en la tabla:', sorted(need - cols) or 'ninguna (todo bien)')
    print('Columnas de la tabla que no se usan:', sorted(cols - need) or 'ninguna')
    con.close()
    if os.path.exists(cfg['db_trabajo']):
        w = conectar_trabajo(cfg, read_only=True)
        for t in ['tabla_final', 'train', 'val', 'test', 'tabla_imputada']:
            try:
                print(f'  {t}: {w.execute(f"SELECT count(*) FROM {t}").fetchone()[0]:,} filas')
            except Exception:
                pass
        w.close()


def stage_perfil(cfg):
    """Cuenta, por variable: nulos (pase), no especificados e invalidos. Escanea la tabla origen una vez."""
    meta = cargar_meta(cfg)
    con = conectar_origen(cfg)
    t0 = time.time()
    df = perfil_df(con, meta, f'({sql_cte(cfg, meta)}) AS t')
    con.close()
    os.makedirs(cfg['workdir'], exist_ok=True)
    df.to_csv(P(cfg, 'perfil_variables.csv'), index=False)
    pd.set_option('display.width', 220)
    print(df[['variable', 'tipo', 'imputable', 'pct_nulos_pase', 'pct_no_especificado', 'invalidos']]
          .round(2).to_string(index=False))
    sosp = df[df['n_en_maximo_dic'] > 0][['variable', 'n_en_maximo_dic', 'max_valido']]
    if len(sosp):
        print('\nCuantas filas valen exactamente el maximo del diccionario (revisa si es un codigo de no especificado):')
        print(sosp.to_string(index=False))
    print(f'\nGuardado en {P(cfg, "perfil_variables.csv")} ({time.time() - t0:.0f} s)')


def stage_split(cfg):
    t0 = time.time()
    os.makedirs(cfg['workdir'], exist_ok=True)
    meta = cargar_meta(cfg, verbose=True)
    kc = keycol(cfg)
    con = conectar_trabajo(cfg)
    con.execute(f"ATTACH '{cfg['db_origen']}' AS origen (READ_ONLY)")        # TU base: solo lectura
    for v in ['train', 'val', 'test']:
        con.execute(f'DROP VIEW IF EXISTS {v}')

    bad_sum = ' + '.join(f'CASE WHEN {sql_malo(v, meta)} THEN 1 ELSE 0 END' for v in meta['vars'])
    geo_sel = f", {cfg['geo_col']}" if cfg.get('usar_geo') else ''
    print('Creando tabla_final (valida y calcula n_ne = celdas no especificadas/invalidas por fila)...')
    con.execute(f'''CREATE OR REPLACE TABLE tabla_final AS
        WITH c AS ({sql_cte(cfg, meta)})
        SELECT ROW_NUMBER() OVER () AS rid, {kc}, {', '.join(meta['vars'])}{geo_sel},
               ({bad_sum}) AS n_ne, hash({kc}) % 100 AS grupo
        FROM c''')
    n_final = con.execute('SELECT count(*) FROM tabla_final').fetchone()[0]
    k = int(cfg['max_ne_ref'])
    n_ref = con.execute(f'SELECT count(*) FROM tabla_final WHERE n_ne <= {k}').fetchone()[0]
    print(f'Tabla final: {n_final:,} filas | filas de referencia (n_ne <= {k}): {n_ref:,} '
          f'({100 * n_ref / max(n_final, 1):.1f}%)')

    pf = perfil_df(con, meta, 'tabla_final')
    pf.to_csv(P(cfg, 'bitacora_validacion.csv'), index=False)
    print('--- Bitacora (mayores % de no especificado) ---')
    print(pf.sort_values('pct_no_especificado', ascending=False).head(15)
          [['variable', 'pct_nulos_pase', 'pct_no_especificado', 'invalidos']].round(2).to_string(index=False))

    a, b = cfg['split_pct']
    splits = {'train': f'grupo < {a}', 'val': f'grupo >= {a} AND grupo < {b}', 'test': f'grupo >= {b}'}
    for name, cond in splits.items():
        con.execute(f'''CREATE OR REPLACE VIEW {name} AS
                        SELECT * EXCLUDE (grupo, n_ne) FROM tabla_final WHERE n_ne <= {k} AND {cond}''')
        print(name, f"{con.execute(f'SELECT count(*) FROM {name}').fetchone()[0]:,}", 'filas disponibles')
    if cfg['exportar_parquet']:
        con.execute(f"COPY (SELECT * EXCLUDE (grupo) FROM tabla_final) TO '{P(cfg, 'tabla_final.parquet')}' (FORMAT PARQUET)")
    con.close()
    print(f'Listo en {time.time() - t0:.0f} s. Siguiente paso: prepare (ahi eliges cuantas filas usar).')


# ======================================================================
# 4. CODIFICACION: DataFrame -> arreglos compactos
# ======================================================================
def _num_transformado(col, v, meta):
    """Valor numerico tras log1p (si aplica), SIN estandarizar."""
    return np.log1p(col) if v in meta['log'] else col


def df_a_arrays(df, meta):
    """Convierte un DataFrame con las variables en:
        Xc (n x dc, uint8)  indice de categoria
        Xn (n x dn, float32) valor numerico (estandarizado si meta tiene media/std)
        S  (n x d,  uint8)  estado: 0 observado | 1 no especificado/invalido (faltante) | 2 NULL de pase (correcto)
    """
    n, dc, dn, d = len(df), meta['dc'], meta['dn'], meta['d']
    S = np.zeros((n, d), dtype='uint8')
    Xc = np.zeros((n, dc), dtype='uint8')
    Xn = np.zeros((n, dn), dtype='float32')
    for j, v in enumerate(meta['cat']):
        col = np.asarray(df[v], dtype='float64')
        nulo = np.isnan(col)
        cats = meta['cats'][v]
        idx = np.searchsorted(cats, col)                         # NaN queda al final
        ok = (~nulo) & (idx < len(cats)) & (cats[np.minimum(idx, len(cats) - 1)] == col)
        Xc[ok, j] = idx[ok]
        S[nulo, j] = 2
        S[(~nulo) & (~ok), j] = 1
    for j, v in enumerate(meta['num']):
        col = np.asarray(df[v], dtype='float64')
        nulo = np.isnan(col)
        lo, hi = meta['rango'][v]
        es_ne = np.isin(col, meta['ne'][v]) if meta['ne'][v] else np.zeros(n, bool)
        ok = (~nulo) & (~es_ne) & (col >= lo) & (col <= hi)
        S[nulo, dc + j] = 2
        S[(~nulo) & (~ok), dc + j] = 1
        x = np.zeros(n)
        x[ok] = _num_transformado(col[ok], v, meta)
        if meta['media'] is not None:
            x[ok] = (x[ok] - meta['media'][j]) / meta['std'][j]
        Xn[:, j] = x
    return Xc, Xn, S


def desescalar(meta, j, x):
    """Valor numerico estandarizado -> unidades originales, recortado al rango y redondeado si es entero."""
    v = meta['num'][j]
    y = np.asarray(x, dtype='float64') * meta['std'][j] + meta['media'][j]
    if v in meta['log']:
        y = np.expm1(np.clip(y, -20, 30))
    lo, hi = meta['rango'][v]
    y = np.clip(y, lo, hi)
    if v in meta['enteros']:
        y = np.round(y)
    return y


def codificar_entrada(meta, Xc, Xn, S, g=None, S_orig=None):
    """Arreglos compactos -> matriz densa de entrada de la red [one-hot | numericas | obs | pase | perfil geo].
    g       : indice de grupo geografico de cada fila (obligatorio si el modelo usa perfil geografico).
    S_orig  : estados ORIGINALES (antes de esconder celdas). Si se da, el perfil se calcula con leave-one-out
              (solo en entrenamiento: quita de los conteos el aporte de la propia fila)."""
    B, dc, dn, d = len(S), meta['dc'], meta['dn'], meta['d']
    inp = np.zeros((B, meta['D_in']), dtype='float32')
    if dc:
        r, c = np.nonzero(S[:, :dc] == 0)
        inp[r, meta['off'][c] + Xc[r, c]] = 1.0
    if dn:
        inp[:, meta['D_cat']:meta['D_cat'] + dn] = np.where(S[:, dc:] == 0, Xn, 0.0)
    base = meta['D_cat'] + dn
    inp[:, base:base + d] = (S == 0)
    inp[:, base + d:base + 2 * d] = (S == 2)
    if meta.get('geo') is not None:
        if g is None:
            raise ValueError('Este modelo usa perfil geografico: falta el indice de grupo `g` (corre prepare con usar_geo=True).')
        inp[:, base + 2 * d:] = geo_perfil(meta, g, Xc, Xn, S if S_orig is None else S_orig, loo=S_orig is not None)
    return inp


def empaquetar_objetivo(Xc, Xn, ocultas):
    """Objetivo para la perdida: [indice de categoria | numericas | 1 si la celda esta oculta y se conoce]."""
    return np.concatenate([Xc.astype('float32'), Xn, ocultas.astype('float32')], axis=1)


def decodificar(meta, salida):
    """Salida de la red -> (indices de categoria, numericas estandarizadas)."""
    B = len(salida)
    Pc = np.zeros((B, meta['dc']), dtype='uint8')
    for i in range(meta['dc']):
        a = meta['off'][i]
        Pc[:, i] = salida[:, a:a + meta['K'][i]].argmax(axis=1)
    Pn = np.asarray(salida[:, meta['D_cat']:], dtype='float32')
    return Pc, Pn


# ======================================================================
# 4b. PERFIL GEOGRAFICO: municipio y municipio x tamano de localidad
# ======================================================================
def geo_indices(df, meta):
    """Indice de grupo (municipio x TAMLOC) de cada fila: 1..n_grupos; 0 = desconocido."""
    T = meta['geo']
    cg = np.asarray(df[T['col']], dtype='float64')
    tl = np.asarray(df[T['nivel2']], dtype='float64')
    ok = ~np.isnan(cg)
    gk = np.where(ok, cg * 10 + np.nan_to_num(tl, nan=0.0), -1.0).astype('int64')
    keys = T['keys']
    idx = np.minimum(np.searchsorted(keys, gk), len(keys) - 1)
    found = ok & (keys[idx] == gk)
    return np.where(found, idx + 1, 0).astype('int32')


def construir_geo(cfg, meta, claves, iterador):
    """Calcula las tablas del perfil con las filas de ENTRENAMIENTO.
        claves   : DataFrame con las combinaciones existentes (geo_col, geo_nivel2) de toda la tabla (solo etiquetas)
        iterador : genera DataFrames de TODO el conjunto train con las variables del modelo y la columna geo.
    Agrega meta['geo'] y suma las columnas del perfil a meta['D_in']."""
    dc, dn, d = meta['dc'], meta['dn'], meta['d']
    col, niv2 = cfg['geo_col'], cfg['geo_nivel2']
    gk = (claves[col].astype('int64') * 10 + claves[niv2].fillna(0).astype('int64')).to_numpy()
    keys = np.unique(gk)
    mun_keys = np.unique(keys // 10)
    A_of_B = np.concatenate([[0], np.searchsorted(mun_keys, keys // 10) + 1]).astype('int32')
    nG, nM = len(keys) + 1, len(mun_keys) + 1
    D_cat = meta['D_cat']
    meta['geo'] = {'col': col, 'nivel2': niv2, 'keys': keys, 'mun_keys': mun_keys, 'A_of_B': A_of_B}

    cntB, nB = np.zeros((nG, D_cat)), np.zeros((nG, dc))
    sB, nnB, rowsB = np.zeros((nG, dn)), np.zeros((nG, dn)), np.zeros(nG)
    total = 0
    for df in iterador:
        Xc, Xn, S = df_a_arrays(df, meta)
        gi = geo_indices(df, meta)
        rowsB += np.bincount(gi, minlength=nG)
        for i in range(dc):
            o = S[:, i] == 0
            if not o.any():
                continue
            K, a0 = meta['K'][i], int(meta['off'][i])
            flat = gi[o].astype('int64') * K + Xc[o, i]
            cntB[:, a0:a0 + K] += np.bincount(flat, minlength=nG * K).reshape(nG, K)
            nB[:, i] += np.bincount(gi[o], minlength=nG)
        for j in range(dn):
            o = S[:, dc + j] == 0
            sB[:, j] += np.bincount(gi[o], weights=Xn[o, j].astype('float64'), minlength=nG)
            nnB[:, j] += np.bincount(gi[o], minlength=nG)
        total += len(df)
    cntA, nA = np.zeros((nM, D_cat)), np.zeros((nM, dc))
    sA, nnA, rowsA = np.zeros((nM, dn)), np.zeros((nM, dn)), np.zeros(nM)
    for destino, origen in ((cntA, cntB), (nA, nB), (sA, sB), (nnA, nnB), (rowsA, rowsB)):
        np.add.at(destino, A_of_B, origen)
    vcol = np.concatenate([np.full(k, i) for i, k in enumerate(meta['K'])]).astype('int64') if dc else np.zeros(0, 'int64')
    pG = cntB.sum(axis=0) / np.maximum(nB.sum(axis=0)[vcol], 1.0)
    f32 = lambda a: np.asarray(a, dtype='float32')
    meta['geo'].update({'cntB': f32(cntB), 'nB': f32(nB), 'sB': f32(sB), 'nnB': f32(nnB), 'rowsB': f32(rowsB),
                        'cntA': f32(cntA), 'nA': f32(nA), 'sA': f32(sA), 'nnA': f32(nnA), 'rowsA': f32(rowsA),
                        'pG': f32(pG), 'vcol': vcol, 'a_mun': float(cfg['geo_alpha_mun']),
                        'a_loc': float(cfg['geo_alpha_loc']), 'D_geo': D_cat + dn + 2, 'filas_train': int(total)})
    meta['D_in'] = int(meta['D_in'] + meta['geo']['D_geo'])
    return meta


def geo_perfil(meta, g, Xc, Xn, S, loo=False):
    """Perfil geografico completo de cada fila: [freq(grupo) - freq(global) por categoria | media de cada numerica |
    log(filas del municipio) | log(filas del grupo)]. Suavizado: grupo -> municipio -> global.
    Con loo=True (solo entrenamiento) se le quita a los conteos el aporte de la propia fila (usa S ORIGINAL)."""
    T = meta['geo']
    dc, dn, B = meta['dc'], meta['dn'], len(g)
    gA = T['A_of_B'][g]
    out = np.zeros((B, T['D_geo']), dtype='float32')
    am, al = T['a_mun'], T['a_loc']
    if dc:
        cB, cA, nB, nA = T['cntB'][g], T['cntA'][gA], T['nB'][g], T['nA'][gA]
        if loo:
            obs = S[:, :dc] == 0
            own = np.zeros_like(cB)
            r, c = np.nonzero(obs)
            own[r, meta['off'][c] + Xc[r, c]] = 1.0
            o = obs.astype('float32')
            cB, cA = np.maximum(cB - own, 0), np.maximum(cA - own, 0)
            nB, nA = np.maximum(nB - o, 0), np.maximum(nA - o, 0)
        vcol, pG = T['vcol'], T['pG']
        pA = (cA + am * pG) / (nA[:, vcol] + am)
        pB = (cB + al * pA) / (nB[:, vcol] + al)
        out[:, :meta['D_cat']] = pB - pG
    if dn:
        sB, sA, nnB, nnA = T['sB'][g], T['sA'][gA], T['nnB'][g], T['nnA'][gA]
        if loo:
            ob = S[:, dc:] == 0
            x = np.where(ob, Xn, 0.0).astype('float32')
            o = ob.astype('float32')
            sB, sA = sB - x, sA - x
            nnB, nnA = np.maximum(nnB - o, 0), np.maximum(nnA - o, 0)
        mA = sA / (nnA + am)
        mB = (sB + al * mA) / (nnB + al)
        out[:, meta['D_cat']:meta['D_cat'] + dn] = mB
    rB, rA = T['rowsB'][g], T['rowsA'][gA]
    if loo:
        rB, rA = np.maximum(rB - 1, 0), np.maximum(rA - 1, 0)
    out[:, -2] = np.log1p(rA) / 10.0
    out[:, -1] = np.log1p(rB) / 10.0
    return out


def geo_perfil_variable(meta, g, j, Xc, Xn, S, loo=False):
    """Perfil geografico SOLO de la variable j (para el bosque aleatorio): K_j columnas si es categorica
    (frecuencia del grupo menos la global) o 1 columna (media estandarizada) si es numerica."""
    T = meta['geo']
    dc, B = meta['dc'], len(g)
    gA = T['A_of_B'][g]
    am, al = T['a_mun'], T['a_loc']
    if j < dc:
        K, a0 = meta['K'][j], int(meta['off'][j])
        cB, cA = T['cntB'][g, a0:a0 + K], T['cntA'][gA, a0:a0 + K]
        nB, nA = T['nB'][g, j][:, None], T['nA'][gA, j][:, None]
        if loo:
            obs = S[:, j] == 0
            own = np.zeros((B, K), dtype='float32')
            own[np.nonzero(obs)[0], Xc[obs, j]] = 1.0
            o = obs.astype('float32')[:, None]
            cB, cA = np.maximum(cB - own, 0), np.maximum(cA - own, 0)
            nB, nA = np.maximum(nB - o, 0), np.maximum(nA - o, 0)
        pG = T['pG'][a0:a0 + K]
        pA = (cA + am * pG) / (nA + am)
        pB = (cB + al * pA) / (nB + al)
        return (pB - pG).astype('float32')
    jn = j - dc
    sB, sA = T['sB'][g, jn][:, None], T['sA'][gA, jn][:, None]
    nnB, nnA = T['nnB'][g, jn][:, None], T['nnA'][gA, jn][:, None]
    if loo:
        ob = S[:, j] == 0
        x = np.where(ob, Xn[:, jn], 0.0).astype('float32')[:, None]
        o = ob.astype('float32')[:, None]
        sB, sA = sB - x, sA - x
        nnB, nnA = np.maximum(nnB - o, 0), np.maximum(nnA - o, 0)
    mA = sA / (nnA + am)
    return ((sB + al * mA) / (nnB + al)).astype('float32')


def construir_geo_duckdb(cfg, meta, con):
    """Lee de la base de trabajo las combinaciones geograficas y TODO el train, y construye el perfil."""
    t0 = time.time()
    col, niv2 = cfg['geo_col'], cfg['geo_nivel2']
    cols = set(con.execute('DESCRIBE SELECT * FROM tabla_final').df()['column_name'])
    if col not in cols:
        raise SystemExit(f'tabla_final no tiene la columna {col}. Vuelve a correr `python comun.py split` '
                         f'(con usar_geo=True) y luego `prepare`.')
    claves = con.execute(f'SELECT DISTINCT {col}, {niv2} FROM tabla_final WHERE {col} IS NOT NULL').df()
    print(f'Perfil geografico: {claves[col].nunique():,} municipios y {len(claves):,} grupos municipio x {niv2}. '
          f'Leyendo TODO el train para calcular las tablas (unos minutos)...')
    it = iter_query(con, f"SELECT {', '.join(meta['vars'])}, {col} FROM train", cfg['prep_chunk'])
    construir_geo(cfg, meta, claves, it)
    print(f"  listo en {time.time() - t0:.0f} s: {meta['geo']['filas_train']:,} filas de train | "
          f"+{meta['geo']['D_geo']} columnas | entrada final = {meta['D_in']}")


def cargar_g(cfg, meta, sufijo, mmap=False, n=None):
    """Indices de grupo geografico de 'tr', 'va' o 'te' (None si el modelo no usa perfil geografico)."""
    if meta.get('geo') is None:
        return None
    G = np.load(P(cfg, f'G_{sufijo}.npy'), mmap_mode='r' if mmap else None)
    return G[:n] if n is not None else G


# ======================================================================
# 5. FALTANTES ARTIFICIALES (porcentaje o numero exacto de celdas)
# ======================================================================
def _z(x, obs):
    mu, sd = x[obs].mean() if obs.any() else 0.0, x[obs].std() if obs.any() else 1.0
    z = np.zeros(len(x))
    z[obs] = (x[obs] - mu) / (sd if sd > 0 else 1.0)
    return np.clip(z, -4, 4)


def valores_columna(meta, Xc, Xn, j):
    return Xc[:, j].astype('float64') if j < meta['dc'] else Xn[:, j - meta['dc']].astype('float64')


def crear_mascara(meta, Xc, Xn, S, mecanismo, modo, nivel, rng, pendiente=1.5):
    """Elige celdas OBSERVADAS de variables imputables para esconderlas (nunca toca nulos de pase ni
    no especificados reales). Devuelve mascara booleana (n x d) con el numero EXACTO de celdas pedido.
        modo='porcentaje': nivel = fraccion de celdas observadas de CADA variable imputable
        modo='celdas'    : nivel = numero total de celdas (repartido en proporcion a cada variable)
        MCAR: al azar | MAR: depende de la variable driver | MNAR: depende del propio valor."""
    n, d = S.shape
    M = np.zeros((n, d), dtype=bool)
    jd = meta['vars'].index(meta['driver'])
    z_driver = _z(valores_columna(meta, Xc, Xn, jd), S[:, jd] == 0)
    elig = {j: np.nonzero(S[:, j] == 0)[0].astype('int32') for j in meta['imp_idx']}     # int32: ahorra memoria con millones de filas
    total = sum(len(e) for e in elig.values())
    if modo == 'porcentaje':
        cuota = {j: int(round(nivel * len(e))) for j, e in elig.items()}
    else:                                              # reparto proporcional con el metodo del mayor residuo: suma EXACTA
        objetivo = min(int(nivel), total)
        bruto = {j: objetivo * len(e) / max(total, 1) for j, e in elig.items()}
        cuota = {j: int(np.floor(b)) for j, b in bruto.items()}
        faltan = objetivo - sum(cuota.values())
        for j in sorted(bruto, key=lambda j: bruto[j] - cuota[j], reverse=True)[:faltan]:
            cuota[j] += 1
    for j, e in elig.items():
        if len(e) == 0:
            continue
        k = min(cuota[j], len(e))
        if k <= 0:
            continue
        if mecanismo == 'MCAR':
            w = np.ones(len(e))
        elif mecanismo == 'MAR':
            w = np.exp(pendiente * z_driver[e])
        elif mecanismo == 'MNAR':
            col = valores_columna(meta, Xc, Xn, j)
            w = np.exp(pendiente * _z(col, S[:, j] == 0)[e])
        else:
            raise ValueError(mecanismo)
        if k >= len(e):
            sel = e
        else:                                         # muestreo ponderado sin reemplazo (Efraimidis-Spirakis)
            claves = np.log(rng.random(len(e))) / w
            sel = e[np.argpartition(claves, -k)[-k:]]
        M[sel, j] = True
    return M


def normalizar_niveles(cfg):
    """Devuelve [(etiqueta_archivo, etiqueta_texto, nivel)] segun modo_faltantes."""
    out = []
    for x in cfg['niveles_faltantes']:
        if cfg['modo_faltantes'] == 'porcentaje':
            f = x / 100 if x > 1 else x
            out.append((f'p{f * 100:g}', f'{f * 100:g}%', float(f)))
        else:
            out.append((f'n{int(x)}', f'{int(x):,} celdas', int(x)))
    return out


# ======================================================================
# 6. PREPARACION: tamanos, arreglos en disco, escenarios
# ======================================================================
def _consulta_split(cfg, meta, vista, n):
    lim = f'LIMIT {int(n)}' if n else ''
    geo = f", {cfg['geo_col']}" if cfg.get('usar_geo') else ''
    return (f"SELECT {', '.join(meta['vars'])}{geo} FROM {vista} "
            f"ORDER BY hash(rid + {int(cfg['seed'])}), rid {lim}")


def _escribir_split(con, cfg, meta, vista, n, sufijo):
    dc, dn, d = meta['dc'], meta['dn'], meta['d']
    Xc = np.lib.format.open_memmap(P(cfg, f'Xc_{sufijo}.npy'), mode='w+', dtype='uint8', shape=(n, max(dc, 1)))
    Xn = np.lib.format.open_memmap(P(cfg, f'Xn_{sufijo}.npy'), mode='w+', dtype='float32', shape=(n, max(dn, 1)))
    S = np.lib.format.open_memmap(P(cfg, f'S_{sufijo}.npy'), mode='w+', dtype='uint8', shape=(n, d))
    G = (np.lib.format.open_memmap(P(cfg, f'G_{sufijo}.npy'), mode='w+', dtype='int32', shape=(n,))
         if meta.get('geo') is not None else None)
    pos = 0
    for df in iter_query(con, _consulta_split(cfg, meta, vista, n), cfg['prep_chunk']):
        k = min(len(df), n - pos)
        if k <= 0:
            break
        a, b, c = df_a_arrays(df.iloc[:k], meta)
        Xc[pos:pos + k, :dc], Xn[pos:pos + k, :dn], S[pos:pos + k] = a, b, c
        if G is not None:
            G[pos:pos + k] = geo_indices(df.iloc[:k], meta)
        pos += k
    for m in (Xc, Xn, S) + ((G,) if G is not None else ()):
        m.flush()
    del Xc, Xn, S, G
    if pos != n:
        print(f'  Aviso: se esperaban {n} filas en {vista} y llegaron {pos}; se recorta.')
        for nom in ('Xc', 'Xn', 'S') + (('G',) if meta.get('geo') is not None else ()):
            ruta = P(cfg, f'{nom}_{sufijo}.npy')
            np.save(ruta, np.array(np.load(ruta, mmap_mode='r')[:pos]))
    return pos


def cargar_arrays(cfg, meta, sufijo, mmap=False, n=None):
    """Carga (Xc, Xn, S) de 'tr', 'va' o 'te'. Con mmap=True se leen de disco por bloques."""
    mm = 'r' if mmap else None
    Xc = np.load(P(cfg, f'Xc_{sufijo}.npy'), mmap_mode=mm)[:, :meta['dc']]
    Xn = np.load(P(cfg, f'Xn_{sufijo}.npy'), mmap_mode=mm)[:, :meta['dn']]
    S = np.load(P(cfg, f'S_{sufijo}.npy'), mmap_mode=mm)
    if n is not None:
        Xc, Xn, S = Xc[:n], Xn[:n], S[:n]
    return Xc, Xn, S


def stage_prepare(cfg):
    t0 = time.time()
    meta = cargar_meta(cfg, verbose=True)
    dc, dn, d = meta['dc'], meta['dn'], meta['d']
    con = conectar_trabajo(cfg, read_only=True)
    sizes = {}
    for name, key in [('train', 'n_train'), ('val', 'n_val'), ('test', 'n_test')]:
        total = con.execute(f'SELECT count(*) FROM {name}').fetchone()[0]
        req = cfg[key]
        sizes[name] = total if (req is None or req > total) else int(req)
        print(f'{name}: disponibles {total:,} | se usaran {sizes[name]:,}')
    gb = sizes['train'] * (dc + 4 * dn + d) / 1e9
    print(f"Entrenamiento en disco: ~{gb:.2f} GB (arreglos compactos)")

    # --- pasada 1: media/desviacion de las numericas (solo celdas observadas) y moda de cada categorica ---
    suma, suma2, cnt = np.zeros(dn), np.zeros(dn), np.zeros(dn)
    conteos = [np.zeros(k) for k in meta['K']]
    for df in iter_query(con, _consulta_split(cfg, meta, 'train', sizes['train']), cfg['prep_chunk']):
        Xc, Xn, S = df_a_arrays(df, meta)              # numericas con log, sin estandarizar (meta sin media)
        for j in range(dn):
            o = S[:, dc + j] == 0
            x = Xn[o, j].astype('float64')
            suma[j] += x.sum()
            suma2[j] += (x ** 2).sum()
            cnt[j] += o.sum()
        for i in range(dc):
            o = S[:, i] == 0
            conteos[i] += np.bincount(Xc[o, i], minlength=meta['K'][i])
    media = suma / np.maximum(cnt, 1)
    std = np.sqrt(np.maximum(suma2 / np.maximum(cnt, 1) - media ** 2, 1e-12))
    meta['media'], meta['std'] = media, std
    meta['moda'] = np.array([int(np.argmax(c)) for c in conteos], dtype='uint8')
    meta['frecuencias'] = conteos
    if cfg.get('usar_geo'):
        construir_geo_duckdb(cfg, meta, con)
    guardar_meta(cfg, meta)

    # --- pasada 2: arreglos escalados en disco ---
    n_tr = _escribir_split(con, cfg, meta, 'train', sizes['train'], 'tr')
    n_va = _escribir_split(con, cfg, meta, 'val', sizes['val'], 'va')
    n_te = _escribir_split(con, cfg, meta, 'test', sizes['test'], 'te')
    con.close()

    # --- escenarios de faltantes artificiales sobre la prueba ---
    Xc, Xn, S = cargar_arrays(cfg, meta, 'te')
    rng = np.random.default_rng(cfg['seed'])
    elegibles = int(sum((S[:, j] == 0).sum() for j in meta['imp_idx']))
    print(f"Celdas observadas e imputables en la prueba: {elegibles:,}")
    resumen = []
    for mec in cfg['mecanismos']:
        for etiq, texto, nivel in normalizar_niveles(cfg):
            M = crear_mascara(meta, Xc, Xn, S, mec, cfg['modo_faltantes'], nivel, rng, cfg['pendiente_mecanismo'])
            np.savez_compressed(P(cfg, f'test_{mec}_{etiq}.npz'), mask=M, modo=cfg['modo_faltantes'], nivel=nivel,
                                texto=texto, mecanismo=mec)
            resumen.append((mec, texto, int(M.sum())))
    print('Escenarios creados (mecanismo, nivel, celdas escondidas):')
    for r in resumen:
        print('  ', r)
    info = {'n_train': n_tr, 'n_val': n_va, 'n_test': n_te, 'vars': meta['d'], 'imputables': len(meta['imp']),
            'modo_faltantes': cfg['modo_faltantes'], 'niveles': cfg['niveles_faltantes'], 'seed': cfg['seed']}
    json.dump(info, open(P(cfg, 'info_prepare.json'), 'w'), indent=2)
    print(f'Listo en {time.time() - t0:.0f} s: {info}')


def listar_escenarios(cfg):
    """[(mecanismo, texto, nivel, modo, ruta)] ordenados por mecanismo y nivel."""
    import glob
    out = []
    for f in glob.glob(P(cfg, 'test_*.npz')):
        z = np.load(f, allow_pickle=True)
        out.append((str(z['mecanismo']), str(z['texto']), float(z['nivel']), str(z['modo']), f))
    return sorted(out, key=lambda x: (x[0], x[2]))


# ======================================================================
# 7. METRICAS
# ======================================================================
def valores_originales(meta, Xc, Xn, S, mask=None, Pn=None):
    """DataFrame con las variables numericas en unidades originales (NaN en nulos de pase y faltantes reales).
    Si se da (mask, Pn), las celdas escondidas se reemplazan por la prediccion."""
    dc = meta['dc']
    out = {}
    for j, v in enumerate(meta['num']):
        x = desescalar(meta, j, Xn[:, j])
        if mask is not None:
            x = np.where(mask[:, dc + j], desescalar(meta, j, Pn[:, j]), x)
            vacia = (S[:, dc + j] != 0) & ~mask[:, dc + j]
        else:
            vacia = S[:, dc + j] != 0
        x = np.where(vacia, np.nan, x)
        out[v] = x
    return pd.DataFrame(out)


def violaciones_reglas(cfg, meta, df):
    res = {}
    for r in cfg.get('reglas') or []:
        cols = [c for c in df.columns if re.search(rf'\b{c}\b', r)]
        if len(cols) < 2:
            continue
        validas = df[cols].notna().all(axis=1)
        ok = df.eval(r)
        res[r] = float(((~ok) & validas).sum() / max(validas.sum(), 1))
    return res


def evaluar_escenario(cfg, meta, Xc, Xn, S, mask, Pc, Pn, info):
    """Metricas por variable y globales de UNA imputacion sobre las celdas escondidas."""
    from sklearn.metrics import precision_recall_fscore_support
    dc, dn = meta['dc'], meta['dn']
    filas = []
    for i, v in enumerate(meta['cat']):
        m = mask[:, i]
        if not m.any():
            continue
        y, p = Xc[m, i], Pc[m, i]
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
        filas.append({**info, 'variable': v, 'tipo': 'categorica', 'n_celdas': int(m.sum()),
                      'accuracy': float((y == p).mean()), 'precision_macro': float(pr), 'recall_macro': float(rc),
                      'f1_macro': float(f1), 'accuracy_moda': float((y == meta['moda'][i]).mean())})
    for j, v in enumerate(meta['num']):
        m = mask[:, dc + j]
        if not m.any():
            continue
        y, p = Xn[m, j].astype('float64'), Pn[m, j].astype('float64')
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        base = float(np.sqrt(np.mean(y ** 2)))                 # prediccion = media (0 estandarizado)
        sst = float(np.sum((y - y.mean()) ** 2))
        yo, po = desescalar(meta, j, y), desescalar(meta, j, p)
        bo = desescalar(meta, j, np.zeros_like(y))
        filas.append({**info, 'variable': v, 'tipo': 'numerica', 'n_celdas': int(m.sum()),
                      'rmse_est': rmse, 'rmse_est_media': base, 'mejora_rmse': 1 - rmse / base if base > 0 else np.nan,
                      'mae_est': float(np.mean(np.abs(p - y))),
                      'r2': 1 - float(np.sum((p - y) ** 2)) / sst if sst > 0 else np.nan,
                      'rmse_orig': float(np.sqrt(np.mean((po - yo) ** 2))), 'mae_orig': float(np.mean(np.abs(po - yo))),
                      'rmse_orig_media': float(np.sqrt(np.mean((bo - yo) ** 2))),
                      'exacto': float(np.mean(po == yo))})
    rv = pd.DataFrame(filas)
    c, nm = rv[rv.tipo == 'categorica'], rv[rv.tipo == 'numerica']
    g = dict(info)
    if len(c):
        g.update({'acc_micro': float((c.accuracy * c.n_celdas).sum() / c.n_celdas.sum()),
                  'acc_micro_moda': float((c.accuracy_moda * c.n_celdas).sum() / c.n_celdas.sum()),
                  'acc_media_vars': float(c.accuracy.mean()), 'precision_macro': float(c.precision_macro.mean()),
                  'recall_macro': float(c.recall_macro.mean()), 'f1_macro': float(c.f1_macro.mean()),
                  'n_celdas_cat': int(c.n_celdas.sum())})
        g['mejora_acc'] = g['acc_micro'] - g['acc_micro_moda']
    if len(nm):
        g.update({'nrmse_medio': float((nm.rmse_est / nm.rmse_est_media).mean()), 'r2_medio': float(nm.r2.mean()),
                  'mejora_rmse_medio': float(nm.mejora_rmse.mean()), 'exacto_medio': float(nm.exacto.mean()),
                  'n_celdas_num': int(nm.n_celdas.sum())})
    g['n_celdas'] = int(mask.sum())
    dfv = violaciones_reglas(cfg, meta, valores_originales(meta, Xc, Xn, S, mask, Pn))
    dft = violaciones_reglas(cfg, meta, valores_originales(meta, Xc, Xn, S))
    for r in dfv:
        g[f'viol[{r}]'] = dfv[r]
        g[f'viol_datos_originales[{r}]'] = dft.get(r, np.nan)
    return rv, g


def baseline_predicciones(meta, n):
    """Moda para categoricas y media (0 estandarizado) para numericas."""
    Pc = np.tile(meta['moda'].astype('uint8'), (n, 1)) if meta['dc'] else np.zeros((n, 0), 'uint8')
    Pn = np.zeros((n, max(meta['dn'], 0)), dtype='float32')
    return Pc, Pn


def baseline_municipio_predicciones(meta, g, chunk=200_000):
    """Imputacion TRADICIONAL por celdas (hot-deck): moda de cada categorica y media de cada numerica dentro del
    mismo municipio x tamano de localidad, con tablas calculadas SOLO con train (mismo perfil suavizado del modelo).
    Es la linea base tradicional fuerte contra la que debe ganar la red/bosque."""
    T = meta['geo']
    n, dc, dn = len(g), meta['dc'], meta['dn']
    Pc = np.zeros((n, dc), dtype='uint8')
    Pn = np.zeros((n, dn), dtype='float32')
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        P_ = geo_perfil(meta, np.asarray(g[a:b]), None, None, None, loo=False)     # sin leave-one-out: no usa Xc/Xn/S
        pB = P_[:, :meta['D_cat']] + T['pG']                                        # el perfil guarda (frecuencia - global)
        for i in range(dc):
            o = int(meta['off'][i])
            Pc[a:b, i] = pB[:, o:o + meta['K'][i]].argmax(axis=1)
        if dn:
            Pn[a:b] = P_[:, meta['D_cat']:meta['D_cat'] + dn]
    return Pc, Pn


# ======================================================================
# 8. EXPORTACION: CSV, Excel e imagenes
# ======================================================================
COLORES = {'baseline': '#9e9e9e', 'moda_municipio': '#ff7f0e', 'DAE': '#1f77b4', 'RF': '#d62728'}


def _color(m):
    return COLORES.get(m, '#2ca02c')


def exportar_resultados(cfg, res_glob, res_var, prefijo, titulo):
    """Guarda CSV/XLSX e imagenes de precision en <workdir>/resultados/."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = P(cfg, 'resultados')
    os.makedirs(out, exist_ok=True)
    res_glob.to_csv(os.path.join(out, f'{prefijo}_global.csv'), index=False)
    res_var.to_csv(os.path.join(out, f'{prefijo}_por_variable.csv'), index=False)
    try:
        with pd.ExcelWriter(os.path.join(out, f'{prefijo}_metricas.xlsx')) as xw:
            res_glob.to_excel(xw, sheet_name='global', index=False)
            res_var.to_excel(xw, sheet_name='por_variable', index=False)
            resumen_metodos(res_glob).to_excel(xw, sheet_name='resumen', index=False)
    except Exception as e:
        print('(No se pudo escribir el Excel:', type(e).__name__, ')')
    resumen_metodos(res_glob).to_csv(os.path.join(out, f'{prefijo}_resumen.csv'), index=False)

    metodos = [m for m in ['baseline', 'moda_municipio', 'DAE', 'RF'] if m in set(res_glob.metodo)] + \
              [m for m in sorted(set(res_glob.metodo)) if m not in ('baseline', 'moda_municipio', 'DAE', 'RF')]
    mecs = sorted(res_glob.mecanismo.unique())

    # ---- 1) precision global vs nivel de faltantes ----
    fig, axes = plt.subplots(2, len(mecs), figsize=(4.6 * len(mecs), 7), squeeze=False, sharey='row')
    for c, mec in enumerate(mecs):
        for fila, (col, lab) in enumerate([('acc_micro', 'Accuracy (variables categoricas)'),
                                           ('mejora_rmse_medio', 'Mejora de RMSE vs media (numericas)')]):
            ax = axes[fila][c]
            if col not in res_glob:
                continue
            for m in metodos:
                g = res_glob[(res_glob.mecanismo == mec) & (res_glob.metodo == m)]
                if g.empty:
                    continue
                s = g.groupby(['nivel', 'nivel_txt'])[col].agg(['mean', 'std']).fillna(0).reset_index().sort_values('nivel')
                x = np.arange(len(s))
                ax.errorbar(x, s['mean'], yerr=s['std'], marker='o', capsize=3, label=m, color=_color(m))
                ax.set_xticks(x)
                ax.set_xticklabels(s.nivel_txt, rotation=30, ha='right')
            ax.set_title(f'{mec}')
            ax.set_ylabel(lab if c == 0 else '')
            ax.grid(alpha=0.3)
    axes[0][0].legend()
    fig.suptitle(f'{titulo}: precision de la imputacion segun el nivel de faltantes', y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{prefijo}_precision_global.png'), dpi=150)
    plt.close(fig)

    # ---- 2) accuracy por variable categorica (promedio de todos los escenarios) ----
    c = res_var[res_var.tipo == 'categorica']
    if len(c):
        piv = c.groupby(['variable', 'metodo'])['accuracy'].mean().unstack('metodo')
        orden = [m for m in metodos if m in piv.columns]
        ref = 'DAE' if 'DAE' in piv.columns else ('RF' if 'RF' in piv.columns else orden[-1])
        piv = piv.sort_values(ref)
        fig, ax = plt.subplots(figsize=(9, max(4, 0.26 * len(piv) + 1.5)))
        h = 0.8 / max(len(orden), 1)
        y = np.arange(len(piv))
        for k, m in enumerate(orden):
            ax.barh(y + k * h, piv[m].values, height=h, label=m, color=_color(m))
        ax.set_yticks(y + h * (len(orden) - 1) / 2)
        ax.set_yticklabels(piv.index, fontsize=7)
        ax.set_xlabel('Accuracy promedio en las celdas escondidas')
        ax.set_xlim(0, 1.0)
        ax.legend(loc='lower right')
        ax.set_title(f'{titulo}: accuracy por variable (baseline = moda)')
        ax.grid(axis='x', alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'{prefijo}_accuracy_por_variable.png'), dpi=150)
        plt.close(fig)

    # ---- 3) variables numericas ----
    nm = res_var[res_var.tipo == 'numerica']
    if len(nm):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        piv = nm.groupby(['variable', 'metodo'])['mejora_rmse'].mean().unstack('metodo')
        piv2 = nm.groupby(['variable', 'metodo'])['exacto'].mean().unstack('metodo')
        for ax, p, lab in [(axes[0], piv, 'Mejora de RMSE vs media (1 = perfecto)'),
                           (axes[1], piv2, 'Proporcion de valores EXACTOS')]:
            orden = [m for m in metodos if m in p.columns]
            h = 0.8 / max(len(orden), 1)
            x = np.arange(len(p))
            for k, m in enumerate(orden):
                ax.bar(x + k * h, p[m].values, width=h, label=m, color=_color(m))
            ax.set_xticks(x + h * (len(orden) - 1) / 2)
            ax.set_xticklabels(p.index, rotation=30, ha='right')
            ax.set_ylabel(lab)
            ax.grid(axis='y', alpha=0.3)
        axes[0].legend()
        fig.suptitle(f'{titulo}: variables numericas')
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'{prefijo}_numericas.png'), dpi=150)
        plt.close(fig)

    # ---- 4) tarjeta resumen ----
    rs = resumen_metodos(res_glob)
    fig, ax = plt.subplots(figsize=(11, 1.6 + 0.55 * len(rs)))
    ax.axis('off')
    cols = [c.replace('_', '\n') for c in rs.columns]
    tabla = ax.table(cellText=rs.round(3).astype(str).values, colLabels=cols, loc='center', cellLoc='center')
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(8)
    tabla.scale(1, 2.4)
    for (r, cc), cell in tabla.get_celld().items():
        if r == 0:
            cell.set_facecolor('#1F3864')
            cell.set_text_props(color='white', weight='bold')
    ax.set_title(f'{titulo}: resumen de precision (promedio de todos los escenarios)', pad=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{prefijo}_tarjeta_resumen.png'), dpi=150)
    plt.close(fig)
    print(f'Resultados guardados en {out}/ (prefijo {prefijo}_)')


def resumen_metodos(res_glob):
    cols = ['acc_micro', 'mejora_acc', 'f1_macro', 'precision_macro', 'recall_macro',
            'r2_medio', 'mejora_rmse_medio', 'exacto_medio', 'segundos']
    cols = [c for c in cols if c in res_glob]
    r = res_glob.groupby('metodo')[cols].mean().reset_index()
    r = r.rename(columns={'acc_micro': 'accuracy_categoricas', 'mejora_acc': 'mejora_vs_moda',
                          'r2_medio': 'r2_numericas', 'mejora_rmse_medio': 'mejora_rmse_vs_media',
                          'exacto_medio': 'exactos_numericas'})
    return r


def diagnostico_resultados(cfg, prefijo, metodo, meta_objetivo=0.95):
    """Explica POR QUE el accuracy es el que es: cuanto aporta cada variable frente a la moda y cuales
    impiden llegar a la meta. Lee los CSV de `evaluate` y escribe una tabla y una imagen."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = P(cfg, 'resultados')
    rv = pd.read_csv(os.path.join(d, f'{prefijo}_por_variable.csv'))
    rg = pd.read_csv(os.path.join(d, f'{prefijo}_global.csv'))
    c = rv[(rv.tipo == 'categorica') & (rv.metodo == metodo)].copy()
    if c.empty:
        raise SystemExit(f'No hay resultados categoricos del metodo {metodo} en {prefijo}_por_variable.csv')
    c['aciertos'] = c.accuracy * c.n_celdas
    c['aciertos_moda'] = c.accuracy_moda * c.n_celdas
    v = c.groupby('variable').agg(n=('n_celdas', 'sum'), aciertos=('aciertos', 'sum'), moda=('aciertos_moda', 'sum'),
                                  f1_macro=('f1_macro', 'mean')).reset_index()
    v['accuracy'] = v.aciertos / v.n
    v['accuracy_moda'] = v.moda / v.n
    v['mejora_pp'] = 100 * (v.accuracy - v.accuracy_moda)
    total = v.n.sum()
    v['peso'] = v.n / total
    v['puntos_que_faltan'] = 100 * np.maximum(meta_objetivo - v.accuracy, 0) * v.peso    # aporte a la brecha global
    v = v.sort_values('puntos_que_faltan', ascending=False)
    v.drop(columns=['aciertos', 'moda']).to_csv(os.path.join(d, f'{prefijo}_diagnostico_variables.csv'), index=False)

    acc = float(v.aciertos.sum() / total)
    base = float(v.moda.sum() / total)
    print(f'\n=== Diagnostico de {metodo} ({len(v)} variables categoricas) ===')
    print(f'Accuracy global: {100 * acc:.1f}%   |   solo con la moda: {100 * base:.1f}%   |   meta: {100 * meta_objetivo:.0f}%')
    for nombre, mask in [('>= 95%', v.accuracy >= 0.95), ('entre 85% y 95%', (v.accuracy >= 0.85) & (v.accuracy < 0.95)),
                         ('menos de 85%', v.accuracy < 0.85)]:
        print(f'  Variables con accuracy {nombre:<16}: {int(mask.sum()):>3}  ({100 * v.peso[mask].sum():.1f}% de las celdas)')
    sin = v[v.mejora_pp < 1.0]
    print(f'  Variables donde la imputacion casi NO mejora a la moda (< 1 punto): {len(sin)} '
          f'({100 * sin.peso.sum():.1f}% de las celdas)')
    dificiles = v[v.accuracy_moda < meta_objetivo]
    if len(dificiles):
        print(f'  Accuracy solo en variables donde la moda NO basta (moda < 95%): '
              f'{100 * dificiles.aciertos.sum() / dificiles.n.sum():.1f}%')
    # --- estratos definidos con un criterio PREVIO al modelo: accuracy de la moda en el conjunto de ENTRENAMIENTO ---
    try:
        meta_ = leer_meta(cfg)
        fr = {nom: float(f.max() / max(f.sum(), 1)) for nom, f in zip(meta_['cat'], meta_['frecuencias'])}
        v['moda_train'] = v.variable.map(fr)
        v['estrato'] = pd.cut(v.moda_train, bins=[0, 0.70, 0.85, 0.95, 1.01],
                              labels=['moda < 70%', 'moda 70-85%', 'moda 85-95%', 'moda >= 95%'], right=False)
        filas = []
        for e, gg in v.groupby('estrato', observed=True):
            filas.append({'estrato': str(e), 'variables': len(gg), 'pct_celdas': 100 * gg.n.sum() / total,
                          f'accuracy_{metodo}': 100 * gg.aciertos.sum() / gg.n.sum(),
                          'accuracy_moda': 100 * gg.moda.sum() / gg.n.sum()})
        est = pd.DataFrame(filas)
        est['mejora_pp'] = est[f'accuracy_{metodo}'] - est['accuracy_moda']
        est.round(2).to_csv(os.path.join(d, f'{prefijo}_estratos.csv'), index=False)
        print('\nAccuracy por estrato (variables agrupadas segun la accuracy de la moda en train, criterio previo al modelo):')
        print(est.round(1).to_string(index=False))
    except Exception as e:
        print('(No se pudo calcular la tabla por estratos:', type(e).__name__, e, ')')
    print('\nVariables que mas alejan al accuracy global de la meta (puntos que faltan):')
    print(v.head(12)[['variable', 'accuracy', 'accuracy_moda', 'mejora_pp', 'puntos_que_faltan']].round(3).to_string(index=False))
    g = rg[rg.metodo == metodo]
    if 'acc_micro' in g:
        print('\nAccuracy segun mecanismo y nivel de faltantes (promedio):')
        print(g.pivot_table(index='nivel_txt', columns='mecanismo', values='acc_micro', sort=False).round(3).to_string())
        for grupo, mecs in (('MCAR + MAR', ['MCAR', 'MAR']), ('MNAR', ['MNAR'])):
            sub = g[g.mecanismo.isin(mecs)]
            if len(sub):
                print(f'  Promedio {grupo}: {100 * sub.acc_micro.mean():.1f}%')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ax.scatter(100 * v.accuracy_moda, 100 * v.accuracy, s=20 + 600 * v.peso, alpha=0.6, color=_color(metodo))
    ax.plot([0, 100], [0, 100], 'k--', lw=1, label='igual que la moda')
    ax.axhline(100 * meta_objetivo, color='red', lw=1, ls=':', label=f'meta {100 * meta_objetivo:.0f}%')
    for r in v.head(8).itertuples():
        ax.annotate(r.variable, (100 * r.accuracy_moda, 100 * r.accuracy), fontsize=7)
    ax.set_xlabel('Accuracy usando solo la moda (%)')
    ax.set_ylabel(f'Accuracy de {metodo} (%)')
    ax.set_title('Cada punto es una variable (tamano = numero de celdas)')
    ax.set_xlim(30, 101)
    ax.set_ylim(30, 101)
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    axes[1].hist(v.mejora_pp, bins=20, color=_color(metodo), alpha=0.8)
    axes[1].set_xlabel('Mejora sobre la moda (puntos porcentuales)')
    axes[1].set_ylabel('Numero de variables')
    axes[1].set_title('Cuanto aporta la imputacion en cada variable')
    axes[1].grid(alpha=0.3)
    fig.suptitle(f'Diagnostico de precision: {metodo}')
    fig.tight_layout()
    fig.savefig(os.path.join(d, f'{prefijo}_diagnostico.png'), dpi=150)
    plt.close(fig)
    print(f'\nGuardado: {prefijo}_diagnostico.png y {prefijo}_diagnostico_variables.csv en {d}')


# ======================================================================
# 9. APLICACION FINAL A LOS FALTANTES REALES
# ======================================================================
def iter_tabla_final(cfg, meta, batch_size):
    con = conectar_trabajo(cfg, read_only=True)
    try:
        geo = f", {meta['geo']['col']}" if meta.get('geo') is not None else ''
        for df in iter_query(con, f"SELECT {keycol(cfg)}, {', '.join(meta['vars'])}{geo} FROM tabla_final", batch_size):
            yield df
    finally:
        con.close()


def aplicar_imputacion(cfg, meta, imputar_fn, nombre_salida, max_rows=None, chunk=None):
    """Imputa SOLO los faltantes reales (no especificados/invalidos) de variables imputables.
    Los NULL de pase se conservan como NULL. imputar_fn(Xc, Xn, S, g) -> (Pc, Pn)  (g = grupo geografico o None)."""
    out_dir = P(cfg, nombre_salida)
    os.makedirs(out_dir, exist_ok=True)
    kc, dc = keycol(cfg), meta['dc']
    imp_flag = np.zeros(meta['d'], bool)
    imp_flag[meta['imp_idx']] = True
    total, n_imp = 0, 0
    for i, df in enumerate(iter_tabla_final(cfg, meta, chunk or cfg['chunk'])):
        Xc, Xn, S = df_a_arrays(df, meta)
        need = (S == 1) & imp_flag[None, :]
        raw = np.array(df[meta['vars']].to_numpy(dtype='float64', na_value=np.nan))      # copia editable
        if need.any():
            g = geo_indices(df, meta) if meta.get('geo') is not None else None
            Pc, Pn = imputar_fn(Xc, Xn, S, g)
            for j in np.nonzero(need.any(axis=0))[0]:
                m = need[:, j]
                if j < dc:
                    raw[m, j] = meta['cats'][meta['vars'][j]][Pc[m, j]]
                else:
                    raw[m, j] = desescalar(meta, j - dc, Pn[m, j - dc])
        out = pd.DataFrame(raw, columns=meta['vars'])
        for v in meta['vars']:
            out[v] = out[v].round().astype('Int64') if v in meta['cat'] or v in meta['enteros'] else out[v]
        out.insert(0, kc, df[kc].values)
        if cfg['apply_marcar_celdas']:
            for j in meta['imp_idx']:
                out[f"{meta['vars'][j]}_imputado"] = need[:, j]
        out['n_celdas_imputadas'] = need.sum(axis=1).astype('int16')
        out.to_parquet(os.path.join(out_dir, f'parte_{i:05d}.parquet'), index=False)
        total += len(df)
        n_imp += int(need.sum())
        print(f'bloque {i}: {total:,} filas, {n_imp:,} celdas imputadas')
        if max_rows and total >= max_rows:
            print(f'Se alcanzo el tope de {max_rows:,} filas.')
            break
    if cfg['apply_a_duckdb']:
        con = conectar_trabajo(cfg)
        ruta = out_dir.replace('\\', '/')
        tabla = 'tabla_imputada' if nombre_salida == 'imputado_dae' else f'tabla_{nombre_salida}'
        con.execute(f"CREATE OR REPLACE TABLE {tabla} AS SELECT * FROM read_parquet('{ruta}/parte_*.parquet')")
        print(f'Tabla `{tabla}` creada en {cfg["db_trabajo"]}')
        con.close()


# ======================================================================
# 10. DATOS DE PRUEBA SINTETICOS (con TU diccionario)
# ======================================================================
def make_demo_df(meta, n=100_000, seed=0):
    """Genera n viviendas ficticias con la MISMA estructura de tu diccionario: categorias reales, codigos
    no especificados, nulos de pase y relaciones entre variables (un factor latente de 'nivel de vida')."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    cols = {}
    ne_rate = 0.03
    for v in meta['cat']:
        k = len(meta['cats'][v])
        base = rng.dirichlet(np.ones(k) * 0.7)
        beta = rng.normal(0, 1.2, size=k)
        pr = base[None, :] * np.exp(np.outer(z, beta))
        pr /= pr.sum(axis=1, keepdims=True)
        u = rng.random(n)[:, None]
        idx = (pr.cumsum(axis=1) < u).sum(axis=1).clip(0, k - 1)
        cols[v] = meta['cats'][v][idx]
    for v in meta['num']:
        lo, hi = meta['rango'][v]
        if v == 'INGTRHOG':
            x = np.exp(9 + 0.8 * z + rng.normal(0, 0.5, n))
        elif v == 'JEFE_EDAD':
            x = 45 + 12 * z * 0.3 + rng.normal(0, 14, n)
        else:
            x = np.exp(1.0 + 0.35 * z + rng.normal(0, 0.35, n)) + 0.5
        cols[v] = np.clip(np.round(x), lo, min(hi, 60 if v != 'INGTRHOG' else hi))
    if 'CUADORM' in cols and 'TOTCUART' in cols:
        cols['TOTCUART'] = np.maximum(cols['TOTCUART'], cols['CUADORM'])
    # nulos de pase: ~20% de las variables dependen de otra (si el control vale la primera categoria -> NULL)
    vars_ = meta['vars']
    for v in rng.choice(vars_[3:], size=min(15, len(vars_) - 3), replace=False):
        ctrl = vars_[int(rng.integers(0, 3))]
        if ctrl in meta['cats'] and ctrl != v:
            m = np.asarray(cols[ctrl]) == meta['cats'][ctrl][0]
            x = np.asarray(cols[v], dtype='float64')
            x[m] = np.nan
            cols[v] = x
    df = pd.DataFrame({v: np.asarray(cols[v], dtype='float64') for v in vars_})
    # geografia sintetica: 30 municipios; algunas variables dependen SOLO del municipio (para probar el perfil geografico)
    n_mun = 30
    mun = rng.integers(0, n_mun, n)
    df['CVEGEO'] = ((mun % 3) + 1) * 1000 + (mun // 3) + 1
    for v in [x for x in ('RADIO', 'HORNO', 'SEPARACION4') if x in meta['cat']]:
        k = len(meta['cats'][v])
        base = rng.dirichlet(np.ones(k) * 0.4, size=n_mun)
        u = rng.random(n)[:, None]
        idx = (base[mun].cumsum(axis=1) < u).sum(axis=1).clip(0, k - 1)
        solo_pase = df[v].isna().values
        df[v] = meta['cats'][v][idx].astype('float64')
        df.loc[solo_pase, v] = np.nan
    # no especificados (faltante real): solo en variables con codigo NE y solo donde NO es pase
    for v in meta['vars']:
        if meta['ne'][v]:
            m = (rng.random(n) < ne_rate * (1 + 0.5 * (z > 1))) & df[v].notna().values
            df.loc[m, v] = meta['ne'][v][0]
    return df


def stage_demo(cfg):
    import duckdb
    meta = cargar_meta(cfg)
    df = make_demo_df(meta)
    path = os.path.join(cfg['workdir'], 'demo_origen.duckdb')
    os.makedirs(cfg['workdir'], exist_ok=True)
    con = duckdb.connect(path)
    con.register('demo_df', df)
    con.execute('CREATE OR REPLACE TABLE viviendas AS SELECT * FROM demo_df')
    con.close()
    ruta = path.replace('\\', '/')
    print(f'Base demo creada: {ruta} (tabla viviendas, {len(df):,} filas, con la estructura de tu diccionario)')
    print(f"Para usarla: --set db_origen={ruta}  (ejemplo: python comun.py split --set db_origen={ruta})")


STAGES = {'info': stage_info, 'perfil': stage_perfil, 'split': stage_split, 'prepare': stage_prepare,
          'demo': stage_demo}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=STAGES)
    add_common_args(ap)
    args = ap.parse_args()
    apply_overrides(CFG, args.set, args.tag)
    STAGES[args.stage](CFG)
