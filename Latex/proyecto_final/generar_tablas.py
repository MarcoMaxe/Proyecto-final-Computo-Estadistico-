"""Genera las tablas LaTeX (carpeta tablas/) a partir de resultados/<N>/{dae,rf}/.
Uso:  python consolidar.py && python generar_tablas.py"""
import json
import os
import re

import numpy as np
import pandas as pd

R, T = 'resultados', 'tablas'
_c = open('cifras.tex', encoding='utf-8').read().split('% --- generar_tablas ---')[0]
open('cifras.tex', 'w', encoding='utf-8').write(_c + '% --- generar_tablas ---\n')
os.makedirs(T, exist_ok=True)
PRUEBAS = [('100000', 'dae_100k', 100_000, '100\\,000'), ('500000', 'dae_500k', 500_000, '500\\,000'),
           ('1000000', 'dae_1m', 1_000_000, '1\\,000\\,000'), ('10000000', 'dae_10m', 10_000_000, '10\\,000\\,000'),
           ('todo', 'dae_todo', 27_334_510, '27\\,334\\,510')]
NOM = {'baseline': 'Moda/media global', 'moda_municipio': 'Moda/media por municipio', 'DAE': 'Red neuronal', 'RF': 'Random Forest'}
CORTO = {'baseline': 'Moda glob.', 'moda_municipio': 'Moda mun.', 'DAE': 'Red', 'RF': 'RF'}
ORDEN = ['baseline', 'moda_municipio', 'RF', 'DAE']


def esc(s):
    return str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&').replace('>=', r'$\geq$').replace('<', r'$<$')


def pct(x, d=1):
    return f'{100 * x:.{d}f}'


def miles(x):
    return f'{int(round(x)):,}'.replace(',', '\\,')


def guardar(nombre, txt):
    open(os.path.join(T, nombre), 'w', encoding='utf-8').write(txt)


def tabla(cols, filas, spec, largo=False, cap=None, lab=None, pie=None, peq=True):
    enc = ' & '.join(cols) + r' \\'
    cuerpo = '\n'.join(' & '.join(str(c) for c in f) + r' \\' for f in filas)
    if largo:
        return (f'{{\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{longtable}}{{{spec}}}\n\\caption{{{cap}}}\\label{{{lab}}}\\\\\n'
                f'\\toprule\n{enc}\n\\midrule\n\\endfirsthead\n\\caption[]{{{cap} (continuación)}}\\\\\n\\toprule\n{enc}\n\\midrule\n'
                f'\\endhead\n\\bottomrule\n\\endfoot\n{cuerpo}\n\\end{{longtable}}}}\n')
    return (f'\\begin{{table}}[H]\n\\centering{"\\small" if peq else ""}\n\\caption{{{cap}}}\\label{{{lab}}}\n'
            f'\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{\\begin{{tabular}}{{{spec}}}\n\\toprule\n{enc}\n\\midrule\n{cuerpo}\n\\bottomrule\n\\end{{tabular}}}}\n'
            + (f'\\\\[2pt]{{\\footnotesize {pie}}}\n' if pie else '') + '\\end{table}\n')


def leer(p):
    return open(p, encoding='utf-8', errors='ignore').read().replace('\r', '')


# ------------------------------------------------------------------ carga
G, V, RES = {}, {}, {}
for n, et, nr, _ in PRUEBAS:
    d = f'{R}/{n}'
    G[(n, 'DAE')] = pd.read_csv(f'{d}/dae/{et}_global.csv')
    V[(n, 'DAE')] = pd.read_csv(f'{d}/dae/{et}_por_variable.csv')
    if n != 'todo':
        G[(n, 'RF')] = pd.read_csv(f'{d}/rf/rf_global.csv')
        V[(n, 'RF')] = pd.read_csv(f'{d}/rf/rf_por_variable.csv')
M = pd.read_csv(f'{R}/consolidado/maestra.csv')
MM = pd.read_csv(f'{R}/consolidado/por_escenario.csv')
base_g = G[('todo', 'DAE')]


def sub(n, modelo):
    """Filas del modelo (DAE o RF) en la prueba n."""
    g = G[(n, modelo)]
    return g[g.metodo == modelo]


def bas(m):
    return base_g[base_g.metodo == m]


def metodo_df(m, nprueba_dae='todo', nprueba_rf='10000000'):
    if m == 'DAE':
        return sub(nprueba_dae, 'DAE')
    if m == 'RF':
        return sub(nprueba_rf, 'RF')
    return bas(m)


# ------------------------------------------------------------------ 1) maestra de escalamiento
filas = []
for n, et, nr, txt in PRUEBAS:
    for mod in ['DAE', 'RF']:
        x = M[(M.n.astype(str) == n) & (M.modelo == mod)]
        if x.empty:
            continue
        x = x.iloc[0]
        nombre = 'Red (ensamble de 3)' if (mod == 'DAE' and n == 'todo') else NOM[mod]
        filas.append([txt, nombre, pct(x.acc), f'{x.f1:.3f}', f'{x.r2:.3f}', f'{x.mej_rmse:.3f}', pct(x.exacto)])
guardar('escala_calidad.tex', tabla(['Filas de entrenamiento', 'Modelo', 'Exactitud (\\%)', 'F1 macro', '$R^2$', 'Mejora RMSE',
                                     'Exactos (\\%)'], filas, 'llccccc',
                                    cap='Calidad de la imputación según el número de filas de entrenamiento (promedio de los 15 escenarios).',
                                    lab='tab:escala_calidad'))


def fmt_t(s):
    s = float(s)
    if s < 120:
        return f'{s:.0f}\\,s'
    if s < 7200:
        return f'{s / 60:.1f}\\,min'
    return f'{s / 3600:.2f}\\,h'


filas = []
for n, et, nr, txt in PRUEBAS:
    for mod in ['DAE', 'RF']:
        x = M[(M.n.astype(str) == n) & (M.modelo == mod)]
        if x.empty:
            continue
        x = x.iloc[0]
        ep = '--' if mod == 'RF' else f'{x.epocas:.0f}'
        vl = '--' if mod == 'RF' else f'{x.val_loss:.4f}'
        nombre = 'Red (promedio de 3 semillas)' if (mod == 'DAE' and n == 'todo') else NOM[mod]
        filas.append([txt, nombre, miles(x.t_entrena), fmt_t(x.t_entrena), ep, vl, f'{x.seg_escenario:.2f}'])
guardar('escala_tiempos.tex', tabla(['Filas', 'Modelo', 'Entrenamiento (s)', 'Entrenamiento', 'Épocas', 'Pérdida val.',
                                     'Imputación por escenario (s)'], filas, 'llrrccc',
                                    cap='Tiempo de entrenamiento y de imputación según el tamaño de entrenamiento. Imputación: promedio por escenario sobre 50\\,000 filas de prueba.',
                                    lab='tab:escala_tiempos'))

# ------------------------------------------------------------------ 2) resumen principal: red (ensamble) vs RF 10M vs modas
def resumen_metodos(n_dae='todo', n_rf='10000000'):
    out = {}
    for m in ORDEN:
        x = metodo_df(m, n_dae, n_rf)
        out[m] = dict(acc=x.acc_micro.mean(), f1=x.f1_macro.mean(), pr=x.precision_macro.mean(), rc=x.recall_macro.mean(),
                      r2=x.r2_medio.mean(), mr=x.mejora_rmse_medio.mean(), ex=x.exacto_medio.mean(),
                      mejora=x.mejora_acc.mean() if 'mejora_acc' in x else np.nan, seg=x.segundos.mean(),
                      v1=x['viol[CUADORM <= TOTCUART]'].mean(), v2=x['viol[MNUMPERS <= NUMPERS]'].mean())
    return out


S = resumen_metodos()
filas = [[NOM[m], pct(S[m]['acc']), f"{100 * S[m]['mejora']:+.1f}", f"{S[m]['f1']:.3f}", f"{S[m]['pr']:.3f}", f"{S[m]['rc']:.3f}"] for m in ORDEN]
guardar('resumen_categoricas.tex', tabla(['Método', 'Exactitud (\\%)', 'Mejora vs. moda (pp)', 'F1 macro', 'Precisión macro',
                                          'Exhaustividad macro'], filas, 'lccccc',
                                         cap='Variables categóricas: mejor red (ensamble, 27.3 M filas) y mejor bosque (10 M filas) frente a los métodos tradicionales.',
                                         lab='tab:resumen_cat'))
filas = [[NOM[m], f"{S[m]['r2']:.3f}", f"{S[m]['mr']:.3f}", pct(S[m]['ex'])] for m in ORDEN]
guardar('resumen_numericas.tex', tabla(['Método', '$R^2$', 'Mejora de RMSE vs. media', 'Valores exactos (\\%)'], filas, 'lccc',
                                       cap='Variables numéricas: mejor red (ensamble, 27.3 M filas) y mejor bosque (10 M filas) frente a los métodos tradicionales.',
                                       lab='tab:resumen_num'))
filas = [[NOM[m], f"{100 * S[m]['v1']:.3f}", f"{100 * S[m]['v2']:.2f}"] for m in ORDEN]
filas.append(['Datos originales (sin ocultar)', f"{100 * base_g['viol_datos_originales[CUADORM <= TOTCUART]'].mean():.3f}",
              f"{100 * base_g['viol_datos_originales[MNUMPERS <= NUMPERS]'].mean():.2f}"])
guardar('reglas.tex', tabla(['Método', 'CUADORM $\\leq$ TOTCUART (\\%)', 'MNUMPERS $\\leq$ NUMPERS (\\%)'], filas, 'lcc',
                            cap='Violaciones de reglas de consistencia (porcentaje de filas con ambos valores presentes).', lab='tab:reglas'))
json.dump(S, open(f'{R}/consolidado/resumen_principal.json', 'w'), indent=1, default=float)

# reglas para todos los RF
filas = []
for n, et, nr, txt in PRUEBAS:
    if n == 'todo':
        continue
    x = sub(n, 'RF')
    filas.append([txt, f"{100 * x['viol[CUADORM <= TOTCUART]'].mean():.4f}"])
guardar('reglas_rf_tamano.tex', tabla(['Filas de entrenamiento del RF', 'Violaciones CUADORM $\\leq$ TOTCUART (\\%)'], filas, 'lc',
                                      cap='Violaciones de la regla de cuartos en el Random Forest según su tamaño de entrenamiento.', lab='tab:reglas_rf'))

# ------------------------------------------------------------------ 3) por mecanismo y nivel
for mec in ['MCAR', 'MAR', 'MNAR']:
    filas = []
    for niv in [0.05, 0.1, 0.2, 0.3, 0.4]:
        fila = [f'{niv * 100:g}\\%']
        for m in ORDEN:
            x = metodo_df(m)
            x = x[(x.mecanismo == mec) & (np.isclose(x.nivel, niv))]
            if m == 'baseline':
                fila.insert(1, miles(x.n_celdas.iloc[0]))
            fila.append(pct(x.acc_micro.iloc[0]))
        filas.append(fila)
    guardar(f'acc_{mec}.tex', tabla(['Nivel', 'Celdas ocultas'] + [CORTO[m] for m in ORDEN], filas, 'lrcccc',
                                    cap=f'Exactitud (\\%) bajo {mec}: red (ensamble, 27.3 M) y bosque (10 M).', lab=f'tab:acc_{mec}'))
filas = []
for mec in ['MCAR', 'MAR', 'MNAR']:
    fila = [mec]
    for m in ORDEN:
        x = metodo_df(m)
        fila.append(pct(x[x.mecanismo == mec].acc_micro.mean()))
    filas.append(fila)
fila = ['MCAR + MAR']
for m in ORDEN:
    x = metodo_df(m)
    fila.append(pct(x[x.mecanismo != 'MNAR'].acc_micro.mean()))
filas.append(fila)
guardar('acc_por_mecanismo.tex', tabla(['Mecanismo'] + [CORTO[m] for m in ORDEN], filas, 'lcccc',
                                       cap='Exactitud media (\\%) por mecanismo de pérdida.', lab='tab:acc_mec'))
filas = []
for mec in ['MCAR', 'MAR', 'MNAR']:
    fila = [mec]
    for m in ORDEN:
        x = metodo_df(m)
        fila.append(f'{x[x.mecanismo == mec].r2_medio.mean():.3f}')
    filas.append(fila)
guardar('r2_por_mecanismo.tex', tabla(['Mecanismo'] + [CORTO[m] for m in ORDEN], filas, 'lcccc',
                                      cap='$R^2$ medio de las variables numéricas por mecanismo de pérdida.', lab='tab:r2_mec'))
filas = []
for mec in ['MCAR', 'MAR', 'MNAR']:
    fila = [mec]
    for m in ORDEN:
        x = metodo_df(m)
        fila.append(f'{x[x.mecanismo == mec].f1_macro.mean():.3f}')
    filas.append(fila)
guardar('f1_por_mecanismo.tex', tabla(['Mecanismo'] + [CORTO[m] for m in ORDEN], filas, 'lcccc',
                                      cap='F1 macro medio por mecanismo de pérdida.', lab='tab:f1_mec'))

# escalamiento por mecanismo
filas = []
for n, et, nr, txt in PRUEBAS:
    for mod in ['DAE', 'RF']:
        if (n, mod) not in G:
            continue
        x = sub(n, mod)
        fila = [txt, 'Red' + (' (ens.)' if n == 'todo' else '') if mod == 'DAE' else 'RF']
        fila += [pct(x[x.mecanismo == k].acc_micro.mean()) for k in ['MCAR', 'MAR', 'MNAR']]
        fila += [f'{x[x.mecanismo == k].r2_medio.mean():.3f}' for k in ['MCAR', 'MAR', 'MNAR']]
        filas.append(fila)
guardar('escala_mecanismos.tex', tabla(['Filas', 'Modelo', 'Exact. MCAR', 'Exact. MAR', 'Exact. MNAR', '$R^2$ MCAR', '$R^2$ MAR',
                                        '$R^2$ MNAR'], filas, 'llcccccc',
                                       cap='Exactitud (\\%) y $R^2$ por mecanismo según el tamaño de entrenamiento.', lab='tab:escala_mec'))

# victorias por escenario (paired)
filas = []
for n, et, nr, txt in PRUEBAS[:-1]:
    d = sub(n, 'DAE').set_index(['mecanismo', 'nivel'])
    r = sub(n, 'RF').set_index(['mecanismo', 'nivel'])
    dif = (d.acc_micro - r.acc_micro) * 100
    dr2 = d.r2_medio - r.r2_medio
    filas.append([txt, f'{(dif > 0).sum()} de 15', f'{dif.min():+.2f}', f'{dif.mean():+.2f}', f'{dif.max():+.2f}', f'{(dr2 > 0).sum()} de 15'])
d = sub('todo', 'DAE').set_index(['mecanismo', 'nivel'])
r = sub('10000000', 'RF').set_index(['mecanismo', 'nivel'])
dif = (d.acc_micro - r.acc_micro) * 100
filas.append(['27.3 M (ens.) frente a RF 10 M', f'{(dif > 0).sum()} de 15', f'{dif.min():+.2f}', f'{dif.mean():+.2f}',
              f'{dif.max():+.2f}', f'{((d.r2_medio - r.r2_medio) > 0).sum()} de 15'])
guardar('victorias.tex', tabla(['Comparación (mismo tamaño)', 'Escenarios con mayor exactitud de la red', 'Dif. mín. (pp)',
                                'Dif. media (pp)', 'Dif. máx. (pp)', 'Escenarios con mayor $R^2$ de la red'], filas, 'lccccc',
                               cap='Diferencia de exactitud entre la red y el bosque en cada uno de los 15 escenarios.', lab='tab:victorias'))
json.dump({'dif_media': float(dif.mean())}, open(f'{R}/consolidado/dif_todo_rf10.json', 'w'))

# ------------------------------------------------------------------ 4) estratos
EE = pd.read_csv(f'{R}/consolidado/estratos.csv')
filas = []
for est in ['moda < 70%', 'moda 70-85%', 'moda 85-95%', 'moda >= 95%']:
    s = EE[EE.estrato == est]
    pcel = s.pct_celdas.iloc[0]
    nv = int(s.variables.iloc[0])
    fila = [esc(est), nv, f'{pcel:.1f}', f'{s.moda.iloc[0]:.1f}']
    for n, et, nr, txt in PRUEBAS:
        for mod in ['RF', 'DAE']:
            if mod == 'RF' and n == 'todo':
                continue
    fila += [f"{s[(s.modelo == 'RF') & (s.n.astype(str) == '10000000')].acc.iloc[0]:.1f}",
             f"{s[(s.modelo == 'DAE') & (s.n.astype(str) == '10000000')].acc.iloc[0]:.1f}",
             f"{s[(s.modelo == 'DAE') & (s.n.astype(str) == 'todo')].acc.iloc[0]:.1f}"]
    filas.append(fila)
guardar('estratos_comparados.tex', tabla(['Estrato', 'Variables', 'Celdas (\\%)', 'Moda', 'RF 10 M', 'Red 10 M', 'Red ens. 27.3 M'], filas,
                                         'lccccccc'[:7], cap='Exactitud (\\%) por estrato de variables según la moda de entrenamiento.',
                                         lab='tab:estr_comp'))
filas = []
for n, et, nr, txt in PRUEBAS:
    for mod in ['DAE', 'RF']:
        s = EE[(EE.n.astype(str) == n) & (EE.modelo == mod)]
        if s.empty:
            continue
        fila = [txt, 'Red' + (' (ens.)' if n == 'todo' else '') if mod == 'DAE' else 'RF']
        for est in ['moda < 70%', 'moda 70-85%', 'moda 85-95%', 'moda >= 95%']:
            fila.append(f'{s[s.estrato == est].acc.iloc[0]:.1f}')
        filas.append(fila)
guardar('estratos_escala.tex', tabla(['Filas', 'Modelo', 'Moda $<$ 70\\%', '70--85\\%', '85--95\\%', '$\\geq$ 95\\%'], filas, 'llcccc',
                                     cap='Exactitud (\\%) por estrato según el tamaño de entrenamiento.', lab='tab:estr_escala'))

# ------------------------------------------------------------------ 5) variables: 66 categoricas, comparacion final
def acc_var(n, mod, metodo):
    v = V[(n, mod)]
    c = v[(v.tipo == 'categorica') & (v.metodo == metodo)].copy()
    c['aciertos'] = c.accuracy * c.n_celdas
    return c.groupby('variable').apply(lambda d: d.aciertos.sum() / d.n_celdas.sum())


vb = acc_var('todo', 'DAE', 'baseline')
vm = acc_var('todo', 'DAE', 'moda_municipio')
vd = acc_var('todo', 'DAE', 'DAE')
vr = acc_var('10000000', 'RF', 'RF')
fd = V[('todo', 'DAE')]
f1d = fd[(fd.tipo == 'categorica') & (fd.metodo == 'DAE')].groupby('variable').f1_macro.mean()
VT = pd.DataFrame({'moda': vb, 'mun': vm, 'rf': vr, 'dae': vd, 'f1': f1d}).sort_values('dae', ascending=False)
VT.to_csv(f'{R}/consolidado/variables_final.csv')
filas = [[esc(i), pct(r.moda), pct(r.mun), pct(r.rf), pct(r.dae), f'{100 * (r.dae - r.moda):+.1f}', f'{100 * (r.dae - r.rf):+.1f}',
          f'{r.f1:.3f}'] for i, r in VT.iterrows()]
guardar('accuracy_variables.tex', tabla(['Variable', 'Moda', 'Moda mun.', 'RF 10 M', 'Red ens.', 'Red$-$moda', 'Red$-$RF', 'F1 red'], filas,
                                        'lccccccc', largo=True,
                                        cap='Exactitud (\\%) de cada variable categórica imputable (promedio de los 15 escenarios): red (ensamble, 27.3 M) frente a bosque (10 M).',
                                        lab='tab:acc_vars'))
mej = VT.assign(m=VT.dae - VT.moda).sort_values('m', ascending=False)
guardar('mayor_mejora.tex', tabla(['Variable', 'Moda (\\%)', 'Red (\\%)', 'Mejora (pp)'],
                                  [[esc(i), pct(r.moda), pct(r.dae), f'{100 * r.m:+.1f}'] for i, r in mej.head(10).iterrows()], 'lccc',
                                  cap='Diez variables con mayor mejora de la red sobre la moda.', lab='tab:mayor_mej'))
guardar('menor_mejora.tex', tabla(['Variable', 'Moda (\\%)', 'Red (\\%)', 'Mejora (pp)'],
                                  [[esc(i), pct(r.moda), pct(r.dae), f'{100 * r.m:+.1f}'] for i, r in mej.tail(10).iloc[::-1].iterrows()], 'lccc',
                                  cap='Diez variables con menor mejora de la red sobre la moda.', lab='tab:menor_mej'))
dif = VT.assign(d=VT.dae - VT.rf).sort_values('d', ascending=False)
guardar('red_vs_rf_variables.tex', tabla(['Variable', 'RF 10 M (\\%)', 'Red (\\%)', 'Diferencia (pp)'],
                                         [[esc(i), pct(r.rf), pct(r.dae), f'{100 * r.d:+.1f}'] for i, r in
                                          pd.concat([dif.head(8), dif.tail(8)]).iterrows()], 'lccc',
                                         cap='Variables con mayor ventaja de la red (primeras ocho filas) y con mayor ventaja del bosque (últimas ocho).',
                                         lab='tab:red_rf_vars'))
with open(f'{R}/consolidado/vars_stats.json', 'w') as f:
    json.dump(dict(dae_gana=int((VT.dae > VT.rf).sum()), rf_gana=int((VT.rf > VT.dae).sum()), corr=float(VT.dae.corr(VT.rf)),
                   max_dae=float((VT.dae - VT.rf).max()), var_max_dae=str((VT.dae - VT.rf).idxmax()),
                   max_rf=float((VT.rf - VT.dae).max()), var_max_rf=str((VT.rf - VT.dae).idxmax()),
                   neg=[str(i) for i in VT.index[(VT.dae - VT.moda) < 0]]), f)

# diagnosticos: dificiles
for pref, ruta, nom in [('DAE', f'{R}/todo/dae/dae_todo_diagnostico_variables.csv', 'DAE'),
                        ('RF', f'{R}/10000000/rf/rf_diagnostico_variables.csv', 'RF')]:
    d = pd.read_csv(ruta).head(12)
    guardar(f'variables_dificiles_{pref}.tex', tabla(['Variable', 'Exactitud (\\%)', 'Moda (\\%)', 'Mejora (pp)', 'Puntos que faltan'],
                                                     [[esc(r.variable), pct(r.accuracy), pct(r.accuracy_moda), f'{r.mejora_pp:+.1f}',
                                                       f'{r.puntos_que_faltan:.3f}'] for r in d.itertuples()], 'lcccc',
                                                     cap=f'Variables que más alejan la exactitud global de la meta de 90\\% ({NOM[nom]}, mejor configuración).',
                                                     lab=f'tab:dificiles_{pref}'))

# ------------------------------------------------------------------ 6) numericas por variable
filas = []
for var in ['CUADORM', 'TOTCUART', 'JEFE_EDAD']:
    for m in ORDEN:
        if m == 'DAE':
            v = V[('todo', 'DAE')]
        elif m == 'RF':
            v = V[('10000000', 'RF')]
        else:
            v = V[('todo', 'DAE')]
        x = v[(v.tipo == 'numerica') & (v.variable == var) & (v.metodo == m)]
        filas.append([esc(var), NOM[m], f'{x.r2.mean():.3f}', f'{x.mejora_rmse.mean():.3f}', f'{x.rmse_orig.mean():.2f}',
                      f'{x.mae_orig.mean():.2f}', pct(x.exacto.mean())])
guardar('numericas_variable.tex', tabla(['Variable', 'Método', '$R^2$', 'Mejora RMSE', 'RMSE (unid.)', 'MAE (unid.)', 'Exactos (\\%)'], filas,
                                        'llccccc', largo=True, cap='Métricas de las tres variables numéricas imputables (promedio de los 15 escenarios).',
                                        lab='tab:num_var'))
filas = []
for var in ['CUADORM', 'TOTCUART', 'JEFE_EDAD']:
    for n, et, nr, txt in PRUEBAS:
        for mod in ['DAE', 'RF']:
            if (n, mod) not in V:
                continue
            v = V[(n, mod)]
            x = v[(v.tipo == 'numerica') & (v.variable == var) & (v.metodo == mod)]
            filas.append([esc(var), txt, 'Red' + (' (ens.)' if n == 'todo' else '') if mod == 'DAE' else 'RF', f'{x.r2.mean():.3f}',
                          f'{x.mejora_rmse.mean():.3f}', pct(x.exacto.mean())])
guardar('numericas_escala.tex', tabla(['Variable', 'Filas', 'Modelo', '$R^2$', 'Mejora RMSE', 'Exactos (\\%)'], filas, 'lllccc', largo=True,
                                      cap='Variables numéricas imputables según el tamaño de entrenamiento.', lab='tab:num_escala'))

# ------------------------------------------------------------------ 7) tiempos de apply (1M filas)
tiempos = []
txt = leer(f'{R}/tiempos.txt')
for l in txt.split('\n'):
    mt = re.match(r'(inicio|fin) apply rf (\d+) (\d+)/(\d+)/(\d+)\s+(\d+):(\d+):(\d+)[.,](\d+)', l.strip())
    if mt:
        tp, nn, dd, mo, yy, hh, mi, ss, cs = mt.groups()
        tiempos.append((tp, nn, int(hh) * 3600 + int(mi) * 60 + int(ss) + int(cs) / 100))
ap = {}
for tp, nn, t in tiempos:
    ap.setdefault(nn, {})[tp] = t
filas = []
seg_ap = []
for nn, d in ap.items():
    s = d['fin'] - d['inicio']
    seg_ap.append(s)
    filas.append([miles(int(nn)), f'{s:.1f}', f'{s / 1.08304:.1f}', f'{s / 1.08304 * 39.699242 / 60:.0f}'])
guardar('apply_rf.tex', tabla(['Filas de entrenamiento del RF', 'Tiempo (s) para 1\\,083\\,040 filas', 'Segundos por millón de filas',
                               'Proyección para 39.7 M (min)'], filas, 'lccc',
                              cap='Tiempo de imputación real del Random Forest sobre las primeras 1\\,083\\,040 filas de la tabla (43\\,521 celdas imputadas).',
                              lab='tab:apply_rf'))
proy = float(np.mean(seg_ap)) / 1.08304 * 39.699242
with open('cifras.tex', 'a', encoding='utf-8') as f:
    f.write(f'\\newcommand{{\\applyRFseg}}{{{np.mean(seg_ap):.0f}}}\n')
    f.write(f'\\newcommand{{\\applyRFproy}}{{{proy / 60:.0f}\\,min}}\n')

# ------------------------------------------------------------------ 8) corrida previa vs nueva
prev = pd.read_csv(f'{R}/previa/comparacion_resumen.csv').set_index('metodo')
nueva = {'DAE': S['DAE'], 'RF100': None}
rf100 = sub('100000', 'RF')
filas = []
def fila_prev(nombre, p, acc, f1, r2, mr):
    return [nombre, pct(p.accuracy_categoricas), pct(acc), f'{p.f1_macro:.3f}', f'{f1:.3f}', f'{p.r2_numericas:.3f}', f'{r2:.3f}']
filas.append(fila_prev('Red (ensamble de 3, 27.3 M)', prev.loc['DAE'], S['DAE']['acc'], S['DAE']['f1'], S['DAE']['r2'], S['DAE']['mr']))
filas.append(fila_prev('Random Forest (100\\,000 filas)', prev.loc['RF'], rf100.acc_micro.mean(), rf100.f1_macro.mean(), rf100.r2_medio.mean(), rf100.mejora_rmse_medio.mean()))
filas.append(fila_prev('Moda/media por municipio', prev.loc['moda_municipio'], S['moda_municipio']['acc'], S['moda_municipio']['f1'], S['moda_municipio']['r2'], 0))
filas.append(fila_prev('Moda/media global', prev.loc['baseline'], S['baseline']['acc'], S['baseline']['f1'], S['baseline']['r2'], 0))
guardar('previa_vs_nueva.tex', tabla(['Método', 'Exact. previa (\\%)', 'Exact. actual (\\%)', 'F1 previa', 'F1 actual', '$R^2$ previa', '$R^2$ actual'],
                                     filas, 'lcccccc',
                                     cap='Reproducción: corrida previa (1\\,000\\,000 filas de prueba) frente a corrida actual (50\\,000 filas de prueba, otro equipo).',
                                     lab='tab:previa'))

# ------------------------------------------------------------------ 9) apendices por prueba
def tabla_global_escenarios(n, mod, et):
    g = G[(n, mod)]
    filas = []
    for mec in ['MCAR', 'MAR', 'MNAR']:
        for niv in [0.05, 0.1, 0.2, 0.3, 0.4]:
            gg = g[(g.mecanismo == mec) & (np.isclose(g.nivel, niv))]
            for m in (['baseline', 'moda_municipio', mod] if mod == 'DAE' else ['baseline', mod]):
                x = gg[gg.metodo == m]
                if x.empty:
                    continue
                x = x.iloc[0]
                filas.append([mec, f'{niv * 100:g}\\%', NOM[m], pct(x.acc_micro, 2), f'{x.f1_macro:.3f}', f'{x.r2_medio:.3f}',
                              f'{x.mejora_rmse_medio:.3f}', pct(x.exacto_medio)])
    return filas


for n, et, nr, txt in PRUEBAS:
    for mod in ['DAE', 'RF']:
        if (n, mod) not in G:
            continue
        guardar(f'esc_{n}_{mod}.tex', tabla(['Mec.', 'Nivel', 'Método', 'Exact. (\\%)', 'F1', '$R^2$', 'Mej. RMSE', 'Exactos (\\%)'],
                                            tabla_global_escenarios(n, mod, et), 'lllccccc', largo=True,
                                            cap=f'Resultados por escenario de {NOM[mod]} con {txt} filas de entrenamiento.',
                                            lab=f'tab:esc_{n}_{mod}'))
        ruta = f'{R}/{n}/' + ('dae/' + et + '_diagnostico_variables.csv' if mod == 'DAE' else 'rf/rf_diagnostico_variables.csv')
        d = pd.read_csv(ruta)
        filas = [[esc(r.variable), miles(r.n), pct(r.accuracy), pct(r.accuracy_moda), f'{r.mejora_pp:+.1f}', f'{r.f1_macro:.3f}',
                  f'{r.puntos_que_faltan:.3f}'] for r in d.itertuples()]
        guardar(f'diag_{n}_{mod}.tex', tabla(['Variable', 'Celdas', 'Exact. (\\%)', 'Moda (\\%)', 'Mejora (pp)', 'F1 macro', 'Puntos que faltan'],
                                             filas, 'lrccccc', largo=True,
                                             cap=f'Diagnóstico por variable de {NOM[mod]} con {txt} filas de entrenamiento (ordenado por puntos que faltan para 90\\%).',
                                             lab=f'tab:diag_{n}_{mod}'))
        ruta = f'{R}/{n}/' + ('dae/' + et + '_estratos.csv' if mod == 'DAE' else 'rf/rf_estratos.csv')
        e = pd.read_csv(ruta)
        col = 'accuracy_DAE' if mod == 'DAE' else 'accuracy_RF'
        guardar(f'estr_{n}_{mod}.tex', tabla(['Estrato', 'Variables', 'Celdas (\\%)', 'Moda (\\%)', 'Modelo (\\%)', 'Mejora (pp)'],
                                             [[esc(r.estrato), int(r.variables), f'{r.pct_celdas:.1f}', f'{r.accuracy_moda:.1f}', f'{r[col]:.1f}',
                                               f'{r.mejora_pp:+.1f}'] for _, r in e.iterrows()], 'lccccc',
                                             cap=f'Exactitud por estrato de {NOM[mod]} con {txt} filas de entrenamiento.', lab=f'tab:estr_{n}_{mod}'))

# ------------------------------------------------------------------ 10) diccionario y rangos
dic = pd.read_excel('datos/FD_viviendas.xlsx')
nef = pd.read_excel('datos/FD_viviendas_no_especificado.xlsx')
RE = re.compile(r'-?\d+(?:\.\d+)?')
nem = {}
for r in nef.itertuples(index=False):
    nem.setdefault(str(r[0]).strip(), []).append(float(r[1]))
vcol, valcol = dic.columns[0], dic.columns[3]
info, orden = {}, []
for var, gg in dic.groupby(vcol, sort=False):
    var = str(var).strip()
    s = set()
    for t in gg[valcol]:
        s.update(float(x) for x in RE.findall(str(t)))
    info[var] = s
    orden.append(var)
EXCL = {'CVEGEO', 'CVE_MUN', 'LOC50K'}
auto = [x for x in orden if len(info[x] - set(nem.get(x, []))) <= 1]
NUM = ['CUADORM', 'TOTCUART', 'NUMPERS', 'MNUMPERS', 'JEFE_EDAD', 'INGTRHOG']
filas = []
for var in orden:
    k = len(info[var] - set(nem.get(var, [])))
    if var in EXCL:
        rol = 'Excluida (identificador)'
    elif var in auto:
        rol = 'Excluida (constante o vacía)'
    else:
        rol = 'Imputable' if nem.get(var) else 'Solo predictora'
    tipo = 'Numérica' if var in NUM else 'Categórica'
    ne = ', '.join(str(int(c)) for c in nem.get(var, [])) or '--'
    filas.append([esc(var), tipo, k if tipo == 'Categórica' else '--', ne, rol])
guardar('diccionario_variables.tex', tabla(['Variable', 'Tipo', 'Categorías', 'Código NE', 'Papel en el modelo'], filas, 'llccl', largo=True,
                                           cap='Variables del diccionario y papel que desempeñan en el experimento.', lab='tab:dicc'))
filas = [['CUADORM', '1', '25', '99'], ['TOTCUART', '1', '25', '99'], ['NUMPERS', '1', '36', '--'], ['MNUMPERS', '1', '13', '--'],
         ['JEFE\\_EDAD', '12', '130', '999'], ['INGTRHOG', '0', '999\\,999', '--']]
guardar('rangos_numericas.tex', tabla(['Variable', 'Mínimo válido', 'Máximo válido', 'Código NE'], filas, 'lccc',
                                      cap='Rango válido y código de no especificado de las variables numéricas.', lab='tab:rangos'))
print('tablas:', len(os.listdir(T)))

# ------------------------------------------------------------------ 11) errores relativos, error estandar y tamano de escenarios
err = {m: 1 - S[m]['acc'] for m in ORDEN}
filas = []
for m in ['baseline', 'moda_municipio', 'RF', 'DAE']:
    red = '--' if m == 'DAE' else f"{100 * (1 - err['DAE'] / err[m]):.1f}"
    filas.append([NOM[m] if m != 'DAE' else 'Red neuronal (ensamble)', pct(S[m]['acc']), pct(err[m]), red])
guardar('errores.tex', tabla(['Método', 'Exactitud (\\%)', 'Error (\\%)', 'Errores que evita la red (\\%)'], filas, 'lccc',
                             cap='Errores de imputación en variables categóricas y reducción relativa de la red.', lab='tab:errores'))
with open('cifras.tex', 'a', encoding='utf-8') as f:
    f.write(f"\\newcommand{{\\redGlob}}{{{100 * (1 - err['DAE'] / err['baseline']):.0f}}}\n")
    f.write(f"\\newcommand{{\\redMun}}{{{100 * (1 - err['DAE'] / err['moda_municipio']):.0f}}}\n")
    f.write(f"\\newcommand{{\\redRF}}{{{100 * (1 - err['DAE'] / err['RF']):.0f}}}\n")
g1 = G[('todo', 'DAE')]
g1 = g1[g1.metodo == 'DAE']
filas = []
for mec in ['MCAR', 'MAR', 'MNAR']:
    for niv in [0.05, 0.1, 0.2, 0.3, 0.4]:
        x = g1[(g1.mecanismo == mec) & (np.isclose(g1.nivel, niv))].iloc[0]
        p = x.acc_micro
        nc = x.n_celdas_cat
        se = np.sqrt(p * (1 - p) / nc)
        filas.append([mec, f'{niv * 100:g}\\%', miles(x.n_celdas), miles(nc), miles(x.n_celdas_num), f'{100 * se:.3f}'])
guardar('escenarios_tamano.tex', tabla(['Mecanismo', 'Nivel', 'Celdas ocultas', 'Categóricas', 'Numéricas', 'Error estándar binomial (pp)'], filas,
                                       'llrrrc', largo=True,
                                       cap='Tamaño de cada escenario de prueba y error estándar binomial de la exactitud (cota inferior: no considera que las celdas de una vivienda son dependientes).',
                                       lab='tab:esc_tam'))

# ------------------------------------------------------------------ 12) variables por tamano, ganancias, escenarios finales, costo-beneficio
from math import comb
VS = pd.read_csv(f'{R}/consolidado/variables_por_tamano.csv', index_col=0)
cols_ = ['moda', 'dae_100000', 'dae_500000', 'dae_1000000', 'dae_10000000', 'dae_todo', 'rf_100000', 'rf_500000', 'rf_1000000', 'rf_10000000']
filas = [[esc(i), int(r.K)] + [pct(r[c]) for c in cols_] for i, r in VS.sort_values('moda').iterrows()]
guardar('variables_escala.tex', tabla(['Variable', 'K', 'Moda', 'R 100k', 'R 500k', 'R 1M', 'R 10M', 'R ens.', 'RF 100k', 'RF 500k', 'RF 1M', 'RF 10M'],
                                      filas, 'lc' + 'c' * 10, largo=True,
                                      cap='Exactitud (\\%) de cada variable categórica según el tamaño de entrenamiento (R: red neuronal; RF: bosque; K: categorías válidas). Ordenadas por la exactitud de la moda.',
                                      lab='tab:variables_escala'))
GG = pd.read_csv(f'{R}/consolidado/ganancia_100k_10m.csv', index_col=0)
top = GG.sort_values('g_dae', ascending=False).head(10)
filas = [[esc(i), pct(r.dae_100000), pct(r.dae_10000000), f'{r.g_dae:+.1f}', pct(r.rf_100000), pct(r.rf_10000000), f'{r.g_rf:+.1f}'] for i, r in top.iterrows()]
guardar('ganancias_variables.tex', tabla(['Variable', 'Red 100k', 'Red 10M', 'Ganancia (pp)', 'RF 100k', 'RF 10M', 'Ganancia (pp)'], filas, 'lcccccc',
                                         cap='Diez variables que más mejoran con el tamaño de entrenamiento en la red (de 100\\,000 a 10 millones de filas) y su cambio en el bosque.',
                                         lab='tab:ganancias'))
# resumen de ganancias por variable
with open('cifras.tex', 'a', encoding='utf-8') as f:
    f.write(f"\\newcommand{{\\gananciaDae}}{{{GG.g_dae.mean():.2f}}}\n\\newcommand{{\\gananciaRf}}{{{GG.g_rf.mean():.2f}}}\n")
    f.write(f"\\newcommand{{\\nGanDae}}{{{int((GG.g_dae > 1).sum())}}}\n\\newcommand{{\\nGanRf}}{{{int((GG.g_rf > 1).sum())}}}\n")
    f.write(f"\\newcommand{{\\nPerdRf}}{{{int((GG.g_rf < -0.1).sum())}}}\n\\newcommand{{\\nPerdDae}}{{{int((GG.g_dae < -0.1).sum())}}}\n")

# escenarios finales 15 x 4 metodos
filas = []
for mec in ['MCAR', 'MAR', 'MNAR']:
    for niv in [0.05, 0.1, 0.2, 0.3, 0.4]:
        fila = [mec, f'{niv * 100:g}\\%']
        for m in ORDEN:
            x = metodo_df(m)
            x = x[(x.mecanismo == mec) & (np.isclose(x.nivel, niv))].iloc[0]
            fila.append(f'{pct(x.acc_micro)} / {x.r2_medio:.2f}')
        filas.append(fila)
guardar('escenarios_finales.tex', tabla(['Mec.', 'Nivel'] + [CORTO[m] + ' (exact. / $R^2$)' for m in ORDEN], filas, 'llcccc', largo=True,
                                        cap='Exactitud (\\%) y $R^2$ en cada uno de los 15 escenarios: red (ensamble, 27.3 M) y bosque (10 M).',
                                        lab='tab:esc_finales'))
# prueba de signos
filas = []
for n, et, nr, txt in PRUEBAS[:-1]:
    d = sub(n, 'DAE').set_index(['mecanismo', 'nivel'])
    r = sub(n, 'RF').set_index(['mecanismo', 'nivel'])
    w = int(((d.acc_micro - r.acc_micro) > 0).sum())
    p = sum(comb(15, k) for k in range(w, 16)) / 2 ** 15
    w2 = int(((d.r2_medio - r.r2_medio) > 0).sum())
    p2 = sum(comb(15, k) for k in range(w2, 16)) / 2 ** 15
    filas.append([txt, f'{w} de 15', f'{p:.5f}', f'{w2} de 15', f'{p2:.5f}'])
guardar('signos.tex', tabla(['Filas de entrenamiento', 'Victorias en exactitud', 'Valor $p$ (una cola)', 'Victorias en $R^2$', 'Valor $p$ (una cola)'], filas,
                            'lcccc', cap='Prueba de signos sobre los 15 escenarios (descriptiva: los escenarios comparten viviendas y no son independientes).',
                            lab='tab:signos'))
# costo-beneficio
filas = []
b_r = M[(M.modelo == 'RF') & (M.n.astype(str) == '100000')].iloc[0]
b_d = M[(M.modelo == 'DAE') & (M.n.astype(str) == '100000')].iloc[0]
for n, et, nr, txt in PRUEBAS[1:4]:
    r = M[(M.modelo == 'RF') & (M.n.astype(str) == n)].iloc[0]
    d = M[(M.modelo == 'DAE') & (M.n.astype(str) == n)].iloc[0]
    filas.append([txt, f'{100 * (r.acc - b_r.acc):+.2f}', f'{(r.t_entrena - b_r.t_entrena) / 60:.0f}', f'{100 * (d.acc - b_d.acc):+.2f}',
                  f'{(d.t_entrena - b_d.t_entrena) / 60:+.0f}'])
guardar('costo_beneficio.tex', tabla(['Filas', 'RF: ganancia de exactitud (pp)', 'RF: minutos adicionales', 'Red: ganancia de exactitud (pp)',
                                      'Red: minutos adicionales'], filas, 'lcccc',
                                     cap='Ganancia de exactitud y tiempo adicional de entrenamiento respecto de la prueba con 100\\,000 filas.', lab='tab:costo_beneficio'))
# tiempos por escenario
filas = []
for mec in ['MCAR', 'MAR', 'MNAR']:
    for niv in [0.05, 0.1, 0.2, 0.3, 0.4]:
        fila = [mec, f'{niv * 100:g}\\%']
        for n, et, nr, txt in PRUEBAS[:-1]:
            x = sub(n, 'RF')
            fila.append(f"{x[(x.mecanismo == mec) & (np.isclose(x.nivel, niv))].segundos.iloc[0]:.1f}")
        for n, et, nr, txt in [PRUEBAS[0], PRUEBAS[3], PRUEBAS[4]]:
            x = sub(n, 'DAE')
            fila.append(f"{x[(x.mecanismo == mec) & (np.isclose(x.nivel, niv))].segundos.iloc[0]:.2f}")
        filas.append(fila)
guardar('tiempos_escenarios.tex', tabla(['Mec.', 'Nivel', 'RF 100k', 'RF 500k', 'RF 1M', 'RF 10M', 'Red 100k', 'Red 10M', 'Red ens.'], filas, 'llccccccc',
                                        largo=True, cap='Tiempo de imputación (segundos) de cada escenario, con 50\\,000 filas de prueba.', lab='tab:tiempos_esc'))
print('tablas:', len(os.listdir(T)))

# ------------------------------------------------------------------ 13) corrida previa y tablas por escenario/tamano
gp = pd.read_csv(f'{R}/previa/comparacion_global.csv')
filas = []
for mec in ['MCAR', 'MAR', 'MNAR']:
    for niv in [0.05, 0.1, 0.2, 0.3, 0.4]:
        for m in ORDEN:
            x = gp[(gp.mecanismo == mec) & (np.isclose(gp.nivel, niv)) & (gp.metodo == m)]
            if x.empty:
                continue
            x = x.iloc[0]
            filas.append([mec, f'{niv * 100:g}\\%', NOM[m], pct(x.acc_micro, 2), f'{x.f1_macro:.3f}', f'{x.r2_medio:.3f}',
                          f'{x.mejora_rmse_medio:.3f}', pct(x.exacto_medio)])
guardar('esc_previa.tex', tabla(['Mec.', 'Nivel', 'Método', 'Exact. (\\%)', 'F1', '$R^2$', 'Mej. RMSE', 'Exactos (\\%)'], filas, 'lllccccc', largo=True,
                                cap='Corrida previa (1\\,000\\,000 de filas de prueba): resultados por escenario de los cuatro métodos.', lab='tab:esc_previa'))
for nom_, ruta in [('DAE', f'{R}/previa/dae_final_diagnostico_variables.csv'), ('RF', f'{R}/previa/rf_diagnostico_variables.csv')]:
    d = pd.read_csv(ruta)
    filas = [[esc(r.variable), miles(r.n), pct(r.accuracy), pct(r.accuracy_moda), f'{r.mejora_pp:+.1f}', f'{r.f1_macro:.3f}',
              f'{r.puntos_que_faltan:.3f}'] for r in d.itertuples()]
    guardar(f'diag_previa_{nom_}.tex', tabla(['Variable', 'Celdas', 'Exact. (\\%)', 'Moda (\\%)', 'Mejora (pp)', 'F1 macro', 'Puntos que faltan'], filas,
                                             'lrccccc', largo=True,
                                             cap=f'Corrida previa: diagnóstico por variable de {NOM[nom_]} (1\\,000\\,000 de filas de prueba).', lab=f'tab:diag_previa_{nom_}'))
# exactitud y R2 por escenario y tamano
for metrica, col, fmt, nombre, cap in [('acc', 'acc_micro', lambda x: pct(x), 'escenarios_tamano_acc', 'Exactitud (\\%) en cada escenario según el tamaño de entrenamiento.'),
                                       ('r2', 'r2_medio', lambda x: f'{x:.3f}', 'escenarios_tamano_r2', '$R^2$ medio en cada escenario según el tamaño de entrenamiento.')]:
    filas = []
    for mec in ['MCAR', 'MAR', 'MNAR']:
        for niv in [0.05, 0.1, 0.2, 0.3, 0.4]:
            fila = [mec, f'{niv * 100:g}\\%']
            for n, et, nr, txt in PRUEBAS[:-1]:
                x = sub(n, 'RF')
                fila.append(fmt(x[(x.mecanismo == mec) & (np.isclose(x.nivel, niv))][col].iloc[0]))
            for n, et, nr, txt in PRUEBAS:
                x = sub(n, 'DAE')
                fila.append(fmt(x[(x.mecanismo == mec) & (np.isclose(x.nivel, niv))][col].iloc[0]))
            filas.append(fila)
    guardar(f'{nombre}.tex', tabla(['Mec.', 'Nivel', 'RF 100k', 'RF 500k', 'RF 1M', 'RF 10M', 'R 100k', 'R 500k', 'R 1M', 'R 10M', 'R ens.'], filas,
                                   'll' + 'c' * 9, largo=True, cap=cap, lab=f'tab:{nombre}'))
print('tablas:', len(os.listdir(T)))

# ------------------------------------------------------------------ 14) valores del diccionario
def esc2(t):
    t = str(t)
    for a, b in [('\\', ' '), ('{', '('), ('}', ')'), ('$', 'S'), ('#', 'N.'), ('^', ''), ('~', '-'), ('&', 'y')]:
        t = t.replace(a, b)
    return t.replace('_', '\\_').replace('%', '\\%')


filas = []
for var in orden:
    r = dic[dic[vcol] == var].iloc[0]
    txt = str(r[valcol]).replace('\n', ' ')
    txt = txt if len(txt) <= 95 else txt[:92] + '...'
    filas.append([esc(var), esc2(r[dic.columns[1]]), esc2(r[dic.columns[2]]), esc2(txt)])
guardar('valores_diccionario.tex', (
    '{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n\\begin{longtable}{lcc>{\\raggedright\\arraybackslash}p{9.3cm}}\n'
    '\\caption{Valores válidos de cada variable según el diccionario (texto truncado a 95 caracteres).}\\label{tab:valores_dicc}\\\\\n'
    '\\toprule Variable & Bloque & N.º valores & Valores\\\\\n\\midrule\n\\endfirsthead\n'
    '\\caption[]{Valores válidos de cada variable (continuación)}\\\\\n\\toprule Variable & Bloque & N.º valores & Valores\\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n'
    + '\n'.join(' & '.join(str(c) for c in f) + r' \\' for f in filas) + '\n\\end{longtable}}\n'))
print('tablas:', len(os.listdir(T)))

# ------------------------------------------------------------------ 15) resumen de curvas y pesos MAR
import glob
filas = []
for n, et, nr, txt in PRUEBAS:
    for f in sorted(glob.glob(f'{R}/{n}/dae/curva_{et}_seed*.csv')):
        c = pd.read_csv(f)
        sem = re.search(r'seed(\d)', f).group(1)
        i = int(c.val_loss.idxmin())
        filas.append([txt, sem, len(c), i + 1, f'{c.loss.iloc[0]:.4f}', f'{c.loss.iloc[-1]:.4f}', f'{c.val_loss.iloc[0]:.4f}', f'{c.val_loss.min():.4f}',
                      f'{c.learning_rate.iloc[-1]:.5f}'.rstrip('0')])
guardar('curvas_resumen.tex', tabla(['Filas', 'Semilla', 'Épocas', 'Mejor época', 'Pérdida entr. inicial', 'Pérdida entr. final', 'Pérdida val. inicial',
                                     'Mejor pérdida val.', 'Tasa de aprendizaje final'], filas, 'lcccccccc',
                                    cap='Resumen de las curvas de aprendizaje de cada entrenamiento de la red.', lab='tab:curvas_resumen'))
filas = [[f'{z:+d}', f'{np.exp(1.5 * z):.3f}', f'{np.exp(1.5 * z) / np.exp(1.5 * -4):.0f}'] for z in [-4, -2, -1, 0, 1, 2, 4]]
guardar('pesos_mar.tex', tabla(['Valor estandarizado $z$ de la variable guía', 'Peso $w=e^{1.5z}$', 'Peso relativo a $z=-4$'], filas, 'ccc',
                               cap='Pesos de selección del mecanismo MAR para distintos valores de la variable guía (recortada a $[-4,4]$).', lab='tab:pesos_mar'))
print('tablas:', len(os.listdir(T)))
