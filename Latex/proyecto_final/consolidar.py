"""Consolida los resultados de las cinco pruebas (100 000, 500 000, 1 M, 10 M y todas las filas).
Lee resultados/<N>/{dae,rf,comparacion}/ y genera:
   resultados/consolidado/*.csv      tablas maestras
   figuras/*.png                     gráficas comparativas
   cifras.tex                        macros LaTeX con las cifras citadas en el texto
Uso:  python consolidar.py
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = 'resultados'
OUT = os.path.join(R, 'consolidado')
os.makedirs(OUT, exist_ok=True)
os.makedirs('figuras', exist_ok=True)

PRUEBAS = [('100000', 'dae_100k', 100_000), ('500000', 'dae_500k', 500_000), ('1000000', 'dae_1m', 1_000_000),
           ('10000000', 'dae_10m', 10_000_000), ('todo', 'dae_todo', 27_334_510)]
VINO, GRIS, DORADO, NEGRO = '#7A1F2B', '#4A6FA5', '#C9A227', '#333333'
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 140})


def leer(path):
    return open(path, encoding='utf-8', errors='ignore').read().replace('\r', '')


# ------------------------------------------------------------------ tabla maestra
filas = []
for n, et, nrows in PRUEBAS:
    d = f'{R}/{n}'
    g = pd.read_csv(f'{d}/dae/{et}_global.csv')
    txt = leer(f'{d}/dae/01_train.txt')
    seeds = re.findall(r'semilla (\d): mejor val_loss = ([\d.]+) \((\d+) s\)', txt)
    curvas = [pd.read_csv(f) for f in sorted(glob.glob(f'{d}/dae/curva_{et}_seed*.csv'))]
    dae = g[g.metodo == 'DAE']
    filas.append(dict(n=n, filas=nrows, modelo='DAE', acc=dae.acc_micro.mean(), f1=dae.f1_macro.mean(),
                      r2=dae.r2_medio.mean(), mej_rmse=dae.mejora_rmse_medio.mean(), exacto=dae.exacto_medio.mean(),
                      seg_escenario=dae.segundos.mean(), t_entrena=np.mean([int(s[2]) for s in seeds]),
                      val_loss=np.mean([float(s[1]) for s in seeds]), epocas=np.mean([len(c) for c in curvas]),
                      semillas=len(seeds)))
    if n != 'todo':
        r = pd.read_csv(f'{d}/rf/rf_global.csv')
        rf = r[r.metodo == 'RF']
        fit = int(re.search(r'Listo en (\d+) s', leer(f'{d}/rf/01_fit.txt')).group(1))
        filas.append(dict(n=n, filas=nrows, modelo='RF', acc=rf.acc_micro.mean(), f1=rf.f1_macro.mean(),
                          r2=rf.r2_medio.mean(), mej_rmse=rf.mejora_rmse_medio.mean(), exacto=rf.exacto_medio.mean(),
                          seg_escenario=rf.segundos.mean(), t_entrena=fit, val_loss=np.nan, epocas=np.nan, semillas=0))
M = pd.DataFrame(filas)
M.to_csv(f'{OUT}/maestra.csv', index=False)

# lineas base (identicas en todas las pruebas porque usan la misma prueba)
g0 = pd.read_csv(f'{R}/todo/dae/dae_todo_global.csv')
base = {m: g0[g0.metodo == m] for m in ['baseline', 'moda_municipio']}
B = {m: dict(acc=x.acc_micro.mean(), f1=x.f1_macro.mean(), r2=x.r2_medio.mean(), mej_rmse=x.mejora_rmse_medio.mean(),
             exacto=x.exacto_medio.mean()) for m, x in base.items()}
json.dump(B, open(f'{OUT}/lineas_base.json', 'w'), indent=1)

# ------------------------------------------------------------------ por mecanismo y nivel
mm = []
for n, et, nrows in PRUEBAS:
    d = f'{R}/{n}'
    for mod, f in [('DAE', f'{d}/dae/{et}_global.csv'), ('RF', f'{d}/rf/rf_global.csv')]:
        if not os.path.exists(f):
            continue
        g = pd.read_csv(f)
        g = g[g.metodo == mod]
        for _, r in g.iterrows():
            mm.append(dict(n=n, filas=nrows, modelo=mod, mecanismo=r.mecanismo, nivel=r.nivel, acc=r.acc_micro,
                           f1=r.f1_macro, r2=r.r2_medio, mej_rmse=r.mejora_rmse_medio, n_celdas=r.n_celdas,
                           seg=r.segundos))
MM = pd.DataFrame(mm)
MM.to_csv(f'{OUT}/por_escenario.csv', index=False)

# ------------------------------------------------------------------ estratos
ee = []
for n, et, nrows in PRUEBAS:
    d = f'{R}/{n}'
    for mod, f, col in [('DAE', f'{d}/dae/{et}_estratos.csv', 'accuracy_DAE'), ('RF', f'{d}/rf/rf_estratos.csv', 'accuracy_RF')]:
        if not os.path.exists(f):
            continue
        e = pd.read_csv(f)
        for _, r in e.iterrows():
            ee.append(dict(n=n, filas=nrows, modelo=mod, estrato=r.estrato, variables=r.variables, pct_celdas=r.pct_celdas,
                           acc=r[col], moda=r.accuracy_moda))
EE = pd.DataFrame(ee)
EE.to_csv(f'{OUT}/estratos.csv', index=False)

# ------------------------------------------------------------------ por variable (66) para DAE todo y RF 10M
dv = pd.read_csv(f'{R}/todo/dae/dae_todo_diagnostico_variables.csv').set_index('variable')
rv = pd.read_csv(f'{R}/10000000/rf/rf_diagnostico_variables.csv').set_index('variable')
VV = dv[['accuracy', 'accuracy_moda', 'mejora_pp', 'f1_macro']].join(
    rv[['accuracy', 'mejora_pp', 'f1_macro']], rsuffix='_rf', lsuffix='_dae')
VV.to_csv(f'{OUT}/variables_dae_todo_vs_rf_10m.csv')

# ------------------------------------------------------------------ cifras LaTeX
def pc(x, d=1):
    return f'{100 * x:.{d}f}'


def fmt_t(s):
    s = float(s)
    if s < 120:
        return f'{s:.0f}\\,s'
    if s < 7200:
        return f'{s / 60:.1f}\\,min'
    return f'{s / 3600:.2f}\\,h'


mac = []


def m(nombre, valor):
    mac.append(f'\\newcommand{{\\{nombre}}}{{{valor}}}')


nom = {'100000': 'Cien', '500000': 'Quin', '1000000': 'Mill', '10000000': 'Diez', 'todo': 'Todo'}
for _, r in M.iterrows():
    k = ('Dae' if r.modelo == 'DAE' else 'Rf') + nom[r.n]
    m('acc' + k, pc(r.acc)); m('fu' + k, f'{r.f1:.3f}'); m('rd' + k, f'{r.r2:.3f}'); m('mr' + k, f'{r.mej_rmse:.3f}')
    m('ex' + k, pc(r.exacto)); m('te' + k, fmt_t(r.t_entrena)); m('ts' + k, f'{r.seg_escenario:.2f}')
    if r.modelo == 'DAE':
        m('vl' + k, f'{r.val_loss:.4f}'); m('ep' + k, f'{r.epocas:.0f}')
    m('tr' + k, f'{r.t_entrena:.0f}')
for mod, k in [('baseline', 'Glob'), ('moda_municipio', 'Mun')]:
    m('acc' + k, pc(B[mod]['acc'])); m('fu' + k, f"{B[mod]['f1']:.3f}"); m('rd' + k, f"{B[mod]['r2']:.3f}")
    m('mr' + k, f"{B[mod]['mej_rmse']:.3f}"); m('ex' + k, pc(B[mod]['exacto']))
open('cifras.tex', 'w', encoding='utf-8').write('\n'.join(mac) + '\n')

# ------------------------------------------------------------------ figuras
x = M[M.modelo == 'DAE'].filas.values
dae_s = M[(M.modelo == 'DAE') & (M.n != 'todo')]
rf = M[M.modelo == 'RF']
dae_t = M[(M.modelo == 'DAE') & (M.n == 'todo')].iloc[0]


def linea_base(ax, key, etiqueta=True):
    ax.axhline(B['baseline'][key], color=NEGRO, ls=':', lw=1.2, label='Moda/media global' if etiqueta else None)
    ax.axhline(B['moda_municipio'][key], color=DORADO, ls='--', lw=1.2, label='Moda/media por municipio' if etiqueta else None)


def fig_metrica(key, ylabel, nombre, pct_=True, titulo=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    f = 100 if pct_ else 1
    ax.plot(dae_s.filas, dae_s[key] * f, 'o-', color=VINO, lw=2, label='Red neuronal (1 semilla)')
    ax.plot([dae_t.filas], [dae_t[key] * f], '*', color=VINO, ms=15, label='Red neuronal (ensamble de 3, 27.3 M)')
    ax.plot(rf.filas, rf[key] * f, 's-', color=GRIS, lw=2, label='Random Forest')
    for k, l in [('baseline', 'Moda/media global'), ('moda_municipio', 'Moda/media por municipio')]:
        ax.axhline(B[k][key] * f, color=NEGRO if k == 'baseline' else DORADO, ls=':' if k == 'baseline' else '--', lw=1.3, label=l)
    ax.set_xscale('log'); ax.set_xlabel('Filas de entrenamiento (escala logarítmica)'); ax.set_ylabel(ylabel)
    if titulo:
        ax.set_title(titulo)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout(); fig.savefig(f'figuras/{nombre}.png'); plt.close(fig)


fig_metrica('acc', 'Exactitud en categóricas (%)', 'escala_exactitud')
fig_metrica('f1', 'F1 macro', 'escala_f1', pct_=False)
fig_metrica('r2', '$R^2$ en numéricas', 'escala_r2', pct_=False)
fig_metrica('mej_rmse', 'Mejora de RMSE respecto de la media', 'escala_rmse', pct_=False)
fig_metrica('exacto', 'Valores numéricos exactos (%)', 'escala_exactos')

# tiempos de entrenamiento
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(rf.filas, rf.t_entrena / 60, 's-', color=GRIS, lw=2, label='Random Forest (medido)')
lx, ly = np.log(rf.filas.values), np.log(rf.t_entrena.values)
b, a = np.polyfit(lx, ly, 1)
xs = np.array([1e5, 1e6, 1e7, 2.7334510e7, 3.9699242e7])
ax.plot(xs, np.exp(a) * xs ** b / 60, '--', color=GRIS, lw=1, label=f'Ajuste potencial (exponente {b:.2f})')
ax.plot(dae_s.filas, dae_s.t_entrena / 60, 'o-', color=VINO, lw=2, label='Red neuronal (1 semilla, medido)')
ax.plot([dae_t.filas], [dae_t.t_entrena / 60], '*', color=VINO, ms=14)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Filas de entrenamiento'); ax.set_ylabel('Tiempo de entrenamiento (minutos)')
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig('figuras/escala_tiempo_entrenamiento.png'); plt.close(fig)
json.dump(dict(exponente=float(b), const=float(a)), open(f'{OUT}/ajuste_tiempo_rf.json', 'w'))
proy = {int(v): float(np.exp(a) * v ** b) for v in [27_334_510, 39_699_242]}
json.dump(proy, open(f'{OUT}/proyeccion_rf_segundos.json', 'w'))
m_ = lambda *_: None
with open('cifras.tex', 'a', encoding='utf-8') as f:
    f.write(f'\\newcommand{{\\expRF}}{{{b:.2f}}}\n')
    f.write(f'\\newcommand{{\\proyRFfull}}{{{fmt_t(proy[27_334_510])}}}\n')
    f.write(f'\\newcommand{{\\proyRFtabla}}{{{fmt_t(proy[39_699_242])}}}\n')

# tiempo de imputacion por escenario
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(dae_s.filas, dae_s.seg_escenario, 'o-', color=VINO, lw=2, label='Red neuronal (1 semilla)')
ax.plot([dae_t.filas], [dae_t.seg_escenario], '*', color=VINO, ms=14, label='Red neuronal (ensamble de 3)')
ax.plot(rf.filas, rf.seg_escenario, 's-', color=GRIS, lw=2, label='Random Forest')
ax.set_xscale('log'); ax.set_xlabel('Filas de entrenamiento'); ax.set_ylabel('Segundos por escenario (50 000 filas de prueba)')
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig('figuras/escala_tiempo_imputacion.png'); plt.close(fig)

# por mecanismo
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=False)
for ax, mec in zip(axs, ['MCAR', 'MAR', 'MNAR']):
    s = MM[MM.mecanismo == mec].groupby(['modelo', 'n', 'filas']).acc.mean().reset_index()
    d1 = s[(s.modelo == 'DAE') & (s.n != 'todo')]; d2 = s[(s.modelo == 'DAE') & (s.n == 'todo')]; r1 = s[s.modelo == 'RF']
    ax.plot(d1.filas, d1.acc * 100, 'o-', color=VINO, label='Red (1 semilla)')
    ax.plot(d2.filas, d2.acc * 100, '*', color=VINO, ms=13, label='Red (ensamble)')
    ax.plot(r1.filas, r1.acc * 100, 's-', color=GRIS, label='Random Forest')
    gm = g0[(g0.mecanismo == mec)]
    ax.axhline(gm[gm.metodo == 'baseline'].acc_micro.mean() * 100, color=NEGRO, ls=':', label='Moda global')
    ax.axhline(gm[gm.metodo == 'moda_municipio'].acc_micro.mean() * 100, color=DORADO, ls='--', label='Moda municipio')
    ax.set_xscale('log'); ax.set_title(mec); ax.set_xlabel('Filas de entrenamiento')
axs[0].set_ylabel('Exactitud (%)'); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig('figuras/escala_mecanismos.png'); plt.close(fig)

# curvas de aprendizaje
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
cols = plt.cm.viridis(np.linspace(0, 0.9, 5))
for (n, et, nrows), c in zip(PRUEBAS, cols):
    cv = pd.read_csv(f'{R}/{n}/dae/curva_{et}_seed0.csv')
    axs[0].plot(range(1, len(cv) + 1), cv.val_loss, '-', color=c, label=f'{nrows:,}'.replace(',', ' '))
    axs[1].plot(range(1, len(cv) + 1), cv.loss, '-', color=c)
axs[0].set_title('Pérdida de validación (semilla 0)'); axs[1].set_title('Pérdida de entrenamiento (semilla 0)')
for ax in axs:
    ax.set_xlabel('Época')
axs[0].set_ylabel('Pérdida en celdas ocultas'); axs[0].legend(title='Filas', fontsize=8)
fig.tight_layout(); fig.savefig('figuras/curvas_todas.png'); plt.close(fig)

# val loss vs N
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(M[M.modelo == 'DAE'].filas, M[M.modelo == 'DAE'].val_loss, 'o-', color=VINO, lw=2)
ax.set_xscale('log'); ax.set_xlabel('Filas de entrenamiento'); ax.set_ylabel('Mejor pérdida de validación')
fig.tight_layout(); fig.savefig('figuras/escala_valloss.png'); plt.close(fig)

# estratos
fig, axs = plt.subplots(1, 4, figsize=(12, 3.6))
for ax, est in zip(axs, ['moda < 70%', 'moda 70-85%', 'moda 85-95%', 'moda >= 95%']):
    s = EE[EE.estrato == est]
    d1 = s[(s.modelo == 'DAE') & (s.n != 'todo')]; d2 = s[(s.modelo == 'DAE') & (s.n == 'todo')]; r1 = s[s.modelo == 'RF']
    ax.plot(d1.filas, d1.acc, 'o-', color=VINO); ax.plot(d2.filas, d2.acc, '*', color=VINO, ms=12)
    ax.plot(r1.filas, r1.acc, 's-', color=GRIS); ax.axhline(s.moda.iloc[0], color=NEGRO, ls=':')
    ax.set_xscale('log'); ax.set_title(est, fontsize=9); ax.set_xlabel('Filas')
axs[0].set_ylabel('Exactitud (%)')
fig.tight_layout(); fig.savefig('figuras/escala_estratos.png'); plt.close(fig)

# dispersion por variable
fig, ax = plt.subplots(figsize=(5.6, 5.4))
ax.scatter(VV.accuracy_rf * 100, VV.accuracy_dae * 100, s=22, color=VINO, alpha=0.8)
lim = [50, 101]
ax.plot(lim, lim, color=NEGRO, lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Exactitud del Random Forest, 10 M (%)'); ax.set_ylabel('Exactitud de la red, ensamble 27.3 M (%)')
fig.tight_layout(); fig.savefig('figuras/dispersion_variables.png'); plt.close(fig)
print(M.round(4).to_string())
print('ajuste RF: exponente', round(b, 3), 'proyeccion 27.3M', fmt_t(proy[27_334_510]), '39.7M', fmt_t(proy[39_699_242]))
print('variables DAE>RF', int((VV.accuracy_dae > VV.accuracy_rf).sum()), 'RF>DAE', int((VV.accuracy_rf > VV.accuracy_dae).sum()),
      'corr', round(VV.accuracy_dae.corr(VV.accuracy_rf), 4))

# ------------------------------------------------------------------ analisis por variable y tamano
import re as _re
dic = pd.read_excel('datos/FD_viviendas.xlsx')
nef = pd.read_excel('datos/FD_viviendas_no_especificado.xlsx')
_RE = _re.compile(r'-?\d+(?:\.\d+)?')
_nem = {}
for r_ in nef.itertuples(index=False):
    _nem.setdefault(str(r_[0]).strip(), []).append(float(r_[1]))
_vals = {}
for var, gg in dic.groupby(dic.columns[0], sort=False):
    s = set()
    for t in gg[dic.columns[3]]:
        s.update(float(x) for x in _RE.findall(str(t)))
    _vals[str(var).strip()] = s
K = {v: len(_vals[v] - set(_nem.get(v, []))) for v in _vals}


def acc_var(n, et, mod):
    f = f'{R}/{n}/' + (f'dae/{et}_por_variable.csv' if mod == 'DAE' else 'rf/rf_por_variable.csv')
    v = pd.read_csv(f)
    c = v[(v.tipo == 'categorica') & (v.metodo == mod)].copy()
    c['a'] = c.accuracy * c.n_celdas
    return c.groupby('variable').apply(lambda d: d.a.sum() / d.n_celdas.sum())


fa = pd.read_csv(f'{R}/todo/dae/dae_todo_por_variable.csv')
cat_ = fa[(fa.tipo == 'categorica')].copy()
cat_['a'] = cat_.accuracy * cat_.n_celdas
moda_v = cat_[cat_.metodo == 'baseline'].groupby('variable').apply(lambda d: d.a.sum() / d.n_celdas.sum())
cols = {'moda': moda_v}
for n, et, nrows in PRUEBAS:
    cols[f'dae_{n}'] = acc_var(n, et, 'DAE')
    if n != 'todo':
        cols[f'rf_{n}'] = acc_var(n, et, 'RF')
VS = pd.DataFrame(cols)
VS['K'] = [K.get(v, np.nan) for v in VS.index]
VS.to_csv(f'{OUT}/variables_por_tamano.csv')

fig, ax = plt.subplots(figsize=(6.4, 4))
ax.hist(VS.moda * 100, bins=np.arange(30, 101, 5), color=VINO, alpha=0.85, edgecolor='white')
for xv in [70, 85, 95]:
    ax.axvline(xv, color=NEGRO, ls='--', lw=1)
ax.set_xlabel('Exactitud de la moda en la variable (%)'); ax.set_ylabel('Número de variables')
fig.tight_layout(); fig.savefig('figuras/hist_moda.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.scatter(VS.moda * 100, (VS.dae_todo - VS.moda) * 100, s=24, color=VINO, label='Red (ensamble, 27.3 M)')
ax.scatter(VS.moda * 100, (VS.rf_10000000 - VS.moda) * 100, s=24, color=GRIS, marker='s', label='Random Forest (10 M)')
ax.axhline(0, color=NEGRO, lw=0.8)
ax.set_xlabel('Exactitud de la moda en la variable (%)'); ax.set_ylabel('Mejora sobre la moda (puntos porcentuales)')
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig('figuras/mejora_vs_moda.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.4))
sc = ax.scatter(VS.K, VS.dae_todo * 100, c=VS.moda * 100, cmap='viridis', s=30)
ax.set_xlabel('Número de categorías válidas de la variable'); ax.set_ylabel('Exactitud de la red (%)')
cb = fig.colorbar(sc); cb.set_label('Exactitud de la moda (%)')
fig.tight_layout(); fig.savefig('figuras/acc_vs_categorias.png'); plt.close(fig)

ganancia = (VS.dae_10000000 - VS.dae_100000) * 100
ganancia_rf = (VS.rf_10000000 - VS.rf_100000) * 100
VS.assign(g_dae=ganancia, g_rf=ganancia_rf).to_csv(f'{OUT}/ganancia_100k_10m.csv')
print('K min/max', VS.K.min(), VS.K.max(), 'corr acc-K', round(VS.dae_todo.corr(VS.K), 3), 'corr mejora-moda', round((VS.dae_todo - VS.moda).corr(VS.moda), 3))
print('ganancia DAE 100k->10M media', round(ganancia.mean(), 2), 'RF', round(ganancia_rf.mean(), 2), 'vars DAE mejora >1pp', int((ganancia > 1).sum()), 'RF', int((ganancia_rf > 1).sum()))
