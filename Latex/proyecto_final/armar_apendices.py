"""Genera capitulos/10_apendices.tex y las salidas literales limpias (salidas/*.txt)."""
import os
import re
import shutil
import textwrap

R = 'resultados'
os.makedirs('salidas', exist_ok=True)
PRUEBAS = [('100000', 'dae_100k', '100\\,000'), ('500000', 'dae_500k', '500\\,000'), ('1000000', 'dae_1m', '1\\,000\\,000'),
           ('10000000', 'dae_10m', '10\\,000\\,000'), ('todo', 'dae_todo', '27\\,334\\,510 (todas)')]
FILTRO = ['UserWarning', 'warnings.warn', 'oneDNN', 'absl::', 'W0000', 'I0000', 'cpu_feature_guard', 'To enable the following',
          'WARNING:', 'tensorflow/', 'GPU support', 'Prefetch autotuner', 'port.cc']


def limpiar(src, dst, solo=None, ancho=118):
    t = open(src, encoding='utf-8', errors='ignore').read().replace('\r', '\n')
    out = []
    for l in t.split('\n'):
        if any(f in l for f in FILTRO):
            continue
        if solo and not re.search(solo, l):
            continue
        l = l.rstrip()
        if not l.strip():
            if out and out[-1] != '':
                out.append('')
            continue
        out += textwrap.wrap(l, ancho, subsequent_indent='    ', break_long_words=True) or ['']
    while out and out[-1] == '':
        out.pop()
    open(dst, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    return len(out)


T = []
A = T.append

# ----------------------------------------------------------------------------- A
A(r'''\section{Diccionario de variables}\label{ap:dicc}
La Tabla~\ref{tab:dicc} enumera las 86 variables del diccionario. La columna de categorías indica el número de valores válidos sin contar el código de no especificado.
\input{tablas/diccionario_variables.tex}
\input{tablas/valores_diccionario.tex}
''')

# ----------------------------------------------------------------------------- B
A(r'''\clearpage
\section{Tablas completas de resultados}\label{ap:tablas}
\input{tablas/accuracy_variables.tex}
\input{tablas/variables_escala.tex}
\input{tablas/escenarios_tamano.tex}
''')

# ----------------------------------------------------------------------------- C
A(r'''\clearpage
\section{Resultados detallados de cada prueba}\label{ap:pruebas}
Este apéndice reúne, para cada tamaño de entrenamiento, la salida completa del programa: resultados por escenario, diagnóstico por variable, estratos y figuras. Todas las pruebas usan las mismas 50\,000 viviendas de prueba y las mismas 15 máscaras.
''')
for n, et, txt in PRUEBAS:
    ens = ' (ensamble de tres semillas)' if n == 'todo' else ' (una semilla)'
    A(f'\\clearpage\n\\subsection{{Prueba con {txt} filas de entrenamiento}}\\label{{ap:p{n}}}\n')
    A(f'\\subsubsection{{Red neuronal{ens}}}\n\\input{{tablas/estr_{n}_DAE.tex}}\n')
    A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=0.78\\linewidth]{{{n}/dae/{et}_curvas_aprendizaje.png}}\n'
      f'\\caption{{Curvas de aprendizaje de la red con {txt} filas de entrenamiento.}}\\label{{fig:cur_{n}}}\n\\end{{figure}}\n')
    A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/dae/{et}_precision_global.png}}\n'
      f'\\caption{{Exactitud y mejora de RMSE de la red por mecanismo y nivel ({txt} filas).}}\\label{{fig:pg_{n}_dae}}\n\\end{{figure}}\n')
    A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/dae/{et}_diagnostico.png}}\n'
      f'\\caption{{Diagnóstico por variable de la red ({txt} filas).}}\\label{{fig:dg_{n}_dae}}\n\\end{{figure}}\n')
    A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/dae/{et}_numericas.png}}\n'
      f'\\caption{{Variables numéricas de la red ({txt} filas).}}\\label{{fig:nm_{n}_dae}}\n\\end{{figure}}\n')
    A(f'\\begin{{figure}}[p]\\centering\n\\includegraphics[height=0.86\\textheight]{{{n}/dae/{et}_accuracy_por_variable.png}}\n'
      f'\\caption{{Exactitud por variable de la red ({txt} filas).}}\\label{{fig:av_{n}_dae}}\n\\end{{figure}}\n')
    A(f'\\input{{tablas/esc_{n}_DAE.tex}}\n\\input{{tablas/diag_{n}_DAE.tex}}\n')
    if n != 'todo':
        A(f'\\clearpage\n\\subsubsection{{Random Forest}}\n\\input{{tablas/estr_{n}_RF.tex}}\n')
        A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/rf/rf_precision_global.png}}\n'
          f'\\caption{{Exactitud y mejora de RMSE del bosque por mecanismo y nivel ({txt} filas).}}\\label{{fig:pg_{n}_rf}}\n\\end{{figure}}\n')
        A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/rf/rf_diagnostico.png}}\n'
          f'\\caption{{Diagnóstico por variable del bosque ({txt} filas).}}\\label{{fig:dg_{n}_rf}}\n\\end{{figure}}\n')
        A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/rf/rf_numericas.png}}\n'
          f'\\caption{{Variables numéricas del bosque ({txt} filas).}}\\label{{fig:nm_{n}_rf}}\n\\end{{figure}}\n')
        A(f'\\begin{{figure}}[p]\\centering\n\\includegraphics[height=0.86\\textheight]{{{n}/rf/rf_accuracy_por_variable.png}}\n'
          f'\\caption{{Exactitud por variable del bosque ({txt} filas).}}\\label{{fig:av_{n}_rf}}\n\\end{{figure}}\n')
        A(f'\\input{{tablas/esc_{n}_RF.tex}}\n\\input{{tablas/diag_{n}_RF.tex}}\n')
        A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/comparacion/comparacion_precision_global.png}}\n'
          f'\\caption{{Comparación directa de la red (una semilla) y el bosque con {txt} filas de entrenamiento.}}\\label{{fig:cmp_{n}}}\n\\end{{figure}}\n')
        A(f'\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{n}/comparacion/comparacion_numericas.png}}\n'
          f'\\caption{{Comparación de las variables numéricas con {txt} filas de entrenamiento.}}\\label{{fig:cmpn_{n}}}\n\\end{{figure}}\n')
        A(f'\\begin{{figure}}[p]\\centering\n\\includegraphics[height=0.86\\textheight]{{{n}/comparacion/comparacion_accuracy_por_variable.png}}\n'
          f'\\caption{{Exactitud por variable de los cuatro métodos con {txt} filas de entrenamiento.}}\\label{{fig:cmpv_{n}}}\n\\end{{figure}}\n')

# ----------------------------------------------------------------------------- D salidas literales
A(r'''\clearpage
\section{Salidas literales del programa}\label{ap:salidas}
Este apéndice reproduce la salida de la terminal de los comandos principales. Se omitieron las advertencias internas de TensorFlow y de scikit-learn, y las barras de progreso del entrenamiento; las líneas largas se dividieron para ajustarlas a la página.
\scriptsize
''')
bloques = [('Preparación de los datos: \\texttt{split}', '/mnt/user-data/uploads/01_split.txt', None),
           ('Preparación de los datos: \\texttt{prepare} (corrida del estudio principal)', None, 'prepare')]
# split y prepare del estudio principal: se extraen del historial de comandos
hist = open(f'{R}/historial_comandos.txt', encoding='utf-8', errors='ignore').read()
i0 = hist.index('python comun.py split')
i1 = hist.index('if exist data\\final\\meta.pkl')
tmp = hist[i0:i1]
open('salidas/_split_prepare_raw.txt', 'w', encoding='utf-8').write(tmp)
n_ = limpiar('salidas/_split_prepare_raw.txt', 'salidas/00_split_prepare.txt')
A('\\subsection{Preparación de los datos (\\texttt{split} y \\texttt{prepare})}\n\\verbatiminput{salidas/00_split_prepare.txt}\n')
for n, et, txt in PRUEBAS:
    d = f'{R}/{n}'
    A(f'\\subsection{{Prueba con {txt} filas}}\n')
    limpiar(f'{d}/dae/01_train.txt', f'salidas/{n}_dae_train.txt', solo=r'Entrenando con|semilla \d')
    A(f'\\paragraph{{Entrenamiento de la red}}\n\\verbatiminput{{salidas/{n}_dae_train.txt}}\n')
    limpiar(f'{d}/dae/03_diagnostico.txt', f'salidas/{n}_dae_diag.txt')
    A(f'\\paragraph{{Diagnóstico de la red}}\n\\verbatiminput{{salidas/{n}_dae_diag.txt}}\n')
    if n != 'todo':
        limpiar(f'{d}/rf/01_fit.txt', f'salidas/{n}_rf_fit.txt')
        A(f'\\paragraph{{Ajuste del bosque}}\n\\verbatiminput{{salidas/{n}_rf_fit.txt}}\n')
        limpiar(f'{d}/rf/03_diagnostico.txt', f'salidas/{n}_rf_diag.txt')
        A(f'\\paragraph{{Diagnóstico del bosque}}\n\\verbatiminput{{salidas/{n}_rf_diag.txt}}\n')
        limpiar(f'{d}/comparacion/04_comparar.txt', f'salidas/{n}_cmp.txt')
        A(f'\\paragraph{{Comparación}}\n\\verbatiminput{{salidas/{n}_cmp.txt}}\n')
        ap = f'{d}/rf/05_apply_1M.txt'
        if os.path.exists(ap):
            limpiar(ap, f'salidas/{n}_rf_apply.txt', solo=r'bloque (0|5|10|15|16):|tope|Tabla|Imputando')
            A(f'\\paragraph{{Imputación del bosque sobre un millón de filas de la tabla (bloques seleccionados)}}\n\\verbatiminput{{salidas/{n}_rf_apply.txt}}\n')
        tt = f'{d}/rf/tiempo_total.txt'
        if os.path.exists(tt):
            limpiar(tt, f'salidas/{n}_rf_tiempo.txt')
            A(f'\\paragraph{{Tiempo total del ajuste y evaluación del bosque}}\n\\verbatiminput{{salidas/{n}_rf_tiempo.txt}}\n')
    else:
        tt = f'{d}/dae/tiempo_total.txt'
        limpiar(tt, f'salidas/{n}_dae_tiempo.txt')
        A(f'\\paragraph{{Tiempo total (entrenamiento de tres semillas, evaluación y diagnóstico)}}\n\\verbatiminput{{salidas/{n}_dae_tiempo.txt}}\n')
limpiar(f'{R}/tiempos.txt', 'salidas/tiempos.txt')
A('\\subsection{Tiempos de imputación del bosque sobre un millón de filas}\n\\verbatiminput{salidas/tiempos.txt}\n')
A('\\normalsize\n')

# ----------------------------------------------------------------------------- E comandos
cmds = []
for l in hist.replace('\r', '').split('\n'):
    m = re.match(r'^\(?e?n?t?o?r?n?o?\)? ?C:\\[^>]*>(.+)$', l)
    if m and m.group(1).strip():
        cmds.append(m.group(1).strip())
vistos = []
for c in cmds:
    if c.startswith(('echo ', 'if errorlevel', 'if not exist', 'if exist', 'dir ', 'type ', 'copy /Y')):
        if not c.startswith('echo {') and not c.startswith('echo inicio') and not c.startswith('echo fin') and not c.startswith('echo Inicio') and not c.startswith('echo Fin'):
            continue
    vistos.append(c)
open('salidas/comandos.txt', 'w', encoding='utf-8').write('\n'.join(textwrap.fill(c, 118, subsequent_indent='    ', break_long_words=True) for c in vistos) + '\n')
A(r'''\clearpage
\section{Comandos ejecutados}\label{ap:comandos}
Comandos del estudio principal, extraídos del registro de la terminal (se omiten los comandos de verificación de archivos y de copia). El historial completo se entrega en el archivo \texttt{resultados/historial\_comandos.txt}.
\scriptsize
\verbatiminput{salidas/comandos.txt}
\normalsize
''')

# ----------------------------------------------------------------------------- F archivos
A(r'''\clearpage
\section{Estructura de la entrega}\label{ap:entrega}
\begin{table}[H]\centering\small
\caption{Contenido de la carpeta de entrega.}
\begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}X}
\toprule
Carpeta o archivo & Contenido\\
\midrule
\texttt{main.tex} y \texttt{capitulos/} & Documento en LaTeX, con un archivo por capítulo\\
\texttt{preambulo.tex}, \texttt{parametros.tex}, \texttt{cifras.tex} & Paquetes y estilos de la plantilla, hiperparámetros y cifras citadas en el texto (generadas)\\
\texttt{resultados/100000}, \texttt{500000}, \texttt{1000000}, \texttt{10000000}, \texttt{todo} & Salidas de cada prueba: \texttt{dae/}, \texttt{rf/} y \texttt{comparacion/}, con CSV, figuras y registros de la terminal\\
\texttt{resultados/previa} & Resultados de la corrida previa, con 1\,000\,000 de filas de prueba\\
\texttt{resultados/consolidado} & Tablas maestras generadas por \texttt{consolidar.py}\\
\texttt{figuras/} & Gráficas comparativas generadas por \texttt{consolidar.py}\\
\texttt{tablas/} & Tablas generadas por \texttt{generar\_tablas.py}\\
\texttt{salidas/} & Salidas literales limpias que se incluyen en el Apéndice~\ref{ap:salidas}\\
\texttt{datos/} & Diccionarios de variables en Excel\\
\texttt{consolidar.py}, \texttt{generar\_tablas.py}, \texttt{armar\_apendices.py} & Scripts que regeneran cifras, tablas y apéndices a partir de los resultados\\
\bottomrule
\end{tabularx}
\end{table}
Para regenerar el documento tras modificar los resultados: \texttt{python consolidar.py}, \texttt{python generar\_tablas.py}, \texttt{python armar\_apendices.py}, y compilar con \texttt{pdflatex}, \texttt{bibtex}, \texttt{pdflatex}, \texttt{pdflatex}.

El código del experimento (\texttt{comun.py}, \texttt{imputacion\_dae.py} e \texttt{imputacion\_rf.py}) se entrega como archivos adjuntos, junto con los modelos entrenados y los arreglos de prueba.
''')

A(r"""\clearpage
\section{Corrida previa con 1\,000\,000 de filas de prueba}\label{ap:previa}
La corrida previa ejecutó el mismo procedimiento en otro equipo, con 1\,000\,000 de viviendas de prueba, la red con las 27\,334\,510 filas y tres semillas, y el bosque con 100\,000 filas. Sus resultados se usan en la Sección~\ref{sec:previa} para verificar la reproducibilidad. Las tablas y figuras siguientes son su salida completa.
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{previa/comparacion_precision_global.png}
\caption{Corrida previa: exactitud y mejora de RMSE de los cuatro métodos por mecanismo y nivel.}
\end{figure}
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{previa/comparacion_numericas.png}
\caption{Corrida previa: variables numéricas.}
\end{figure}
\begin{figure}[H]\centering
\includegraphics[width=0.8\linewidth]{previa/dae_final_curvas_aprendizaje.png}
\caption{Corrida previa: curvas de aprendizaje de las tres semillas.}
\end{figure}
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{previa/dae_final_diagnostico.png}
\caption{Corrida previa: diagnóstico de la red.}
\end{figure}
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{previa/rf_diagnostico.png}
\caption{Corrida previa: diagnóstico del bosque.}
\end{figure}
\begin{figure}[p]\centering
\includegraphics[height=0.86\textheight]{previa/comparacion_accuracy_por_variable.png}
\caption{Corrida previa: exactitud por variable de los cuatro métodos.}
\end{figure}
\input{tablas/esc_previa.tex}
\input{tablas/diag_previa_DAE.tex}
\input{tablas/diag_previa_RF.tex}
""")

A(r"""\clearpage
\section{Resultados por escenario según el tamaño de entrenamiento}\label{ap:escenarios_tamano}
\input{tablas/escenarios_tamano_acc.tex}
\input{tablas/escenarios_tamano_r2.tex}
""")

exec(open('_extra_apendices.py', encoding='utf-8').read())

# ----------------------------------------------------------------------------- G glosario
A(r'''\clearpage
\section{Glosario}\label{ap:glosario}
\begin{description}[leftmargin=2.5em,style=nextline]
\item[Celda] Valor de una variable en una vivienda; intersección de una fila y una columna.
\item[Código de no especificado (NE)] Valor del diccionario (por ejemplo 9, 99 o 999) que indica que la respuesta no se obtuvo. Es el faltante real que se imputa.
\item[Pase] Valor nulo que indica que la pregunta no aplicaba a la vivienda. No se imputa.
\item[Variable imputable] Variable a la que el diccionario asigna un código de no especificado.
\item[Variable guía (\emph{driver})] Variable siempre observada de la que depende la probabilidad de pérdida en el mecanismo MAR (\texttt{TAMLOC}).
\item[Escenario] Combinación de un mecanismo de pérdida y un nivel de pérdida aplicada al conjunto de prueba.
\item[Prueba] Cada uno de los cinco tamaños de entrenamiento del estudio de escalamiento.
\item[Línea base] Método sencillo contra el cual se compara un modelo: la moda o media global y la moda o media por municipio.
\item[Moda] Categoría más frecuente de una variable.
\item[Exactitud (\emph{accuracy})] Proporción de celdas ocultas imputadas con la categoría correcta.
\item[F1 macro] Promedio simple, entre categorías, de la media armónica de precisión y exhaustividad.
\item[$R^2$] Fracción de la varianza de los valores ocultos explicada por la imputación.
\item[RMSE, MAE] Raíz del error cuadrático medio y error absoluto medio.
\item[Perfil geográfico] Conjunto de columnas con las frecuencias suavizadas de cada categoría en el municipio y el tamaño de localidad de la vivienda.
\item[Leave-one-out] Técnica que resta de un estadístico de grupo el aporte de la propia fila, para evitar que el perfil contenga la respuesta.
\item[Autoencoder con eliminación de ruido (DAE)] Red que reconstruye datos originales a partir de una versión corrompida.
\item[Cuello de botella] Capa de menor dimensión entre el codificador y el decodificador.
\item[Época] Una pasada por los datos de entrenamiento; en este trabajo, 3000 pasos de 2048 filas.
\item[Detención temprana] Interrupción del entrenamiento cuando la pérdida de validación deja de mejorar.
\item[Sobreajuste] Ajuste de la red al ruido de los datos de entrenamiento, con empeoramiento de la pérdida de validación.
\item[Ensamble] Combinación de las salidas de varios modelos entrenados con distinta semilla.
\item[Bosque aleatorio] Conjunto de árboles de decisión entrenados con muestras bootstrap y selección aleatoria de variables.
\item[MissForest] Algoritmo iterativo de imputación que entrena un bosque por variable.
\item[MCAR, MAR, MNAR] Pérdida completamente al azar, al azar y no al azar.
\item[Fuga de información] Uso, durante el entrenamiento, de datos que contienen la respuesta que se quiere predecir.
\end{description}
''')
open('capitulos/10_apendices.tex', 'w', encoding='utf-8').write('\n'.join(T))
print('apendices listos', len(T))
