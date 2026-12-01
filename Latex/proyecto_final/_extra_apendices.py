# Este archivo se ejecuta desde armar_apendices.py (comparte A, PRUEBAS).
A(r"""\clearpage
\section{Derivaciones}\label{ap:derivaciones}
\subsection{Gradiente de la entropía cruzada con softmax}
Sea $\mathbf{z}\in\mathbb{R}^K$, $p_c=e^{z_c}/\sum_k e^{z_k}$ y $\mathcal{L}=-\log p_y$. Entonces
\begin{equation}
\mathcal{L}=-z_y+\log\sum_{k}e^{z_k},\qquad
\frac{\partial\mathcal{L}}{\partial z_c}=-\mathbf{1}[c=y]+\frac{e^{z_c}}{\sum_k e^{z_k}}=p_c-\mathbf{1}[c=y].
\end{equation}
El gradiente es acotado, con valores en $[-1,1]$, y se anula solo cuando $p_y=1$.

\subsection{Corrección del sesgo inicial de Adam}
Con $m_0=0$ y gradientes con esperanza constante $\mu$, la recursión $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ da
\begin{equation}
\mathbb{E}[m_t]=(1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}\mu=(1-\beta_1^{t})\,\mu.
\end{equation}
La estimación de $\mu$ está sesgada hacia cero en los primeros pasos, y dividir entre $1-\beta_1^t$ la corrige. El mismo argumento aplica al segundo momento con $\beta_2$.

\subsection{El suavizado jerárquico como media posterior}
Sea $\mathbf{c}=(c_1,\dots,c_K)$ el conteo de las categorías en un grupo con $N=\sum_k c_k$ viviendas, y se supone un prior de Dirichlet con parámetros $\alpha\,\mathbf{p}_0$, donde $\mathbf{p}_0$ es la frecuencia del nivel superior. La posterior es Dirichlet con parámetros $\mathbf{c}+\alpha\mathbf{p}_0$ y su media es
\begin{equation}
\hat{p}_c=\frac{c_c+\alpha\,p_{0,c}}{N+\alpha},
\end{equation}
que es la fórmula del suavizado de la Sección~\ref{sec:perfilgeo}. El parámetro $\alpha$ es el número de observaciones ficticias del prior: un grupo con $N\ll\alpha$ queda cerca de $\mathbf{p}_0$ y uno con $N\gg\alpha$ queda cerca de su frecuencia observada.

\subsection{Leave-one-out}
Si la fila $i$ del grupo $g$ tiene la categoría $y_i$, su perfil sin corregir incluye $\mathbf{1}[y_i=c]$ en el conteo de la categoría $c$. El perfil con leave-one-out usa
\begin{equation}
\hat{p}^{(-i)}_c=\frac{c_c-\mathbf{1}[y_i=c]+\alpha\,p_{0,c}}{N-1+\alpha},
\end{equation}
de modo que el perfil de la fila $i$ no contiene información de $y_i$. Sin esa corrección, el perfil contiene una fracción $1/(N+\alpha)$ de la respuesta, un término que la red puede aprender a leer, sobre todo en grupos pequeños.

\subsection{Muestreo ponderado sin reemplazo}
Se asigna a cada candidata $i$ la clave $\kappa_i=u_i^{1/w_i}$ con $u_i\sim U(0,1)$ independientes. Como $P(\kappa_i\le t)=P(u_i\le t^{w_i})=t^{w_i}$, la densidad es $w_it^{w_i-1}$, y la probabilidad de que $\kappa_i$ sea la mayor es
\begin{equation}
\int_0^1 w_it^{w_i-1}\prod_{j\ne i}t^{w_j}\,dt=w_i\int_0^1t^{\sum_j w_j-1}dt=\frac{w_i}{\sum_j w_j}.
\end{equation}
Elegir las $k$ claves mayores reproduce, por tanto, un muestreo secuencial sin reemplazo en el que cada elemento se elige con probabilidad proporcional a su peso \citep{efraimidis2006}. Como $\log$ es monótona, ordenar por $\log(u_i)/w_i$ es equivalente y numéricamente más estable.

\subsection{Propiedades del índice de Gini}
Para un nodo con proporciones $\hat{p}_c$, $G=1-\sum_c\hat{p}_c^2=\sum_c\hat{p}_c(1-\hat{p}_c)$ es la probabilidad de que dos observaciones elegidas al azar del nodo, con reemplazo, pertenezcan a clases distintas. Es cero si el nodo es puro y alcanza su máximo, $1-1/K$, con clases equiprobables. La reducción de impureza de una partición es no negativa, porque $G$ es cóncava en $\hat{\mathbf{p}}$ y el promedio ponderado de la impureza de los hijos no supera la del padre.

\subsection{Varianza del promedio de árboles correlacionados}
Sean $T_1,\dots,T_B$ predicciones con varianza $\sigma^2$ y correlación por pares $\rho$. Entonces
\begin{equation}
\mathrm{Var}\Big(\frac1B\sum_b T_b\Big)=\frac{1}{B^2}\Big(B\sigma^2+B(B-1)\rho\sigma^2\Big)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2.
\end{equation}
Con $B\to\infty$ la varianza tiende a $\rho\sigma^2$: agregar árboles no reduce el término asociado a la correlación, y por eso el bosque selecciona variables al azar en cada nodo.

\subsection{Fracción de observaciones fuera de bolsa}
En una muestra bootstrap de tamaño $n$, la probabilidad de que una observación dada no sea elegida es $(1-1/n)^n$, que tiende a $e^{-1}\approx0.368$ cuando $n\to\infty$. Cada árbol deja fuera, en promedio, 36.8\,\% de las observaciones.

\subsection{Exactitud de la moda y error mínimo}
Si una variable tiene categorías con probabilidades $\pi_1\ge\pi_2\ge\dots$, la moda acierta con probabilidad $\pi_1$. Un clasificador que usa información $\mathbf{x}$ acierta con $\mathbb{E}_{\mathbf{x}}[\max_c P(y=c\mid\mathbf{x})]$, que es mayor o igual a $\pi_1$ porque la esperanza de un máximo es mayor o igual al máximo de las esperanzas:
\begin{equation}
\mathbb{E}_{\mathbf{x}}\big[\max_c P(y=c\mid\mathbf{x})\big]\ge\max_c\mathbb{E}_{\mathbf{x}}\big[P(y=c\mid\mathbf{x})\big]=\pi_1.
\end{equation}
La mejora sobre la moda es, por tanto, una medida de la información que aportan las demás columnas.
""")

A(r"""\clearpage
\section{Catálogo de funciones del código}\label{ap:funciones}
Las tablas siguientes enumeran las funciones de cada programa con su propósito. El código fuente se entrega como archivos adjuntos y no se reproduce en este documento.
\subsection{\texttt{comun.py}}
{\small
\begin{longtable}{>{\raggedright\arraybackslash}p{4.6cm}>{\raggedright\arraybackslash}p{11.4cm}}
\toprule Función & Propósito\\ \midrule\endfirsthead
\toprule Función & Propósito\\ \midrule\endhead
\bottomrule\endfoot
\texttt{P} & Construye la ruta de un archivo dentro de la carpeta del experimento.\\
\texttt{\_parse\_value}, \texttt{apply\_overrides}, \texttt{add\_common\_args} & Interpretan las opciones \texttt{--set clave=valor} y \texttt{--tag}, con atajos como \texttt{500k}, \texttt{1M} y \texttt{todo}.\\
\texttt{cargar\_meta}, \texttt{guardar\_meta}, \texttt{leer\_meta} & Leen los diccionarios de Excel, construyen los metadatos y los guardan en \texttt{meta.pkl}.\\
\texttt{sql\_columnas}, \texttt{sql\_ne}, \texttt{sql\_malo}, \texttt{sql\_cte}, \texttt{sql\_perfil} & Construyen consultas SQL para convertir columnas, detectar no especificados e inválidos, y calcular la bitácora de validación.\\
\texttt{conectar\_trabajo}, \texttt{conectar\_origen} & Abren la base de trabajo y la base original (esta última en solo lectura).\\
\texttt{iter\_query}, \texttt{iter\_tabla\_final} & Recorren el resultado de una consulta o la tabla final por bloques.\\
\texttt{stage\_info}, \texttt{stage\_perfil}, \texttt{stage\_split} & Etapas de resumen, perfil de nulos y creación de \texttt{tabla\_final} con la partición.\\
\texttt{df\_a\_arrays}, \texttt{\_num\_transformado} & Convierten un bloque de filas en los arreglos \texttt{Xc}, \texttt{Xn} y \texttt{S}.\\
\texttt{desescalar} & Invierte la estandarización y el logaritmo de las numéricas y asegura valores válidos.\\
\texttt{codificar\_entrada}, \texttt{empaquetar\_objetivo}, \texttt{decodificar} & Arman la entrada y el objetivo de la red y convierten su salida en categorías y valores.\\
\texttt{geo\_indices}, \texttt{construir\_geo}, \texttt{construir\_geo\_duckdb} & Asignan grupos geográficos y acumulan los conteos del perfil.\\
\texttt{geo\_perfil}, \texttt{geo\_perfil\_variable}, \texttt{cargar\_g} & Calculan el perfil suavizado (con leave-one-out si procede), completo o de una variable, y cargan el vector de grupos.\\
\texttt{\_z}, \texttt{valores\_columna} & Calculan valores estandarizados que usan los pesos de MAR y MNAR.\\
\texttt{crear\_mascara}, \texttt{normalizar\_niveles} & Generan las máscaras de pérdida de los tres mecanismos.\\
\texttt{\_consulta\_split}, \texttt{\_escribir\_split}, \texttt{cargar\_arrays} & Leen cada conjunto de la base, escriben los arreglos en disco y los cargan con lectura mapeada.\\
\texttt{stage\_prepare} & Calcula estadísticos, perfil geográfico, arreglos y los 15 escenarios.\\
\texttt{listar\_escenarios}, \texttt{valores\_originales} & Enumeran las máscaras guardadas y reconstruyen los valores originales.\\
\texttt{violaciones\_reglas} & Mide las violaciones de las reglas de consistencia.\\
\texttt{evaluar\_escenario} & Calcula todas las métricas de un escenario por variable y globales.\\
\texttt{baseline\_predicciones}, \texttt{baseline\_municipio\_predicciones} & Generan las imputaciones de la moda o media global y por municipio.\\
\texttt{exportar\_resultados}, \texttt{\_color}, \texttt{resumen\_metodos} & Guardan CSV, Excel y figuras, y promedian las métricas por método.\\
\texttt{diagnostico\_resultados} & Descompone la exactitud por variable y por estrato.\\
\texttt{aplicar\_imputacion} & Imputa la tabla completa por bloques, agrega marcas de celda imputada y escribe Parquet.\\
\texttt{make\_demo\_df}, \texttt{stage\_demo} & Generan una base sintética para probar el flujo.\\
\end{longtable}}
\subsection{\texttt{imputacion\_dae.py}}
{\small
\begin{longtable}{>{\raggedright\arraybackslash}p{4.6cm}>{\raggedright\arraybackslash}p{11.4cm}}
\toprule Función & Propósito\\ \midrule\endfirsthead
\toprule Función & Propósito\\ \midrule\endhead
\bottomrule\endfoot
\texttt{bandera\_imputables} & Marca qué celdas pueden ocultarse durante el entrenamiento.\\
\texttt{esconder\_lote} & Sortea la tasa, oculta celdas observadas y devuelve entrada y objetivo.\\
\texttt{generador}, \texttt{datos\_validacion}, \texttt{cargar\_val} & Entregan lotes de entrenamiento indefinidos y los datos de validación con ocultamiento fijo.\\
\texttt{crear\_perdida}, \texttt{perdida} & Construyen la pérdida de entropía cruzada y error cuadrático sobre celdas ocultas.\\
\texttt{construir\_dae} & Construye la arquitectura simétrica con cuello de botella.\\
\texttt{entrenar} & Entrena una red con detención temprana y reducción de la tasa de aprendizaje.\\
\texttt{cargar\_params}, \texttt{stage\_tune}, \texttt{stage\_train} & Leen hiperparámetros, ofrecen la búsqueda aleatoria y entrenan las redes de cada semilla.\\
\texttt{graficar\_curvas} & Dibuja las curvas de aprendizaje.\\
\texttt{cargar\_modelos}, \texttt{imputar\_dae} & Cargan los pesos y promedian las salidas del ensamble.\\
\texttt{stage\_evaluate}, \texttt{stage\_apply}, \texttt{stage\_diagnostico} & Evalúan los 15 escenarios, imputan la tabla completa y calculan el diagnóstico.\\
\end{longtable}}
\subsection{\texttt{imputacion\_rf.py}}
{\small
\begin{longtable}{>{\raggedright\arraybackslash}p{4.6cm}>{\raggedright\arraybackslash}p{11.4cm}}
\toprule Función & Propósito\\ \midrule\endfirsthead
\toprule Función & Propósito\\ \midrule\endhead
\bottomrule\endfoot
\texttt{MissForestMixto.\_\_init\_\_} & Guarda metadatos, hiperparámetros y semilla.\\
\texttt{MissForestMixto.\_matriz} & Arma la matriz de predictoras con valores de relleno y valor centinela para los pases.\\
\texttt{MissForestMixto.\_modelo} & Crea un clasificador o un regresor según el tipo de variable.\\
\texttt{MissForestMixto.fit} & Entrena los bosques de las 69 variables imputables, en rondas.\\
\texttt{MissForestMixto.transform} & Imputa un bloque con varias pasadas por los bosques.\\
\texttt{matriz\_entrenamiento} & Toma las primeras $N$ filas y oculta celdas MCAR con tres tasas.\\
\texttt{cargar\_params}, \texttt{stage\_tune}, \texttt{stage\_fit} & Leen hiperparámetros, ofrecen la búsqueda y entrenan el imputador.\\
\texttt{stage\_evaluate}, \texttt{stage\_comparar}, \texttt{stage\_apply}, \texttt{stage\_diagnostico} & Evalúan los escenarios, comparan con la red, imputan la tabla y calculan el diagnóstico.\\
\end{longtable}}
""")

A(r"""\clearpage
\section{Preguntas frecuentes sobre el estudio}\label{ap:preguntas}
\begin{description}[leftmargin=1em,style=nextline]
\item[¿Por qué se ocultan celdas si ya hay no especificados reales?] Porque en los no especificados reales no se conoce el valor verdadero y, por tanto, no puede medirse el error. Ocultar celdas de viviendas completas permite compararlas con su valor original.
\item[¿Por qué los no especificados no se dejan como una categoría más?] Es una decisión legítima en tablas publicadas. En este trabajo se imputan porque el objetivo es evaluar métodos de imputación, y se conserva la marca de celda imputada para que cualquier análisis posterior pueda distinguirlas.
\item[¿Por qué no se imputan los pases?] Porque no son datos faltantes: la pregunta no aplicaba a la vivienda. Imputarlos introduciría valores que no existen.
\item[¿Qué significa que la exactitud sea de 85\,\%?] Que de cada 100 celdas categóricas ocultas, 85 se imputaron con la categoría correcta. La moda global acierta 75, de modo que la red comete 39\,\% menos errores.
\item[¿Por qué no se llegó a 90\,\%?] Porque 65\,\% de las celdas corresponden a variables de moda baja cuya exactitud depende de la información de las demás columnas. Con cien veces más datos la exactitud casi no cambió, y dos técnicas distintas fallan en las mismas variables.
\item[¿El bosque aleatorio es peor que la red?] En este estudio, sí, en todos los tamaños comparados, aunque por poco en variables categóricas (0.6 a 1.2 puntos) y por mucho en numéricas. Los hiperparámetros de ambos no se optimizaron, y otro ajuste podría cambiar la magnitud de la diferencia.
\item[¿La red es más rápida que el bosque?] En entrenamiento con 10 millones de filas y en imputación de escenarios de evaluación, sí. En la imputación de la tabla real no hay una medición comparable, porque la red se midió en otro equipo.
\item[¿Se puede afirmar que el bosque no sirve para decenas de millones de filas?] No. El bosque de 10 millones se entrenó en 4.92 horas en un equipo de 64\,GB. Lo que se mostró es que su costo crece de manera casi lineal con las filas y que no aporta una mejora proporcional.
\item[¿Por qué la red con 100\,000 filas parece peor de lo esperado?] Porque se sobreajustó desde la primera época. Los hiperparámetros no se ajustaron a ese tamaño, y aun así su exactitud (84.0\,\%) supera a la del bosque con 10 millones de filas (83.6\,\%).
\item[¿Por qué los resultados de la corrida previa son casi iguales?] Porque el procedimiento es determinista salvo por la inicialización de las redes. Las pequeñas diferencias provienen de equipos, bibliotecas y muestras de prueba distintas.
\item[¿Se puede confiar en los resultados con 50\,000 filas de prueba?] La corrida previa, con 1\,000\,000 de filas, coincide dentro de una décima de punto. Las diferencias menores que esa magnitud no deben interpretarse.
\item[¿Qué falta por hacer?] Ajustar hiperparámetros por tamaño, medir memoria y tamaño de los modelos, repetir la imputación completa de ambas técnicas en un mismo equipo, evaluar cada semilla por separado y validar con datos reales.
\end{description}
""")

A(r"""\clearpage
\section{Tarjetas de resumen del programa}\label{ap:tarjetas}
Las tarjetas son tablas en formato de imagen que produce el programa al exportar los resultados de cada modelo.
""")
for n, et, txt in PRUEBAS:
    A(f"\\begin{{figure}}[H]\\centering\n\\includegraphics[width=0.95\\linewidth]{{{n}/dae/{et}_tarjeta_resumen.png}}\n\\caption{{Tarjeta de resumen de la red con {txt} filas.}}\n\\end{{figure}}\n")
    if n != 'todo':
        A(f"\\begin{{figure}}[H]\\centering\n\\includegraphics[width=0.95\\linewidth]{{{n}/rf/rf_tarjeta_resumen.png}}\n\\caption{{Tarjeta de resumen del bosque con {txt} filas.}}\n\\end{{figure}}\n")

A(r"""\clearpage
\section{Fórmulas de las métricas tal como las calcula el programa}\label{ap:metricas}
Para cada escenario y método, el programa calcula las métricas siguientes. Sea $\mathcal{M}_j$ el conjunto de celdas ocultas de la variable $j$ y $n_j=|\mathcal{M}_j|$.
\begin{description}[leftmargin=2em,style=nextline]
\item[Exactitud por variable.] $\text{Ex}_j=\frac{1}{n_j}\sum_{i\in\mathcal{M}_j}\mathbf{1}[\hat{y}_{ij}=y_{ij}]$.
\item[Exactitud global (\texttt{acc\_micro}).] Promedio ponderado por el número de celdas: $\sum_j n_j\,\text{Ex}_j\big/\sum_j n_j$, sobre las variables categóricas. Es la exactitud de las tablas de este documento.
\item[Exactitud por celda del diagnóstico.] La misma cantidad calculada sobre todos los escenarios reunidos. Difiere de la anterior solo por el orden del promediado (85.1 frente a 84.9\,\%).
\item[F1 macro de una variable.] Promedio, sobre las categorías presentes de la variable, de $F1_c=2\,P_cR_c/(P_c+R_c)$.
\item[F1 macro global (\texttt{f1\_macro}).] Promedio simple de los F1 macro de las variables categóricas.
\item[Mejora sobre la moda.] Exactitud del método menos exactitud de la moda de entrenamiento sobre las mismas celdas.
\item[$R^2$ de una variable numérica.] $1-\sum(\hat{y}-y)^2/\sum(y-\bar{y})^2$, con $\bar{y}$ la media de los valores ocultos de la variable, en escala estandarizada. El $R^2$ global (\texttt{r2\_medio}) es el promedio de las tres variables numéricas imputables.
\item[Mejora de RMSE respecto de la media.] $1-\text{RMSE}_{método}/\text{RMSE}_{media}$, donde $\text{RMSE}_{media}$ es el error de imputar la media de entrenamiento (cero en escala estandarizada).
\item[Valores exactos.] Proporción de celdas numéricas ocultas cuyo valor imputado, desestandarizado y redondeado, coincide con el verdadero.
\item[Violaciones de reglas.] Proporción de filas con ambos valores presentes en las que no se cumple la regla, tras la imputación y en unidades originales.
\item[Puntos que faltan.] $100\cdot\max(0,\text{meta}-\text{Ex}_j)\cdot w_j$, con $w_j=n_j/\sum_k n_k$.
\item[Estratos.] Las variables se agrupan por la exactitud de la moda en el conjunto de entrenamiento (menor de 70, 70 a 85, 85 a 95 y 95\,\% o más), un criterio anterior al modelo.
\end{description}
""")

A(r"""\clearpage
\section{Instalación del entorno y reproducción}\label{ap:entorno}
\subsection{Versiones utilizadas}
El estudio principal se ejecutó con Python 3.12.10 y las versiones siguientes: NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, TensorFlow 2.21.0, Keras 3.15.1, joblib 1.6.0, Matplotlib 3.11.2, PyArrow 26.0.1, openpyxl 3.1.5 y DuckDB 2.0.1.

\subsection{Creación del entorno}
En un equipo nuevo con Windows, desde una consola de comandos en la carpeta del proyecto:
\begin{enumerate}
\item Instalar Python 3.12 de 64 bits y marcar la opción de agregarlo a la variable de entorno \texttt{PATH}.
\item Crear el entorno: \texttt{python -m venv entorno}.
\item Activarlo: \texttt{entorno\textbackslash Scripts\textbackslash activate}. Cada vez que se abra una consola nueva hay que repetir este paso desde la carpeta del proyecto; el símbolo del sistema debe mostrar el prefijo \texttt{(entorno)}.
\item Instalar las bibliotecas: \texttt{pip install numpy pandas scipy scikit-learn tensorflow duckdb joblib matplotlib pyarrow openpyxl}. Para reproducir los resultados con exactitud conviene fijar las versiones indicadas, por ejemplo \texttt{pip install tensorflow==2.21.0}.
\end{enumerate}

\subsection{Contenido de la carpeta de trabajo}
La carpeta debe contener los tres programas (\texttt{comun.py}, \texttt{imputacion\_dae.py}, \texttt{imputacion\_rf.py}), los dos diccionarios en Excel y la base \texttt{EIC\_2025\_Simulada.duckdb}. Los arreglos, los modelos y los resultados se crean en la subcarpeta \texttt{data}.

\subsection{Secuencia mínima}
La secuencia completa de comandos del estudio consta en el Apéndice~\ref{ap:comandos}. Los pasos mínimos para reproducir la evaluación de la mejor red son \texttt{split}, \texttt{prepare}, la escritura de \texttt{best\_params\_dae.json}, \texttt{train}, \texttt{evaluate} y \texttt{diagnostico}. Para el bosque se agregan la escritura de \texttt{best\_params\_rf.json}, \texttt{fit}, \texttt{evaluate} y \texttt{comparar}.

\subsection{Consideraciones}
\begin{itemize}
\item Antes de repetir la etapa \texttt{apply}, eliminar la carpeta de salida anterior para evitar archivos obsoletos.
\item Los resultados de la red varían en unas décimas de punto entre ejecuciones, por la inicialización y por el orden de operaciones de TensorFlow en CPU; los del bosque, con la misma semilla y las mismas filas, son prácticamente idénticos.
\item Los tiempos dependen del equipo: la preparación de los datos tardó entre 3 y 10 veces más en el equipo de la corrida previa que en el del estudio principal.
\end{itemize}
""")
