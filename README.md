# CAN KAN?

Estudio de redes de Kolmogórov–Arnold y perceptrones multicapa en regresión. El [preprint](tex/preprint.pdf) compara dos orientaciones de una misma función, mide extrapolación y contrasta las expresiones simbólicas archivadas con sus objetivos conocidos. Los [fuentes LaTeX](tex/preprint.tex), la [bibliografía](tex/referencias.bib) y las [figuras](tex/figures/) están en esta rama.

## Reproducir el preprint

Ejecutar desde la raíz con Python 3.12. El entorno utilizado fue Python 3.12.12 y PyTorch 2.9.1 CPU en Windows.

~~~sh
conda create -n cankan python=3.12 -y
conda activate cankan
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.rotation
python -m src.audit_formulas
python -m src.report_figures
~~~

Las 80 corridas producen [rotation.csv](tex/data/rotation.csv), una fila por semilla, orientación, modelo y optimizador. Se registra RMSE al terminar 80 pasos, tiempo acumulado de optimización y RMSE dentro del disco al agotar un presupuesto de hasta 80 evaluaciones de gradiente. El archivo [formulas.csv](tex/data/formulas.csv) contiene la auditoría de las expresiones históricas. Para regenerar la figura y la tabla principal a partir de los datos incluidos basta ejecutar el último módulo.

Para compilar el PDF con pdfLaTeX y BibTeX:

~~~sh
cd tex
pdflatex preprint
bibtex preprint
pdflatex preprint
pdflatex preprint
~~~

## Experimentos del estudio original

- **Regresión y extracción simbólica.** Desde la raíz, ejecutar `python -m src.run`. Entrena las cinco tareas originales y guarda gráficas y fórmulas en `experiments/`. Las salidas históricas que usa la auditoría residen en [src/experiments](src/experiments/). Esta ruta usa la implementación local derivada de [pykan](https://github.com/KindXiaoming/pykan).
- **MNIST.** `python -m efficient_kan.mnist` descarga los datos y entrena una KAN con AdamW durante diez épocas. El script usa decaimiento exponencial por época. El comparador MLP de la tabla original no está implementado en este script.
- **Material didáctico.** Los [cuadernos](notebooks/) explican splines, aprendizaje simbólico y optimización. El [reporte de curso](reporte_OML.pdf) documenta el trabajo previo.

## Cambios de interpretación

La gráfica histórica de pérdida superponía el RMSE de pykan y el MSE del MLP bajo una etiqueta común de MSE. El script convierte las series antes de graficar. El preprint usa mediciones nuevas y conserva las cinco tareas previas para una auditoría separada de fórmulas. La tabla histórica de MNIST (96,9 % y 97,2 %) y la afirmación de convergencia superlineal carecen de una réplica controlada en esta revisión. El estudio de rotación usa la [implementación matricial](https://github.com/Blealtan/efficient-kan) para ambos presupuestos KAN y comparte el bucle de optimización con los MLP.
