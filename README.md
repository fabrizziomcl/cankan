# CAN KAN?

Estudio de redes de Kolmogórov–Arnold y perceptrones multicapa en regresión. El [preprint](tex/preprint.pdf) amplía el reporte de curso con 60 entrenamientos sobre sus cinco regresiones, 80 entrenamientos bajo rotación de coordenadas y seis entrenamientos pareados en MNIST. Examina extrapolación, fidelidad simbólica y costo de optimización. Los [fuentes LaTeX](tex/preprint.tex), la [bibliografía](tex/referencias.bib) y las [figuras](tex/figures/) están en esta rama.

## Reproducir el preprint

Ejecutar desde la raíz con Python 3.12. El entorno utilizado fue Python 3.12.12 y PyTorch 2.9.1 CPU en Windows.

~~~sh
conda create -n cankan python=3.12 -y
conda activate cankan
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.five_tasks
python -m src.mnist_comparison
python -m src.formula_slices
python -m src.rotation
python -m src.audit_formulas
python -m src.report_figures
~~~

El contraste de cinco tareas genera [five_tasks.csv](tex/data/five_tasks.csv). El de clasificación descarga MNIST en la carpeta local ignorada `data/` y genera [mnist.csv](tex/data/mnist.csv) con exactitud, entropía cruzada y tiempo para cada semilla. La evaluación de cortes genera [cortes.pdf](tex/figures/cortes.pdf) desde las expresiones originales.

Las 80 corridas de rotación producen [rotation.csv](tex/data/rotation.csv), una fila por semilla, orientación, modelo y optimizador. Se registra RMSE al terminar 80 pasos, tiempo acumulado de optimización y RMSE dentro del disco al agotar un presupuesto de hasta 80 evaluaciones de gradiente. El archivo [formulas.csv](tex/data/formulas.csv) contiene la auditoría de las expresiones históricas. Para regenerar la figura y la tabla principal a partir de los datos incluidos basta ejecutar el último módulo.

El manuscrito adapta el fuente de la [plantilla oficial de conferencias IEEE](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn). En `tex/` se incluyen las distribuciones sin modificar de IEEEtran.cls 1.8b e IEEEtran.bst 1.14. El archivo principal incluye los capítulos de regresión, rotación y clasificación. Para compilar con pdfLaTeX y BibTeX:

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

La gráfica histórica de pérdida superponía el RMSE de pykan y el MSE del MLP bajo una etiqueta común de MSE. El script convierte las series antes de graficar. El preprint distingue las nuevas comparaciones numéricas de la auditoría de fórmulas archivadas. En MNIST, la tabla histórica (96,9 % y 97,2 %) corresponde a diez épocas. La nueva evaluación emplea 5000 ejemplos, tres épocas, presupuestos cercanos a 63 600 parámetros y las mismas permutaciones por semilla. El estudio de rotación usa la [implementación matricial](https://github.com/Blealtan/efficient-kan) para ambos presupuestos KAN y comparte el bucle de optimización con los MLP.
