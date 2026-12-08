# DiRC manuscript

From this directory, run the two commands below using Python with NumPy and Matplotlib and a full TeX Live installation with PGF, Helvetica, fancyhdr and the algorithms package.

    python3 draw_figures.py
    latexmk -pdf main.tex

The first command renders all six vector figures. The second builds the anonymous ICML 2027 manuscript, including its references and appendix.
