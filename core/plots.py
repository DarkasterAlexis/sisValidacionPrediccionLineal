import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['figure.dpi'] = 100

def grafico_dispersion_fig(df, y_col, x_cols, savepath=None):
    """
    Genera figura de dispersograma Observados vs Predichos.
    Devuelve matplotlib.Figure (no muestra la ventana).
    """
    # Para dispersograma, usamos predichos del modelo OLS simple con todas X
    import statsmodels.api as sm
    y = df[y_col].astype(float)
    X = df[x_cols].astype(float)
    Xc = sm.add_constant(X)
    model = sm.OLS(y, Xc).fit()
    fitted = model.fittedvalues

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.scatter(fitted, y, alpha=0.7)
    mn, mx = min(y.min(), fitted.min()), max(y.max(), fitted.max())
    ax.plot([mn, mx], [mn, mx], linestyle='--', linewidth=1)
    ax.set_xlabel('Valores predichos')
    ax.set_ylabel('Valores observados')
    ax.set_title('Dispersograma')
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath)
    return fig

def histograma_errores_fig(residuos, bins=18, savepath=None):
    """Genera figura del histograma de residuos con curva normal superpuesta."""
    import scipy.stats as stats
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.hist(residuos, bins=bins, density=True, alpha=0.7, edgecolor="black")
    mu, sigma = residuos.mean(), residuos.std(ddof=0)
    xs = np.linspace(residuos.min(), residuos.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, mu, sigma), linewidth=1)
    ax.set_title('Histograma de residuos (u^)')
    ax.set_xlabel('Residuos')
    ax.set_ylabel('Densidad')
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath)
    return fig
