"""Figuras del informe, con tamaño y fuentes pensados para el ancho de una página.

Las figuras de resultados/figuras/ (generadas en Colab y por analisis.py) miden 15-17
pulgadas de ancho: al escalarlas al ancho de página (16,4 cm) la fuente queda en ~5 pt.
Este script las rehace a tamaño real (6,4 pulgadas de ancho, fuente de 8-9 pt) y las
guarda en informe/figuras/.

- tiempos, tiempo_vs_iteraciones: se construyen con los CSV de resultados/datos/.
- fractales, histograma_iteraciones, divergencia (W = 1024): se recalculan con la
  referencia NumPy. En el notebook se calcularon con el RawKernel; ambas versiones
  difieren en menos del 0,01 % de los pixeles en root_idx y en ~0,1 % en count, así que
  las figuras son visualmente iguales. Las estadísticas del informe (tablas) siguen
  siendo las del RawKernel en Colab.

Uso (desde la raíz del repo):  .venv/bin/python scripts/figuras_informe.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from benchmark_cpu import REGIONS, grid, newton_numpy

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.path.join(RAIZ, "resultados", "datos")
SALIDA = os.path.join(RAIZ, "informe", "figuras")

ANCHO = 6.4  # pulgadas, igual al \textwidth del informe
REGIONES = list(REGIONS)
TITULOS = {"clasica": "Clásica", "frontera_central": "Frontera central",
           "frontera_lateral": "Frontera lateral"}
Ws = [1024, 2048, 4096, 8192]

# Paleta categórica validada (dataviz/validate_palette.js): versiones en los slots 1-5,
# regiones en los slots 6-8 para no repetir colores entre figuras.
VERSIONES = {
    "CuPy vectorizado (GPU)": dict(color="#257de0", marker="o", ls="-"),
    "CuPy RawKernel (GPU)": dict(color="#f47230", marker="s", ls="-"),
    "JAX (GPU)": dict(color="#00b894", marker="^", ls="-"),
    "NumPy (CPU propio)": dict(color="#f2a600", marker="D", ls="--"),
    "JAX (CPU propio)": dict(color="#ee7fac", marker="v", ls="--"),
}
COLOR_REGION = {"clasica": "#008a17", "frontera_central": "#6a4ce2",
                "frontera_lateral": "#ec4647"}
MARCA_REGION = {"clasica": "o", "frontera_central": "s", "frontera_lateral": "^"}
# Rampa secuencial ordinal (azul, pasos 250-700) para los cuatro valores de W
COLOR_W = {1024: "#84b9f3", 2048: "#338ced", 4096: "#1b64be", 8192: "#0e3d7e"}
AZUL = LinearSegmentedColormap.from_list(
    "azul", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
NARANJO = LinearSegmentedColormap.from_list(
    "naranjo", ["#fff7f2", "#fdd9c4", "#f9a678", "#f47230", "#c2501a", "#7a2a05"])
GRIS = "#666666"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": GRIS, "axes.linewidth": 0.6,
    "xtick.color": GRIS, "ytick.color": GRIS, "xtick.labelcolor": "#191919",
    "ytick.labelcolor": "#191919",
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
    "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "legend.frameon": False, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def guardar(fig, nombre):
    fig.savefig(os.path.join(SALIDA, nombre + ".pdf"))
    fig.savefig(os.path.join(SALIDA, nombre + ".png"), dpi=200)
    plt.close(fig)
    print("  ", nombre)


def num(v, dec=1):
    """Número con coma decimal y signo menos tipográfico."""
    return f"{v:.{dec}f}".replace(".", ",").replace("-", "\u2212")


_COMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "\u2212"))


def coma(*axs, x=True, y=True):
    """Coma decimal en los ejes lineales (los logarítmicos usan potencias de 10)."""
    for ax in axs:
        if x and ax.get_xscale() == "linear":
            ax.xaxis.set_major_formatter(_COMA)
        if y and ax.get_yscale() == "linear":
            ax.yaxis.set_major_formatter(_COMA)


def eje_W(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ws, [str(w) for w in Ws])
    ax.minorticks_off()
    ax.grid(True, which="major")


def imagen(root_idx, count):
    # Misma coloración que graficar() del template
    colors = np.array([[1.0, 0.2, 0.2], [0.2, 1.0, 0.2], [0.2, 0.2, 1.0]])
    shade = 1 - 0.85 * np.clip(count / 30, 0, 1)
    img = np.zeros(root_idx.shape + (3,))
    for i, color in enumerate(colors):
        mask = root_idx == i
        img[mask] = color * shade[mask, None]
    return img


# --------------------------------------------------------------------- tiempos
def fig_tiempos():
    gpu = pd.read_csv(os.path.join(DATOS, "tiempos_gpu.csv"))
    cpu = pd.read_csv(os.path.join(DATOS, "tiempos_cpu.csv"))
    gpu = gpu[gpu.version != "NumPy (CPU Colab)"].copy()
    gpu["version"] += " (GPU)"
    cpu["version"] += " (CPU propio)"
    todos = pd.concat([gpu, cpu], ignore_index=True)

    fig, axs = plt.subplots(2, 3, figsize=(ANCHO, 4.9), sharex=True, sharey="row",
                            constrained_layout=True)
    for j, region in enumerate(REGIONES):
        for version, e in VERSIONES.items():
            d = todos[(todos.region == region) & (todos.version == version)].sort_values("W")
            axs[0, j].errorbar(d.W, d.t_mediana, yerr=[d.t_mediana - d.t_min, d.t_max - d.t_mediana],
                               color=e["color"], marker=e["marker"], ls=e["ls"], capsize=2,
                               elinewidth=0.8, label=version)
            axs[1, j].plot(d.W, d.t_mediana / d.W**2 * 1e9, color=e["color"],
                           marker=e["marker"], ls=e["ls"])
        axs[0, j].set_title(TITULOS[region])
        axs[1, j].set_xlabel("$W$ (grid de $W \\times W$ pixeles)")
        for i in range(2):
            eje_W(axs[i, j])
            axs[i, j].set_yscale("log")
    axs[0, 0].set_ylabel("Tiempo [s]")
    axs[1, 0].set_ylabel("Tiempo por pixel [ns]")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, columnspacing=1.5)
    guardar(fig, "tiempos")


# ----------------------------------------------------- tiempo vs iteraciones (e)
def fig_tiempo_vs_iteraciones():
    it = pd.read_csv(os.path.join(DATOS, "iteraciones_jax.csv")).set_index(["region", "W"])
    st = pd.read_csv(os.path.join(DATOS, "estadisticas_iteraciones.csv")).set_index(["region", "W"])

    fig, axs = plt.subplots(1, 2, figsize=(ANCHO, 2.7), constrained_layout=True)
    paneles = [("t_rawkernel_gpu_s", "CuPy RawKernel (GPU)"), ("t_jax_gpu_s", "JAX (GPU)")]
    for ax, (col, titulo) in zip(axs, paneles):
        for W in Ws:
            x = np.array([st.loc[(r, W), "iter_media"] for r in REGIONES])
            y = np.array([it.loc[(r, W), col] / W**2 * 1e9 for r in REGIONES])
            orden = np.argsort(x)
            ax.plot(x[orden], y[orden], color=COLOR_W[W], lw=1.2, zorder=1)
            for r, xi, yi in zip(REGIONES, x, y):
                ax.scatter(xi, yi, color=COLOR_W[W], marker=MARCA_REGION[r], s=28,
                           edgecolors="white", linewidths=0.6, zorder=2)
        ax.set_title(titulo)
        ax.set_xlabel("Iteraciones medias por pixel")
        ax.set_ylabel("Tiempo por pixel [ns]")
        ax.grid(True)
        coma(ax)
    axs[0].set_ylim(0.2, 0.45)
    axs[1].set_ylim(7.5, 10.5)
    h = [Line2D([], [], color=COLOR_W[w], lw=1.2, marker="o", ms=4, label=f"$W={w}$") for w in Ws]
    h += [Line2D([], [], color=GRIS, ls="", marker=MARCA_REGION[r], ms=4.5, label=TITULOS[r])
          for r in REGIONES]
    fig.legend(handles=h, loc="outside right center")
    guardar(fig, "tiempo_vs_iteraciones")


# ------------------------------------------------ figuras con W = 1024 (NumPy)
def figs_W1024():
    res = {}
    for region in REGIONES:
        res[region] = newton_numpy(grid(region, 1024))
        print(f"   {region}: count medio {res[region][1].mean():.2f}, "
              f"mín {res[region][1].min()}, máx {res[region][1].max()}")

    # Imágenes del fractal
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 2.45), constrained_layout=True)
    for ax, region in zip(axs, REGIONES):
        r, c = res[region]
        ax.imshow(imagen(r, c), origin="lower", extent=REGIONS[region], interpolation="nearest")
        ax.set_title(TITULOS[region])
        ax.set_xlabel("Re($z_0$)")
        coma(ax)
    axs[0].set_ylabel("Im($z_0$)")
    guardar(fig, "fractales_W1024")

    # Histograma de iteraciones
    fig, ax = plt.subplots(figsize=(ANCHO, 2.3), constrained_layout=True)
    bins = np.arange(0, 66) - 0.5
    for region in REGIONES:
        c = res[region][1].ravel()
        ax.hist(c, bins=bins, histtype="step", lw=1.4, density=True,
                color=COLOR_REGION[region],
                label=f"{TITULOS[region]} (media {num(c.mean())}; mín. {c.min()})")
    ax.set_yscale("log")
    ax.set_xlim(0, 64)
    ax.set_xlabel("Iteraciones por pixel (count)")
    ax.set_ylabel("Fracción de pixeles")
    ax.grid(True)
    coma(ax)
    ax.legend(loc="upper right")
    guardar(fig, "histograma_iteraciones")

    # Mapas de iteraciones y de iteraciones perdidas por warp
    fig, axs = plt.subplots(2, 3, figsize=(ANCHO, 4.55), constrained_layout=True)
    for j, region in enumerate(REGIONES):
        c = res[region][1]
        im0 = axs[0, j].imshow(c, origin="lower", extent=REGIONS[region], cmap=AZUL,
                               vmin=0, vmax=30, interpolation="nearest")
        # newton_rawkernel: bloques 1D de 256 threads sobre la grid aplanada por filas,
        # así que un warp son 32 pixeles consecutivos de una fila.
        warps = c.reshape(c.shape[0], -1, 32).astype(float)
        perdidas = warps.max(axis=2) - warps.mean(axis=2)
        im1 = axs[1, j].imshow(perdidas, origin="lower", extent=REGIONS[region], cmap=NARANJO,
                               vmin=0, vmax=12, aspect="auto", interpolation="nearest")
        axs[0, j].set_title(TITULOS[region])
        axs[1, j].set_xlabel("Re($z_0$)")
        coma(axs[0, j], axs[1, j])
    axs[0, 0].set_ylabel("Im($z_0$)")
    axs[1, 0].set_ylabel("Im($z_0$)")
    cb = fig.colorbar(im0, ax=axs[0, :], shrink=0.9, pad=0.015, extend="max")
    cb.set_label("Iteraciones por pixel")
    cb = fig.colorbar(im1, ax=axs[1, :], shrink=0.9, pad=0.015, extend="max")
    cb.set_label("Máx. \u2212 media del warp")
    guardar(fig, "divergencia_W1024")


def main():
    os.makedirs(SALIDA, exist_ok=True)
    print("Figuras en", SALIDA)
    fig_tiempos()
    fig_tiempo_vs_iteraciones()
    figs_W1024()


if __name__ == "__main__":
    main()
