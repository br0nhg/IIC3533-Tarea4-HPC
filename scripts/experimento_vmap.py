"""Pregunta (e): qué hace jax.vmap con un jax.lax.while_loop (verificación en CPU).

1. Muestra el StableHLO de jit(vmap(vmap(pixel))): un único `stablehlo.while` cuya
   condición reduce con `or` sobre toda la grid y cuyo cuerpo termina en `select`.
2. Experimento de control: una grid de W x W en que todos los pixeles convergen en
   pocas iteraciones, contra la misma grid con UN pixel lento. Si el loop vectorizado
   itera hasta el máximo global, el tiempo debe crecer como max(count) aunque el resto
   de los count no cambie.

El lowering no depende del backend, así que basta con JAX en CPU.
Guarda resultados/datos/experimento_vmap.csv.

Uso (desde la raíz del repo):  .venv/bin/python scripts/experimento_vmap.py
"""
import os
import platform
import time

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

from benchmark_cpu import grid, newton_jax, pixel

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = 1024
REPS = 7


def mediana_tiempo(z):
    zj = jnp.asarray(z)
    jax.block_until_ready(newton_jax(zj))  # warm-up (incluye compilación)
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        jax.block_until_ready(newton_jax(zj))
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    print(f"JAX {jax.__version__}, dispositivos {jax.devices()}, {platform.processor() or platform.machine()}")

    # 1. Lowering
    texto = jax.jit(jax.vmap(jax.vmap(pixel))).lower(jnp.asarray(grid("clasica", 64))).as_text()
    print("\nLíneas relevantes del StableHLO (grid de 64 x 64):")
    for linea in texto.splitlines():
        if any(k in linea for k in ("stablehlo.while", "applies stablehlo.or across dimensions = [0, 1]",
                                    "stablehlo.select %3", "} do {", "cond {")):
            print("  ", linea.strip()[:150])

    # 2. Grid "fácil" (cerca de la raíz 1) y la misma grid con un pixel lento
    x = np.linspace(0.95, 1.05, W, dtype=np.float32)
    y = np.linspace(-0.05, 0.05, W, dtype=np.float32)
    facil = (x[None, :] + 1j * y[:, None]).astype(np.complex64)
    z_clasica = grid("clasica", W)
    _, c = newton_jax(jnp.asarray(z_clasica))
    c = np.asarray(c)
    z_lento = z_clasica[np.unravel_index(c.argmax(), c.shape)]
    dificil = facil.copy()
    dificil[0, 0] = z_lento

    _, c_facil = newton_jax(jnp.asarray(facil))
    _, c_dificil = newton_jax(jnp.asarray(dificil))
    c_facil, c_dificil = np.asarray(c_facil), np.asarray(c_dificil)
    iguales = np.array_equal(c_facil.ravel()[1:], c_dificil.ravel()[1:])
    filas = [
        dict(caso="todos rapidos", max_count=int(c_facil.max()), media_count=float(c_facil.mean()),
             t_mediana_s=mediana_tiempo(facil)),
        dict(caso="un pixel lento", max_count=int(c_dificil.max()), media_count=float(c_dificil.mean()),
             t_mediana_s=mediana_tiempo(dificil)),
    ]
    df = pd.DataFrame(filas)
    df["W"] = W
    df["z_pixel_lento"] = str(z_lento)
    df["jax"] = jax.__version__
    df["cpu"] = platform.processor() or platform.machine()
    print(f"\nPixel lento: z0 = {z_lento}")
    print(df[["caso", "max_count", "media_count", "t_mediana_s"]].to_string(index=False))
    print(f"Razón de tiempos: {filas[1]['t_mediana_s'] / filas[0]['t_mediana_s']:.1f}  "
          f"razón de máximos: {filas[1]['max_count'] / filas[0]['max_count']:.1f}")
    print(f"¿Los count de los demás {W * W - 1} pixeles son iguales en ambos casos? {iguales}")
    ruta = os.path.join(RAIZ, "resultados", "datos", "experimento_vmap.csv")
    df.to_csv(ruta, index=False)
    print("Resultados en", ruta)


if __name__ == "__main__":
    main()
