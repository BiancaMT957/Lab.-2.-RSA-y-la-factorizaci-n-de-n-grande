"""
=============================================================
  FACTORIZACION: Algoritmo de Fermat vs Reduccion a raiz n
=============================================================
"""

import math
import time
import multiprocessing
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed


# ══════════════════════════════════════════════════════════
#  ALGORITMO 1: Reduccion a Raiz Cuadrada (Trial Division)
#  Complejidad: O(sqrt(n))
# ══════════════════════════════════════════════════════════

def trial_division(n):
    """Version basica: prueba divisores desde 2 hasta sqrt(n)."""
    if n < 2:
        return None
    if n % 2 == 0:
        return (2, n // 2)
    limit = int(math.isqrt(n))
    for d in range(3, limit + 1, 2):
        if n % d == 0:
            return (d, n // d)
    return None


def trial_division_optimized(n):
    """
    Version optimizada: patron 6k +/- 1.
    Todo primo > 3 es de la forma 6k-1 o 6k+1.
    Esto elimina ~66% de candidatos innecesarios.
    Secuencia: 5,7,11,13,17,19,23,25,...
    """
    if n < 2:
        return None
    if n % 2 == 0:
        return (2, n // 2)
    if n % 3 == 0:
        return (3, n // 3)
    d = 5
    step = 2
    limit = int(math.isqrt(n)) + 1
    while d <= limit:
        if n % d == 0:
            return (d, n // d)
        d += step
        step = 6 - step  # alterna 2->4->2->4...
    return None


# ══════════════════════════════════════════════════════════
#  ALGORITMO 2: Algoritmo de Fermat
#  n = a^2 - b^2 = (a+b)(a-b)  =>  p=a+b, q=a-b
#  Complejidad: O((p-q)/2)  -- muy eficiente si p aprox q
# ══════════════════════════════════════════════════════════

def fermat_factorization(n):
    """Version basica del algoritmo de Fermat."""
    if n < 2:
        return None
    if n % 2 == 0:
        return (2, n // 2)
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    while True:
        b2 = a * a - n
        b = math.isqrt(b2)
        if b * b == b2:
            p, q = a + b, a - b
            if q <= 1:
                return None
            return (p, q)
        a += 1


def fermat_optimized(n, max_iter=2_000_000):
    """
    Fermat con actualizacion incremental (programacion dinamica).

    En vez de calcular a^2 - n desde cero cada iteracion:
        b2_nuevo = (a+1)^2 - n = (a^2 - n) + 2a + 1
                 = b2_viejo + 2a + 1

    Cada paso es solo una suma, no una potencia.
    Esto evita la exponenciacion repetida -> speedup notable.
    """
    if n < 2:
        return None
    if n % 2 == 0:
        return (2, n // 2)
    if n % 3 == 0:
        return (3, n // 3)
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    b2 = a * a - n  # acumulador (estado memoizado)
    for _ in range(max_iter):
        b = math.isqrt(b2)
        if b * b == b2:
            p, q = a + b, a - b
            if q <= 1:
                return None
            return (p, q)
        b2 += 2 * a + 1  # actualizacion O(1) por paso
        a += 1
    return None


# ══════════════════════════════════════════════════════════
#  OPTIMIZACION PARALELA: Fermat con ProcessPoolExecutor
# ══════════════════════════════════════════════════════════

def _fermat_worker(args):
    """Worker: busca factores en el rango [a_start, a_end]."""
    n, a_start, a_end = args
    a = a_start
    b2 = a * a - n
    while a <= a_end:
        b = math.isqrt(b2)
        if b * b == b2:
            return (a + b, a - b)
        b2 += 2 * a + 1
        a += 1
    return None


def fermat_parallel(n, chunk_size=100_000, max_workers=None):
    """
    Fermat paralelo: divide el espacio de busqueda en chunks
    y los ejecuta simultaneamente en multiples nucleos.
    """
    if n % 2 == 0:
        return (2, n // 2)
    if max_workers is None:
        max_workers = min(4, multiprocessing.cpu_count())
    a_start = math.isqrt(n)
    if a_start * a_start < n:
        a_start += 1
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = {}
        cursor = a_start
        for _ in range(max_workers * 2):
            a_end = cursor + chunk_size - 1
            f = ex.submit(_fermat_worker, (n, cursor, a_end))
            futures[f] = True
            cursor = a_end + 1
        while futures:
            for f in list(as_completed(list(futures.keys()))):
                result = f.result()
                del futures[f]
                if result is not None and result[1] > 1:
                    ex.shutdown(wait=False, cancel_futures=True)
                    return result
                a_end = cursor + chunk_size - 1
                nf = ex.submit(_fermat_worker, (n, cursor, a_end))
                futures[nf] = True
                cursor = a_end + 1
    return None


# ══════════════════════════════════════════════════════════
#  UTILIDADES
# ══════════════════════════════════════════════════════════

def medir(func, n, reps=3):
    """Retorna (tiempo_min_ms, resultado) de func(n)."""
    mejor = float('inf')
    res = None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = func(n)
        t1 = time.perf_counter()
        dt = t1 - t0
        if dt < mejor:
            mejor = dt
    return mejor * 1000, res


# ══════════════════════════════════════════════════════════
#  DEMO EDUCATIVA PASO A PASO
# ══════════════════════════════════════════════════════════

def demo_paso_a_paso():
    n = 8051  # 83 x 97
    print("\n" + "="*62)
    print("  DEMO PASO A PASO  -  n = 8051 = 83 x 97")
    print("="*62)

    print(f"\n  [Trial Division]  Probamos d = 2, 3, 5, 7,...  hasta sqrt({n}) = {math.isqrt(n)}")
    limit = int(math.isqrt(n))
    for d in range(2, limit + 1):
        if n % d == 0:
            print(f"  d={d:>3}: {n} / {d} = {n//d}  <- FACTOR encontrado!  p={d}, q={n//d}")
            break
        elif d <= 12:
            print(f"  d={d:>3}: {n} mod {d} = {n%d}  (no divide)")
        elif d == 13:
            print(f"  ...  (continua con candidatos 6k+/-1) ...")

    print(f"\n  [Fermat]  Buscamos a, b tal que n = a^2 - b^2")
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    print(f"  a0 = ceil(sqrt({n})) = {a}")
    paso = 0
    while True:
        b2 = a * a - n
        b = math.isqrt(b2)
        paso += 1
        if b * b == b2:
            print(f"  Paso {paso}: a={a}, a^2-n={b2}, b={b}  <- cuadrado perfecto!")
            print(f"  p = a+b = {a}+{b} = {a+b}")
            print(f"  q = a-b = {a}-{b} = {a-b}")
            print(f"  Verificacion: {a+b} x {a-b} = {(a+b)*(a-b)} {'== n OK' if (a+b)*(a-b)==n else '!= n ERROR'}")
            break
        else:
            if paso <= 4:
                print(f"  Paso {paso}: a={a}, a^2-n={b2},  sqrt(b2)={math.sqrt(b2):.3f}  (no cuadrado perfecto)")
        a += 1


# ══════════════════════════════════════════════════════════
#  EXPERIMENTOS
# ══════════════════════════════════════════════════════════

def exp_basico_vs_optimizado():
    pares = [
        (997, 1009),
        (9973, 10007),
        (99991, 100003),
        (999983, 1000003),
        (9999991, 10000019),
    ]
    print("\n" + "="*80)
    print("  EXP 1: Basico vs Optimizado — tiempo en ms")
    print("="*80)
    print(f"  {'n':>18} | {'Trial basico':>12} | {'Trial 6k+-1':>11} | {'Fermat basico':>13} | {'Fermat incr.':>12}")
    print("  " + "-"*74)
    for p, q in pares:
        n = p * q
        t1, _ = medir(trial_division, n)
        t2, _ = medir(trial_division_optimized, n)
        t3, _ = medir(fermat_factorization, n)
        t4, _ = medir(fermat_optimized, n)
        print(f"  {n:>18,} | {t1:>12.4f} | {t2:>11.4f} | {t3:>13.4f} | {t4:>12.4f}")


def exp_cercanos():
    """Factores p aprox q -> ventaja Fermat."""
    pares = [
        (97, 103),
        (997, 1009),
        (9973, 10007),
        (99991, 100003),
        (999983, 1000003),
        (9999991, 10000019),
    ]
    print("\n" + "="*72)
    print("  EXP 2: Factores Cercanos (p aprox q)  ->  Fermat gana")
    print("="*72)
    print(f"  {'Bits':>5} | {'p':>10} | {'q':>10} | {'Trial (ms)':>11} | {'Fermat (ms)':>11} | Mejor")
    print("  " + "-"*66)
    datos = []
    for p, q in pares:
        n = p * q
        bits = n.bit_length()
        t_t, _ = medir(trial_division_optimized, n)
        t_f, _ = medir(fermat_optimized, n)
        mejor = "Fermat" if t_f < t_t else "Trial"
        print(f"  {bits:>5} | {p:>10,} | {q:>10,} | {t_t:>11.4f} | {t_f:>11.4f} | {mejor}")
        datos.append((bits, t_t, t_f))
    return datos


def exp_lejanos():
    """Factores p << q -> ventaja Trial Division."""
    pares = [
        (3,  9973),
        (7,  99991),
        (11, 999983),
        (13, 9999991),
        (17, 99999989),
        (19, 999999937),
    ]
    print("\n" + "="*72)
    print("  EXP 3: Factores Lejanos (p << q)  ->  Trial Division gana")
    print("="*72)
    print(f"  {'Bits':>5} | {'p':>4} | {'q':>12} | {'Trial (ms)':>11} | {'Fermat (ms)':>12} | Mejor")
    print("  " + "-"*64)
    datos = []
    for p, q in pares:
        n = p * q
        bits = n.bit_length()
        t_t, _ = medir(trial_division_optimized, n)
        t_f, _ = medir(lambda x: fermat_optimized(x, max_iter=500_000), n)
        mejor = "Fermat" if t_f < t_t else "Trial"
        print(f"  {bits:>5} | {p:>4} | {q:>12,} | {t_t:>11.4f} | {t_f:>12.4f} | {mejor}")
        datos.append((bits, t_t, t_f))
    return datos


# ══════════════════════════════════════════════════════════
#  GRAFICAS
# ══════════════════════════════════════════════════════════

def generar_graficas(datos_c, datos_l):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Rendimiento: Fermat vs Trial Division (sqrt(n))\nTiempo de ejecucion segun tamano de n",
                 fontsize=13, fontweight='bold')

    configs = [
        (axes[0], datos_c, "Factores Cercanos (p aprox q)", "Fermat aprovecha que a aprox sqrt(n)"),
        (axes[1], datos_l, "Factores Lejanos (p << q)",     "Trial Division halla p rapidamente"),
    ]

    for ax, datos, titulo, subtitulo in configs:
        bits = [d[0] for d in datos]
        t_tr = [d[1] for d in datos]
        t_fe = [d[2] for d in datos]

        ax.plot(bits, t_tr, 'o-', color='#E74C3C', lw=2.5, ms=8,
                label='Trial Division (sqrt n)', zorder=3)
        ax.plot(bits, t_fe, 's-', color='#2980B9', lw=2.5, ms=8,
                label='Fermat Optimizado', zorder=3)

        ax.fill_between(bits, t_tr, t_fe,
                        where=[f < t for f, t in zip(t_fe, t_tr)],
                        alpha=0.15, color='#2980B9', label='Fermat mas rapido')
        ax.fill_between(bits, t_tr, t_fe,
                        where=[t <= f for f, t in zip(t_fe, t_tr)],
                        alpha=0.15, color='#E74C3C', label='Trial mas rapido')

        ax.set_title(f"{titulo}\n{subtitulo}", fontsize=11, fontweight='bold')
        ax.set_xlabel("Tamano de n (bits)", fontsize=11)
        ax.set_ylabel("Tiempo (ms) — escala logaritmica", fontsize=11)
        ax.set_yscale('log')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.35, linestyle='--')

    plt.tight_layout()
    out = "/mnt/user-data/outputs/grafica_rendimiento.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] Grafica guardada: {out}")
    return out


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("""
+============================================================+
|  FACTORIZACION: Fermat vs Reduccion a Raiz Cuadrada       |
+============================================================+
""")
    demo_paso_a_paso()
    exp_basico_vs_optimizado()
    d_c = exp_cercanos()
    d_l = exp_lejanos()
    generar_graficas(d_c, d_l)

    print("""
+============================================================+
|  CONCLUSIONES                                              |
+------------------------------------------------------------+
|  Trial Division:                                           |
|   - Complejidad O(sqrt n)                                  |
|   - Optimo cuando p es pequeno (p << q)                   |
|   - Patron 6k+-1 reduce ~67% de iteraciones               |
|                                                            |
|  Fermat:                                                   |
|   - Complejidad O((p-q)/2), casi O(1) si p aprox q       |
|   - Optimo cuando los dos factores son similares           |
|   - Actualizacion incremental b2 += 2a+1 evita            |
|     recalcular potencias (programacion dinamica)           |
|                                                            |
|  Fermat Paralelo:                                          |
|   - Divide espacio de busqueda entre nucleos              |
|   - Util para n muy grande con factores desconocidos      |
+============================================================+
""")
