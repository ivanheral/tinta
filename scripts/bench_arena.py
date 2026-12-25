#!/usr/bin/env python3
"""Mide tinta contra los monstruos de pdf-arena y compara con la ronda publicada.

Uso:
    python scripts/bench_arena.py [fichero-tinta] [--lado 1000] [--limite 300]
                                  [--semilla 860008013] [--pdf-arena DIR]
                                  [--todos] [--referencias] [--puerta] [--sin-docs]

Sesiones:
    (por defecto) los 6 monstruos baratos en portada + babel zoom, comparables
    con la tabla histórica de docs/BENCH.md.
    --todos  los 12 monstruos en portada + infinito aleatoria/honda + babel zoom
    (el conjunto completo de sesiones de la arena).

Medición por prueba: tiempo de proceso (wall), tiempo de cada paso JSON, RSS
máximo y CPU (psutil si está disponible; en POSIX, wait4 exacto), y error
medio/máximo (MAE) contra out/medidas/referencia_*.ppm cuando existen
(--referencias los genera con pdf-arena/medir/referencia.py; requiere un
Python con numpy, se autodetecta entre sys.executable y `py -3.x`).

Puerta anti-regresión (--puerta): compara contra docs/bench_last.json (se
escribe en cada ejecución) y falla si algún test empeora de estado o se
retarda más de un 15%. La tabla markdown se actualiza entre los marcadores
BENCH:AUTO de docs/BENCH.md.

Requiere el arnés pdf-arena clonado (por defecto, ../pdf-arena). Los PDFs se
generan con la semilla dada (mismos PDFs que la ronda publicada).
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time

# Mismo orden y páginas que medir/arena.py de pdf-arena.
PDFS = ["fractal", "gigapixel", "abismo", "malla", "infinito", "babel",
        "oraculo", "firmamento", "enigma", "guiones", "ovillo", "cebolla",
        "pergamino", "helipuerto"]
BARATOS = ["fractal", "babel", "oraculo", "firmamento", "guiones", "ovillo", "helipuerto"]
REFERENCIA = ["mupdf", "ghostscript", "pdfium", "poppler", "pdfjs", "sumatrapdf"]
# Páginas fijas de las sesiones extra (idénticas a arena.py).
PAGINA_ALEATORIA = random.Random("pdf-arena").randrange(2, 1_000_000)
PAGINA_HONDA = 999_999
# Metas de la misión (tiempo s, RSS MB) por sesión; None = sin meta de RAM.
METAS = {
    ("fractal", "portada"): (0.02, 40), ("gigapixel", "portada"): (1.2, 150),
    ("abismo", "portada"): (0.30, 200), ("malla", "portada"): (0.20, 150),
    ("infinito", "portada"): (0.01, 90), ("infinito", "aleatoria"): (0.10, 90),
    ("infinito", "honda"): (0.10, 90), ("babel", "portada"): (0.005, 20),
    ("babel", "zoom"): (0.01, 20), ("oraculo", "portada"): (0.04, 30),
    ("firmamento", "portada"): (0.20, None), ("enigma", "portada"): (5.0, None),
    ("guiones", "portada"): (0.005, None), ("ovillo", "portada"): (0.20, None),
    ("cebolla", "portada"): (1.5, 100), ("pergamino", "portada"): (0.50, None),
    ("helipuerto", "portada"): (0.10, None),
}
ESTADO_RANGO = {"ok": 0, "error": 1, "limite": 2}
DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "BENCH.md")
LAST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "bench_last.json")
AUTO_INI = "<!-- BENCH:AUTO:INICIO -->"
AUTO_FIN = "<!-- BENCH:AUTO:FIN -->"


def sesiones(todos: bool):
    s = [(m, "portada", [1]) for m in (PDFS if todos else BARATOS)]
    if todos:
        s += [("infinito", "aleatoria", [PAGINA_ALEATORIA]),
              ("infinito", "honda", [PAGINA_HONDA]), ("babel", "zoom", [2])]
    return s


def python_numpy():
    """Primer intérprete capable de `import numpy` (generar.py y referencia.py lo usan)."""
    cands = [[sys.executable]]
    if os.name == "nt":
        cands += [["py", "-3.12"], ["py", "-3.14"], ["py", "-3.13"], ["py", "-3.11"]]
    else:
        cands += [["python3"], ["python"]]
    for cmd in cands:
        try:
            if subprocess.run(cmd + ["-c", "import numpy"], capture_output=True).returncode == 0:
                return cmd
        except OSError:
            continue
    return None


def generar(pdf_arena: str, semilla: int, monstruos, py_np):
    out = os.path.join(pdf_arena, "out")
    os.makedirs(out, exist_ok=True)
    for m in monstruos:
        pdf = os.path.join(out, f"singularidad_{m}.pdf")
        if os.path.exists(pdf):
            continue
        print(f"generando {m} (semilla {semilla})...", flush=True)
        subprocess.run(py_np + [os.path.join(pdf_arena, "generar.py"), m,
                                "--semilla", str(semilla), "--out", out],
                       check=True, stdout=subprocess.DEVNULL)
    return out


def leer_pasos(stdout: str):
    pasos = []
    for linea in stdout.splitlines():
        try:
            pasos.append(json.loads(linea))
        except json.JSONDecodeError:
            pass
    return [p for p in pasos if p.get("paso") != "motor"]


def medir_uno(bin_tinta: str, fichero: str, prefijo: str, pags, lado: int, limite: int):
    """Una sesión de arena: proceso nuevo, wall + pasos JSON + RSS/CPU si se puede."""
    cmd = [bin_tinta, "--arena", fichero, str(lado), prefijo, *map(str, pags)]
    try:
        import psutil
    except ImportError:
        psutil = None
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rss_max, cpu = 0, None
    ps = psutil.Process(proc.pid) if psutil else None
    stop = threading.Event()

    def sondear():
        nonlocal rss_max, cpu
        while not stop.is_set():
            try:
                rss_max = max(rss_max, ps.memory_info().rss)
                ct = ps.cpu_times()
                cpu = ct.user + ct.system
            except psutil.NoSuchProcess:
                return
            stop.wait(0.05)

    th = threading.Thread(target=sondear, daemon=True) if ps else None
    if th:
        th.start()
    try:
        stdout, _ = proc.communicate(timeout=limite)
        codigo = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, _ = proc.communicate()
        codigo = None
    stop.set()
    if th:
        th.join(timeout=1)
    real = time.perf_counter() - t0
    if codigo is None:
        estado_sesion = "limite"
    else:
        estado_sesion = "ok" if codigo == 0 else "error"
    return {"estado": estado_sesion, "codigo": codigo, "real": round(real, 3),
            "rss": rss_max, "cpu": round(cpu, 3) if cpu else None,
            "pasos": leer_pasos(stdout or "")}


def tiempo_paso(r):
    """Tiempo del paso 'pagina' medido por tinta (el que reporta la arena).
    Un paso de error no lleva 's' (tinta emite {"paso":"pagina","error":...}),
    así que se lee con .get para no reventar al formatear."""
    p = next((p for p in r["pasos"] if p["paso"] == "pagina"), None)
    return p.get("s") if p else None


def python_ppm(ruta: str):
    """Lee un PPM P6 sin dependencias: devuelve (w, h, datos bytes)."""
    with open(ruta, "rb") as f:
        if f.readline().strip() != b"P6":
            return None
        toks = []
        while len(toks) < 3:
            linea = f.readline()
            if linea.startswith(b"#"):
                continue
            toks += linea.split()
        w, h, maxima = int(toks[0]), int(toks[1]), int(toks[2])
        if maxima != 255:
            return None
        return w, h, f.read(w * h * 3)


def mae_ref(ruta_ppm: str, ruta_ref: str):
    """Error medio y máximo (0-255) entre dos PPM del mismo tamaño."""
    a, b = python_ppm(ruta_ppm), python_ppm(ruta_ref)
    if a is None or b is None or a[:2] != b[:2]:
        return None
    da, db = a[2], b[2]
    n = len(da)
    tot = mx = 0
    for x, y in zip(da, db):
        d = x - y if x > y else y - x
        tot += d
        if d > mx:
            mx = d
    return round(tot / n, 3), mx


def referencia(pdf_arena: str, monstruos, py_np):
    """Genera out/medidas/referencia_*.ppm con el numpy puro de la arena."""
    script = os.path.join(pdf_arena, "medir", "referencia.py")
    subprocess.run(py_np + [script] + list(monstruos), check=True,
                   cwd=pdf_arena, stdout=subprocess.DEVNULL)


def published(pdf_arena: str):
    """Última medición de cada lector de referencia en la ronda publicada."""
    ref = {}
    ruta = os.path.join(pdf_arena, "medir", "resultados.jsonl")
    if not os.path.exists(ruta):
        return ref
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            r = json.loads(linea)
            if r["sesion"] == "portada":
                ref.setdefault(r["lector"], {})[r["pdf"]] = r
    return {l: {m: ref[l][m] for m in PDFS if m in ref.get(l, {})}
            for l in REFERENCIA if l in ref}


def celda_pub(r):
    if r is None:
        return "-"
    if r["estado"] == "limite":
        return "TIMEOUT"
    if r["estado"] != "ok":
        return r["estado"].upper()
    p = next((p for p in r.get("pasos", []) if p["paso"] == "pagina"), None)
    return f"{p['s']:.2f}s" if p else "?"


def clave(pdf, sesion, pags):
    return f"{pdf}/{sesion}/{','.join(map(str, pags))}"


def puerta(anterior, nuevos):
    """Compara contra la última medición guardada; devuelve lista de fallos."""
    fallos = []
    for k, r in nuevos.items():
        old = (anterior or {}).get("resultados", {}).get(k)
        if old is None:
            continue
        if ESTADO_RANGO.get(r["estado"], 9) > ESTADO_RANGO.get(old["estado"], 9):
            fallos.append(f"{k}: estado {old['estado']} -> {r['estado']}")
        elif r["estado"] == "ok" == old["estado"]:
            t_new = tiempo_paso(r) or r["real"]
            t_old = old.get("step_s") or old["real"]
            if t_old > 0 and t_new > t_old * 1.15 + 0.02:
                fallos.append(
                    f"{k}: {t_old:.3f}s -> {t_new:.3f}s (+{100*(t_new/t_old-1):.0f}%)"
                )
    return fallos


def fila_md(pdf, sesion, pags, r, mae):
    t = tiempo_paso(r) or r["real"]
    meta = METAS.get((pdf, sesion))
    objetivo = ""
    if meta:
        ts, rss = meta
        ok_t = t <= ts
        ok_r = r["rss"] == 0 or rss is None or r["rss"] <= rss * 1024 * 1024
        objetivo = ("✓" if ok_t else "✗") + ("" if rss is None else (" " + ("✓" if ok_r else "✗")))
    pgs = ",".join(map(str, pags))
    rss_mb = f"{r['rss']/1024/1024:.0f}" if r["rss"] else "-"
    cpu = f"{r['cpu']:.2f}" if r["cpu"] else "-"
    mae_s = f"{mae[0]} (max {mae[1]})" if mae else "-"
    est = {"ok": "OK", "error": "ERROR", "limite": "TIMEOUT"}[r["estado"]]
    return (f"| {pdf} | {sesion} | {pgs} | {est} | {t:.3f} s | {rss_mb} MB | "
            f"{cpu} s | {mae_s} | {objetivo} |")


def escribir_docs(filas,lado,limite,semilla):
    tabla = ["| monstruo | sesión | páginas | estado | tinta | RSS | CPU | MAE vs ref | meta |",
             "|---|---|---|---|---|---|---|---|---|"] + filas
    bloque = "\n".join([AUTO_INI, ""] + tabla + ["", AUTO_FIN])
    texto = ""
    if os.path.exists(DOCS):
        with open(DOCS, encoding="utf-8") as f:
            texto = f.read()
    if AUTO_INI in texto and AUTO_FIN in texto:
        ini, fin = texto.index(AUTO_INI), texto.index(AUTO_FIN) + len(AUTO_FIN)
        texto = texto[:ini] + bloque + texto[fin:]
    else:
        texto += ("\n\n## Resultados automáticos (bench_arena.py)\n\n" + bloque +
                  f"\n\nlado {lado} px, límite {limite} s, semilla {semilla}.\n")
    os.makedirs(os.path.dirname(DOCS), exist_ok=True)
    with open(DOCS, "w", encoding="utf-8", newline="\n") as f:
        f.write(texto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_tinta", nargs="?", default=os.path.join("target", "release", "tinta"))
    ap.add_argument("--lado", type=int, default=1000)
    ap.add_argument("--limite", type=int, default=300)
    ap.add_argument("--semilla", type=int, default=860008013)
    ap.add_argument("--pdf-arena", default=os.path.join("..", "pdf-arena"))
    ap.add_argument("--todos", action="store_true", help="los 12 monstruos + sesiones extra")
    ap.add_argument("--referencias", action="store_true", help="genera y compara contra referencia.py")
    ap.add_argument("--puerta", action="store_true", help="falla si hay regresión vs docs/bench_last.json")
    ap.add_argument("--sin-docs", action="store_true", help="no toca docs/BENCH.md ni bench_last.json")
    args = ap.parse_args()

    if os.name == "nt" and not args.bin_tinta.endswith(".exe"):
        args.bin_tinta += ".exe"
    if not os.path.exists(args.bin_tinta):
        sys.exit(f"no existe el binario: {args.bin_tinta}")

    ses = sesiones(args.todos)
    monstruos = sorted({m for m, _, _ in ses})
    py_np = python_numpy()
    if py_np is None:
        sys.exit("se necesita un Python con numpy para generar los monstruos (pip install numpy)")
    out = generar(args.pdf_arena, args.semilla, monstruos, py_np)

    if args.referencias:
        print("generando referencias numpy...", flush=True)
        referencia(args.pdf_arena, monstruos, py_np)

    prefijos = os.path.join(out, "medidas")
    os.makedirs(prefijos, exist_ok=True)
    nuevos, filas, propios = {}, [], {}
    for pdf, sesion, pags in ses:
        fichero = os.path.join(out, f"singularidad_{pdf}.pdf")
        prefijo = os.path.join(prefijos, f"tinta_{pdf}")
        r = medir_uno(args.bin_tinta, fichero, prefijo, pags, args.lado, args.limite)
        k = clave(pdf, sesion, pags)
        nuevos[k] = r
        if sesion == "portada":
            propios[pdf] = r
        mae = None
        ref_ppm = os.path.join(prefijos, f"referencia_{pdf}_p{pags[0]}.ppm")
        propio_ppm = os.path.join(prefijos, f"tinta_{pdf}_p{pags[0]}.ppm")
        if os.path.exists(ref_ppm) and os.path.exists(propio_ppm):
            mae = mae_ref(propio_ppm, ref_ppm)
        tag = f"{pdf} ({sesion})"
        extra = ""
        if mae:
            extra = f"  MAE {mae[0]} max {mae[1]}"
        elif args.referencias and os.path.exists(propio_ppm):
            extra = "  (ref ausente o tamaño distinto)"
        rss_mb = r["rss"] / 1024 / 1024 if r["rss"] else 0
        print(f"tinta  {tag:22} {r['estado']:8} {r['real']:8.2f}s"
              + (f"  RSS {rss_mb:.0f} MB" if r["rss"] else "")
              + (f"  CPU {r['cpu']:.2f}s" if r["cpu"] else "") + extra, flush=True)
        filas.append(fila_md(pdf, sesion, pags, r, mae))

    # Tabla comparativa contra la ronda publicada (solo portadas).
    pub = published(args.pdf_arena)
    print(f"\n{'':12}" + "".join(f"{m:>12}" for m in PDFS if not args.todos or m in monstruos))
    for l in ("tinta", *REFERENCIA):
        fila = propios if l == "tinta" else pub.get(l, {})
        if not fila and l != "tinta":
            continue
        print(f"{l:12}" + "".join(f"{celda_pub(fila.get(m)):>12}" for m in PDFS
                                  if not args.todos or m in monstruos))

    if not args.sin_docs:
        escribir_docs(filas, args.lado, args.limite, args.semilla)
        anterior = None
        if os.path.exists(LAST):
            try:
                with open(LAST, encoding="utf-8") as f:
                    anterior = json.load(f)
            except (json.JSONDecodeError, OSError):
                anterior = None
        if args.puerta:
            fallos = puerta(anterior, nuevos)
            if fallos:
                print("\nPUERTA: REGRESIÓN DETECTADA")
                for x in fallos:
                    print("  -", x)
                sys.exit(1)
            print("\nPUERTA: sin regresiones")
        try:
            git = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True,
                                 cwd=os.path.dirname(LAST)).stdout.strip()
        except OSError:
            git = ""
        with open(LAST, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "git": git, "lado": args.lado, "limite": args.limite,
                       "semilla": args.semilla,
                       "resultados": {k: {x: r[x] for x in ("estado", "real", "rss", "cpu")} | {"step_s": tiempo_paso(r)}
                                      for k, r in nuevos.items()}},
                      f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()