#!/usr/bin/env python3
"""Mide tinta contra los monstruos de pdf-arena y compara con la ronda publicada.

Uso:
    python scripts/bench_arena.py [fichero-tinta] [--lado 1000] [--limite 300]
                                  [--semilla 860008013] [--pdf-arena DIR]

Requiere el arnés pdf-arena clonado (por defecto, ../pdf-arena): genera los
monstruos baratos con la semilla dada (mismos PDFs que la ronda publicada) y
ejecuta `tinta --arena` por monstruo con las convenciones de la arena
(lado mayor a LADO px, LÍMITE s por prueba, portada = página 1). Imprime una
tabla comparativa contra los lectores de la ronda Published en
medir/resultados.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import time

MONSTRUOS = ["fractal", "babel", "oraculo", "firmamento", "guiones", "ovillo"]
REFERENCIA = ["mupdf", "ghostscript", "pdfium", "poppler", "pdfjs", "sumatrapdf"]


def generar(pdf_arena: str, semilla: int) -> str:
    out = os.path.join(pdf_arena, "out")
    os.makedirs(out, exist_ok=True)
    py = sys.executable
    for m in MONSTRUOS:
        pdf = os.path.join(out, f"singularidad_{m}.pdf")
        if os.path.exists(pdf):
            continue
        subprocess.run([py, os.path.join(pdf_arena, "generar.py"), m,
                        "--semilla", str(semilla), "--out", out], check=True,
                       stdout=subprocess.DEVNULL)
    return out


def medir_tinta(bin_tinta: str, out: str, lado: int, limite: int):
    """Una sesión de arena por monstruo (portada, página 1); babel añade zoom (página 2)."""
    resultados = []
    prefijos = os.path.join(out, "medidas")
    os.makedirs(prefijos, exist_ok=True)
    sesiones = [(m, 'portada', [1]) for m in MONSTRUOS] + [("babel", "zoom", [2])]
    for pdf, sesion, pags in sesiones:
        fichero = os.path.join(out, f"singularidad_{pdf}.pdf")
        prefijo = os.path.join(prefijos, f"tinta_{pdf}")
        cmd = [bin_tinta, "--arena", fichero, str(lado), prefijo, *map(str, pags)]
        t0 = time.perf_counter()
        proc = None
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=limite)
            estado, codigo = ("ok" if proc.returncode == 0 else "error"), proc.returncode
        except subprocess.TimeoutExpired:
            estado, codigo = "limite", None
        real = time.perf_counter() - t0
        pasos = []
        if proc is not None:
            for linea in proc.stdout.splitlines():
                try:
                    pasos.append(json.loads(linea))
                except json.JSONDecodeError:
                    pass
        resultados.append({"pdf": pdf, "sesion": "zoom" if len(pags) > 1 else "portada",
                           "paginas": pags, "estado": estado, "real": round(real, 2),
                           "pasos": [p for p in pasos if p.get("paso") != "motor"]})
        tag = f"{pdf} ({'zoom p2' if len(pags) > 1 else 'portada'})"
        print(f"tinta        {tag:16} {estado:8} {real:8.2f}s  "
              + " ".join(f"{p['paso']}{p.get('n', '')}={p.get('s', 'ERR')}" for p in resultados[-1]["pasos"]),
              flush=True)
    return resultados


def referencia(pdf_arena: str):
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
    return {l: {m: ref[l][m] for m in MONSTRUOS if m in ref.get(l, {})}
            for l in REFERENCIA if l in ref}


def celda(r):
    if r is None:
        return "-"
    if r["estado"] == "limite":
        return "TIMEOUT"
    if r["estado"] != "ok":
        return r["estado"].upper()
    p = next((p for p in r["pasos"] if p["paso"] == "pagina"), None)
    return f"{p['s']:.2f}s" if p else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_tinta", nargs="?", default=os.path.join("target", "release", "tinta"))
    ap.add_argument("--lado", type=int, default=1000)
    ap.add_argument("--limite", type=int, default=300)
    ap.add_argument("--semilla", type=int, default=860008013)
    ap.add_argument("--pdf-arena", default=os.path.join("..", "pdf-arena"))
    args = ap.parse_args()

    if os.name == "nt" and not args.bin_tinta.endswith(".exe"):
        args.bin_tinta += ".exe"
    out = generar(args.pdf_arena, args.semilla)
    propios = medir_tinta(args.bin_tinta, out, args.lado, args.limite)
    ref = referencia(args.pdf_arena)

    print(f"\n{'':12}" + "".join(f"{m:>12}" for m in MONSTRUOS))
    for l in ("tinta", *REFERENCIA):
        if l == "tinta":
            fila = {r["pdf"]: r for r in propios if r["sesion"] == "portada"}
        else:
            fila = ref.get(l, {})
        if not fila and l != "tinta":
            continue
        print(f"{l:12}" + "".join(f"{celda(fila.get(m)):>12}" for m in MONSTRUOS))
    print("\n(lado %d px, límite %d s, semilla %d; TIMEOUT = no terminó en el límite)"
          % (args.lado, args.limite, args.semilla))


if __name__ == "__main__":
    main()