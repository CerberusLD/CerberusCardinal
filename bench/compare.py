#!/usr/bin/env python3
"""Compara CerberusCardinal contra Ollama (solo CPU) con prompts identicos.

Uso:  python3 bench/compare.py [modelo] [--gen 128]
Cada prompt empieza con un nonce aleatorio para que ningun motor reutilice su cache.
"""
import json, random, re, subprocess, sys, urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "qwen3:1.7b-q4_K_M"
GEN = int(sys.argv[sys.argv.index("--gen") + 1]) if "--gen" in sys.argv else 128
CERB = __file__.rsplit("/bench/", 1)[0] + "/target/release/cardinal"
WORDS = "casa perro sol luna rio mar cielo arbol libro mesa ciudad tiempo agua fuego tierra viento".split()


def prompt(n_words, seed):
    rnd = random.Random(seed)
    body = " ".join(rnd.choice(WORDS) for _ in range(n_words))
    return f"[{rnd.randint(0, 10**9)}] Resume el siguiente texto en un parrafo largo y detallado: {body}"


def ollama(p, n):
    req = json.dumps({"model": MODEL, "prompt": p, "stream": False, "think": False,
                      "options": {"temperature": 0, "num_predict": n, "num_gpu": 0, "stop": []}}).encode()
    d = json.load(urllib.request.urlopen("http://localhost:11434/api/generate", req, timeout=3600))
    return (d["prompt_eval_count"] / d["prompt_eval_duration"] * 1e9,
            d["eval_count"] / max(d["eval_duration"], 1) * 1e9, d["eval_count"])


def cerberus(p, n, extra):
    r = subprocess.run([CERB, "run", MODEL, "--no-think", "--temp", "0", "-n", str(n), "-p", p] + extra,
                       capture_output=True, text=True)
    m = re.search(r"prompt: (\d+) tok .*? ([\d.]+) tok/s \| generacion: (\d+) tok ([\d.]+) tok/s", r.stderr)
    if not m:
        raise RuntimeError(r.stderr[-500:])
    return float(m.group(2)), float(m.group(4)), int(m.group(3))


def main():
    print(f"modelo: {MODEL}\n")
    print(f"| prueba | Ollama CPU | Cerberus | Cerberus +especulativo |")
    print(f"|---|---|---|---|")
    for name, nw, seed in [("prompt ~200 tok", 120, 1), ("prompt ~1300 tok", 1000, 2)]:
        o = c = 0.0
        for rep in range(2):
            p = prompt(nw, seed * 100 + rep)
            o = max(o, ollama(p, 1)[0])
            c = max(c, cerberus(p, 1, ["--no-spec"])[0])
        print(f"| {name} (tok/s) | {o:.1f} | {c:.1f} | — |")
    # Generacion: se alternan los motores 3 veces y se toma el mejor de cada uno,
    # descartando ejecuciones que no generaron los GEN tokens completos.
    best = {"o": 0.0, "c": 0.0, "s": 0.0}
    for rep in range(3):
        p = "Escribe una historia larga y detallada sobre un faro en una isla. " + prompt(5, 10 + rep)
        for key, fn in (("o", lambda: ollama(p, GEN)), ("c", lambda: cerberus(p, GEN, ["--no-spec"])), ("s", lambda: cerberus(p, GEN, []))):
            r = fn()
            if r[2] >= GEN * 0.9:
                best[key] = max(best[key], r[1])
    print(f"| generacion {GEN} tok (tok/s) | {best['o']:.2f} | {best['c']:.2f} | {best['s']:.2f} |")


if __name__ == "__main__":
    main()
