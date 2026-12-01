#!/usr/bin/env python3
"""CerberusCardinal (GPU+CPU) contra Ollama con su configuracion por defecto (usa la GPU
como decida). Mismos prompts, contexto 4096 en ambos, mejor de ejecuciones alternadas.

Uso:  python3 bench/compare_gpu.py [modelo] [--gen 128]
"""
import json, random, re, subprocess, sys, urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "qwen3:1.7b-q4_K_M"
GEN = int(sys.argv[sys.argv.index("--gen") + 1]) if "--gen" in sys.argv else 128
CERB = __file__.rsplit("/bench/", 1)[0] + "/target/release/cardinal"
WORDS = "casa perro sol luna rio mar cielo arbol libro mesa ciudad tiempo agua fuego tierra viento".split()
TEXTO = ("El faro de la isla fue construido en el siglo diecinueve por los pescadores del pueblo. "
         "Durante muchos anos su luz guio a los barcos que volvian de noche, y el farero vivia solo "
         "con su perro, anotando cada tormenta en un cuaderno que hoy se guarda en el museo del puerto. ")


def prompt(n_words, seed):
    rnd = random.Random(seed)
    body = " ".join(rnd.choice(WORDS) for _ in range(n_words))
    return f"[{rnd.randint(0, 10**9)}] Resume el siguiente texto en un parrafo largo y detallado: {body}"


def ollama(p, n):
    req = json.dumps({"model": MODEL, "prompt": p, "stream": False, "think": False, "keep_alive": 0,
                      "options": {"temperature": 0, "num_predict": n, "num_ctx": 4096, "stop": []}}).encode()
    d = json.load(urllib.request.urlopen("http://localhost:11434/api/generate", req, timeout=3600))
    return (d["prompt_eval_count"] / d["prompt_eval_duration"] * 1e9,
            d["eval_count"] / max(d["eval_duration"], 1) * 1e9, d["eval_count"])


def cerberus(p, n, extra=()):
    r = subprocess.run(["timeout", "300", CERB, "run", MODEL, "--no-think", "--temp", "0", "-n", str(n), "-p", p, *extra],
                       capture_output=True, text=True)
    m = re.search(r"prompt: (\d+) tok .*? ([\d.]+) tok/s \| generacion: (\d+) tok ([\d.]+) tok/s", r.stderr)
    if not m:
        raise RuntimeError(r.stderr[-800:])
    return float(m.group(2)), float(m.group(4)), int(m.group(3))


def main():
    print(f"modelo: {MODEL}\n")
    print("| prueba | Ollama (por defecto) | Cerberus GPU+CPU |")
    print("|---|---|---|")
    for name, nw, seed in [("prompt ~200 tok", 120, 1), ("prompt ~1300 tok", 1000, 2)]:
        o = c = 0.0
        for rep in range(2):
            p = prompt(nw, seed * 100 + rep)
            o = max(o, ollama(p, 1)[0])
            c = max(c, cerberus(p, 1, ["--no-spec"])[0])
        print(f"| {name} (tok/s) | {o:.1f} | {c:.1f} |", flush=True)
    for name, base, extra in [
        ("generacion libre", "Escribe una historia larga y detallada sobre un faro en una isla. ", ["--no-spec"]),
        ("generacion, corregir texto", "Corrige la ortografia del siguiente texto y devuelvelo completo: " + TEXTO * 2, []),
    ]:
        best = {"o": 0.0, "c": 0.0}
        for rep in range(3):
            p = base + f"[{random.randint(0, 10**9)}]"
            for key, fn in (("o", lambda: ollama(p, GEN)), ("c", lambda: cerberus(p, GEN, extra))):
                r = fn()
                if r[2] >= GEN * 0.5:
                    best[key] = max(best[key], r[1])
        print(f"| {name} {GEN} tok (tok/s) | {best['o']:.2f} | {best['c']:.2f} |", flush=True)


if __name__ == "__main__":
    main()
