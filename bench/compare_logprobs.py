#!/usr/bin/env python3
"""Compara los logprobs del SIGUIENTE token de Ollama y CerberusCardinal sobre los
mismos prefijos (sin que influya el muestreo de ninguno de los dos).

Uso:  python3 bench/compare_logprobs.py [modelo] [--top 5]

Ollama debe estar escuchando en localhost:11434 y el modelo debe existir tambien
como nombre de Ollama. Se compara la distribucion que cada motor da tras el mismo
texto, no el token que elige: Ollama con temperatura 0 no siempre elige el argmax
de sus propios logprobs.
"""
import codecs, json, re, subprocess, sys, urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "qwen3.5:2b-q4_K_M"
TOPK = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 4
CERB = __file__.rsplit("/bench/", 1)[0] + "/target/release/cardinal"
BASE = ("El faro de la isla fue construido en el siglo diecinueve por los pescadores del pueblo. "
        "Durante muchos anos su luz guio a los barcos que volvian de noche.")
PREFIXES = [
    BASE,
    BASE + " Su luz giraba cada diez segundos",
    BASE + " El farero vivia solo con su perro y anotaba cada tormenta en un cuaderno.",
    "La capital de Francia es",
]


def ollama(prompt):
    req = json.dumps({
        "model": MODEL, "prompt": prompt, "stream": False, "raw": True, "think": False,
        "keep_alive": 0, "options": {"temperature": 0, "num_predict": 1, "num_ctx": 4096},
        "logprobs": True, "top_logprobs": TOPK,
    }).encode()
    d = json.load(urllib.request.urlopen("http://localhost:11434/api/generate", req, timeout=1800))
    return {t["token"]: t["logprob"] for t in (d.get("logprobs") or [{}])[0].get("top_logprobs", [])}


def cerberus(prompt):
    """`cardinal logprobs` imprime el primer paso tras el prompt en la 1.ª linea."""
    r = subprocess.run([CERB, "logprobs", MODEL, "-p", prompt, "-n", "1"], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        m = re.match(r'^"(.*?)" (-?[\d.]+) \[(.*)\]$', line)
        if not m:
            continue
        un = lambda s: codecs.decode(s, "unicode_escape")
        return [(un(t), float(v)) for t, v in re.findall(r'\("(.*?)",(-?[\d.]+)\)', m.group(3))]
    raise RuntimeError(r.stdout[-300:] + r.stderr[-800:])


def main():
    print(f"modelo: {MODEL}\n")
    print("| prefijo (final) | token | Ollama logp | Cerberus logp | dif |")
    print("|---|---|---|---|---|")
    difs = []
    for p in PREFIXES:
        ref = ollama(p)
        for tok, lp in cerberus(p):
            if tok in ref:
                difs.append(abs(lp - ref[tok]))
                print(f"| ...{p[-24:]!r} | {tok!r} | {ref[tok]:.3f} | {lp:.3f} | {lp-ref[tok]:+.3f} |")
        print()
    if difs:
        print(f"error absoluto: medio {sum(difs)/len(difs):.3f}, maximo {max(difs):.3f} ({len(difs)} tokens)")


if __name__ == "__main__":
    main()
