# CerberusCardinal

Motor de inferencia LLM escrito en **Rust puro, sin dependencias** (solo `std`).
Ejecuta modelos **GGUF** directamente desde disco (mmap, cero copias), usa los
modelos que ya tienes descargados en **Ollama**, y expone una API **compatible con
Ollama y OpenAI**, de modo que cualquier cliente existente funciona sin cambios.

Usa **GPU NVIDIA y CPU a la vez** sobre la misma capa (ver abajo), sin toolkit de CUDA:
los kernels se generan en tiempo de carga como PTX y los compila el driver.

Binario único de ~1 MB · ~9.000 líneas · compila en ~20 s.

## Instalar

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # si no tienes Rust
RUSTFLAGS="-C target-cpu=native" cargo install --git https://github.com/CerberusLD/CerberusCardinal --bin cardinal --root ~/.local
cardinal            # menu: chatear, iniciar el servidor local o detener modelos
```

(`~/.local/bin` debe estar en el `PATH`.) Desde un clon del repositorio: `./install.sh`.

**Auto-actualización:** al arrancar, `cardinal` consulta GitHub como mucho cada 6 h. Si
hay un commit nuevo en `main` y su CI pasó, lo recompila en segundo plano (con baja
prioridad) para tu CPU y lo usa en el siguiente arranque. `cardinal update` actualiza
en el momento; `CARDINAL_NO_UPDATE=1` lo desactiva. Registro: `~/.cache/cardinal/update.log`.

## Compilar

```bash
cargo build --release      # binario en target/release/cardinal
```

`.cargo/config.toml` compila con `target-cpu=native`: el binario usa exactamente las
instrucciones SIMD de tu CPU (SSSE3/AVX/F16C, y AVX2/FMA si existen).

## Cardinal: menú y agente

`cardinal` sin argumentos muestra los modelos cargados y un menú:

- **r — Chat rápido** (Enter): abre el agente con el último modelo usado y su última
  configuración (contexto, pasos, tokens), sin preguntas. También `cardinal rapido`.

1. **Chatear con un modelo**: eliges el modelo (Enter = el último usado) y se abre el agente.
2. **Iniciar el servidor de inferencia local** (API Ollama/OpenAI) en segundo plano, en el
   puerto que elijas (por defecto 11435). Sigue funcionando al cerrar el menú.
3. **Detener un modelo cargado**: servidores de Cardinal en segundo plano y modelos que
   Ollama tenga en memoria (para liberar la VRAM).
4. **Descargar un modelo** sin necesitar Ollama: nombres del registro de Ollama
   (`qwen3:4b`), GGUF de Hugging Face (`hf.co/usuario/repo:Q4_K_M`) o una URL a un `.gguf`.
   Muestra el tamaño y pide confirmación; reanuda descargas cortadas y verifica SHA-256.
   También: `cardinal pull <modelo>`.
5. **Ajustes**: carpeta de modelos (donde se descargan y desde donde se cargan; por
   defecto `~/.local/share/cardinal/models`, puede ser una carpeta de Ollama), usar o no
   los modelos de Ollama, y carpeta de trabajo del agente. Se guardan en
   `~/.config/cardinal/config.json`.
6. **Buscar actualizaciones**.

En el chat, una **barra de estado fija** en la última línea muestra en tiempo real la fase
(leyendo el prompt / generando / herramienta en ejecución), los tokens por segundo, los
tokens generados, la velocidad del prompt, el contexto usado con una barra de llenado, el
modelo y el dispositivo. Ctrl+C detiene la respuesta en curso; en el prompt, sale.
(`CARDINAL_NO_BAR=1` la desactiva.)

`cardinal agent <modelo>` abre el agente directamente (`-w DIR` elige la carpeta de trabajo; dentro del chat, `/cd DIR`). El modelo puede usar herramientas:

| herramienta | qué hace |
|---|---|
| `web_search` | busca en internet (Bing por defecto; si falla, DuckDuckGo, la API instantánea de DuckDuckGo y la API de Wikipedia; opcional: tu SearXNG con `CARDINAL_SEARXNG=https://…` o la API de Brave con `BRAVE_API_KEY`; `CARDINAL_SEARCH=bing|ddg|wiki` fuerza el motor) |
| `fetch_url` | descarga una página, la convierte en texto y la devuelve por trozos (`max_chars`, `offset`) |
| `http_request` | petición HTTP con método, headers y body; devuelve estado, tipo, tamaño y como máximo `max_chars` del cuerpo (4000 por defecto) desde `offset`. No repite cuerpos idénticos |
| `read_file` | lee **solo una parte** de un archivo (`start`, `limit`, `numbers`); por defecto 150 líneas, máximo 400 |
| `find_files` | localiza archivos por nombre o glob (`*.rs`, `main`, …) |
| `search_files` | busca texto o regex **dentro** de archivos (como `grep -rn`), con `include`, `context` y `limit` |
| `list_dir` | lista una carpeta |
| `write_file` | crea o sobrescribe archivos (pide confirmación) |
| `edit_file` | sustituye un fragmento exacto y único de un archivo |
| `edit_lines` / `insert_lines` / `append_file` | edita rangos de líneas, inserta texto en una posición o añade al final, sin reescribir todo el archivo |
| `check_file` | comprueba sintaxis (Python, JavaScript, JSON, shell, HTML) y recursos locales |
| `run_command` | ejecuta un comando de bash (pide confirmación salvo política; límite de 120 s, `CARDINAL_CMD_TIMEOUT`) |

Las herramientas de lectura y red están **acotadas a propósito**. `read_file` devuelve 150 líneas por
defecto (máximo 400) y recorta las líneas gigantes (JavaScript minificado) a 2000 caracteres;
`http_request`/`fetch_url` recortan el cuerpo. Si el modelo necesita más, debe pedir el siguiente
rango o tramo (`start`, `offset`). Además, si dos peticiones seguidas devuelven el mismo cuerpo
(típico de una SPA que responde con `index.html` a cualquier ruta), la segunda no se vuelve a
volcar: se avisa de que es idéntica para no llenar el contexto.

El agente es autónomo en software de verdad: **actúa en vez de adivinar**. Cuando la tarea
depende del código o del sistema, inspecciona con herramientas (`ls`, `cat`, `grep`, `git status`,
`git diff`, `find`…) y ejecuta build/tests sin parar hasta ver el resultado. Puede lanzar comandos
de solo lectura o de build/test que no mencionaste (`git status`, `cargo test`, `pytest`, …) sin
pedirte nada; escrituras y comandos destructivos (con aviso) piden confirmación, salvo `/auto`.
Los comandos con redirecciones, sustituciones o encadenamientos inseguros se clasifican como
"requieren confirmación".

Comandos dentro del chat: `/reset`, `/auto` (aprobar escrituras y comandos sin preguntar;
también `--auto`), `/think` (activar o desactivar el razonamiento), `/exit`.
- `/model [MODELO]` cambia de modelo sin salir del agente (sin argumento abre la lista de modelos
  disponibles). Libera el modelo actual antes de cargar el nuevo para no necesitar el doble de
  RAM/VRAM, aplica la configuración guardada del nuevo modelo y conserva la conversación; si el
  modelo nuevo tiene menos contexto, avisa y recorta al generar (o usa `/reset` para empezar limpio).
- `/goal TEXTO` fija un **objetivo persistente** (se inyecta en el prompt de sistema y el agente
  sigue trabajando hacia él en cada turno); `/goal clear` lo borra.
- `/compact [N]` resume la conversación actual en un handoff de ~N tokens (por defecto, la mitad del
  umbral de auto-compact; no sustituye el historial si no reduce el contexto).
- `/autocompact N` activa el auto-compact al llegar a N tokens de contexto (por defecto, al 75 % del
  contexto, p. ej. 6144 en un contexto de 8192); `/autocompact off` lo desactiva.

El bucle del agente permite hasta **40 pasos de herramientas por turno**
(`CARDINAL_MAX_STEPS`) y cada herramienta acota su salida (lecturas por rangos, cuerpos HTTP de
como máximo 4000 caracteres por defecto, `MAX_TOOL_OUT` de 10000 como tope final); cada comando
tiene timeout configurable (`CARDINAL_CMD_TIMEOUT`, 120 s por defecto).
El contexto se mantiene por debajo del límite con auto-compact (resumen incremental con tramo reciente
conservado).

### Configuracion por modelo

Antes de iniciar el chat con un modelo, Cardinal aplica la **configuracion recomendada para esa
familia de modelo** (contexto y pasos maximos de herramientas):

| modelo | contexto recomendado | pasos max |
|---|---|---|
| `gemma3:1b` | 4096 | 25 |
| `qwen3:1b` | 4096 | 25 |
| `qwen3:1.7b` / `qwen3:3b` / `qwen3:4b` | 8192 | 30 |
| `qwen3.5:2b` | 8192 | 30 |
| otros | 8192 | 40 |

En el paso inicial del chat (terminal interactiva) puedes **cambiar** el contexto, los pasos, los
max tokens o los **parametros de muestreo** (temperatura, `top_p`, `top_k`, `min_p`,
`repeat_penalty`, `repeat_last_n`, `mirostat` y `seed`), o **cargar la ultima configuracion
usada** para ese modelo; los ajustes quedan guardados por modelo.

Desde la terminal tambien puedes verla o cambiarla sin abrir el chat:

```bash
cardinal config <modelo>                     # ver la configuracion guardada
cardinal config <modelo> --num-ctx 4096 --num-predict 768 \
  --temp 0.55 --top-p 0.85 --top-k 30 --repeat-penalty 1.15 --repeat-last-n 128 --mirostat 0
```

Opciones: `--num-ctx` (alias `-c`), `--num-predict` (alias `-n`), `--temp`, `--top-p`,
`--top-k`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`,
`--frequency-penalty`, `--mirostat 0|1|2`, `--mirostat-tau`, `--mirostat-eta`,
`--mirostat-m`, `--seed` y `--max-steps`. Al cargar un modelo la precedencia es:
valores por defecto → Modelfile de Ollama → configuracion guardada del modelo →
opciones de la linea de comandos.

El formato de llamada a herramientas se adapta al modelo: `<tool_call>{json}` de
Qwen/Hermes, o `<ifm|tool_calls>` de K2-Horizon. Los modelos de 3–4B o más siguen
las herramientas mucho mejor que los de 1–2B.

## Uso

```bash
cardinal list                                   # modelos de Ollama disponibles
cardinal run qwen3:1.7b-q4_K_M                  # chat interactivo
cardinal run qwen3:1.7b-q4_K_M --no-think -p "Hola"
cardinal run ./modelo.gguf -p "..."             # cualquier archivo GGUF
cardinal serve qwen3:1.7b-q4_K_M --port 11435   # servidor Ollama + OpenAI
cardinal bench qwen3:1.7b-q4_K_M --pp 192 --tg 64
cardinal info gemma3:1b                         # metadatos y si está soportado
cardinal config gemma3:1b --num-ctx 4096 --temp 0.55 --top-p 0.85 --top-k 30
```

Opciones: `--no-gpu` (solo CPU), `--gpu-frac F` (fracción máxima de FFN/logits en la GPU), `-t` hilos, `-c`/`--num-ctx` contexto, `-n`/`--num-predict` máx. tokens, `--temp --top-k --top-p --min-p
--repeat-penalty --repeat-last-n --mirostat 0|1|2 --seed`, `-s` sistema, `--draft N`/`--no-spec` (especulativo),
`--mlock`, `--prefault`. Los parámetros del Modelfile de Ollama (temperatura, stops…)
se aplican automáticamente.

### API

| Endpoint | Compatibilidad |
|---|---|
| `POST /api/generate`, `POST /api/chat` | Ollama (streaming NDJSON o no) |
| `GET /api/tags`, `/api/ps`, `/api/version`, `POST /api/show` | Ollama |
| `POST /v1/chat/completions`, `POST /v1/completions` | OpenAI (con SSE `stream: true`) |
| `GET /v1/models` | OpenAI |

## Arquitecturas y formatos

- **Arquitecturas:** Llama / Mistral, Qwen2, Qwen3, Gemma 2, Gemma 3 (ventana
  deslizante, post-normas, GELU), Granite, InternLM2, K2-Horizon (ifm), **Qwen3.5** (`qwen35`: híbrido de capas
  recurrentes Gated DeltaNet + atención con compuerta; FFN, logits y proyecciones Gated
  DeltaNet en la GPU, atención y recurrencia en la CPU, con instantáneas del estado
  recurrente para reutilizar la conversación entre turnos).
- **Cuantizaciones:** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K (en GPU: Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, F16; `cardinal gputest` compara cada kernel con la CPU).
- **Tokenizadores:** BPE de bytes (GPT-2 / Qwen / Llama 3) y SentencePiece (Llama 2, Gemma),
  leídos del propio GGUF. Verificado token a token contra una implementación de referencia.
- **Plantillas de chat:** ChatML (con modo sin razonamiento de Qwen3), ChatML de ifm
  (`<|ifm|im_start|>`, `<ifm|think>`), Llama 3, Gemma, Llama 2.

## Cómo está hecho

| Módulo | Qué hace |
|---|---|
| `sys.rs` | `mmap`/`madvise`/`mlock` y afinidad de CPU por FFI directo, sin crates |
| `gguf.rs` | Lector GGUF v2/v3; los pesos se usan en el sitio desde el mmap |
| `quant.rs` | Formatos GGML, decuantización, kernels SSSE3 por fila, f16 con F16C, `exp` vectorizada |
| `kernels.rs` | **Kernels multi-token**: desempaquetan cada bloque de pesos una vez y lo multiplican contra 4 tokens; activaciones Q8_K (escala por 256) → acumulación entera de todo el superbloque |
| `pool.rs` | Pool de hilos persistente: fijado a núcleos físicos, espera activa breve y luego duerme en Condvar |
| `model.rs` | Transformer: matmuls QKV y gate/up fusionados en un solo despacho, atención GQA por bloques (cada fila K/V en f16 se convierte una vez para 8 consultas, softmax vectorizado), caché KV en f16, perfilador por fases (`CERBERUS_PROFILE=1`) |
| `cuda.rs` | API del driver de CUDA cargada con `dlopen` (sin enlazar nada); caché propia de binarios compilados en `~/.cache/cerberus` |
| `ptx.rs` | Generador de kernels PTX especializados para cada modelo: matvec cuantizado, GEMM por mosaicos, RoPE, atención, normas |
| `gpu.rs` | Backend heterogéneo GPU+CPU, VRAM elástica y envío de pesos por PCIe para lotes |
| `engine.rs` | Reutilización del prefijo de la caché KV entre turnos y **decodificación especulativa por búsqueda de n-gramas** |
| `server.rs` | HTTP/1.1 con streaming chunked; APIs de Ollama y OpenAI |


### Backend GPU heterogéneo (lo que no hacen los motores actuales)

1. **GPU y CPU sobre la misma capa, al mismo tiempo.** llama.cpp/Ollama reparten el modelo
   por *capas*: mientras la GPU calcula las suyas la CPU espera, y viceversa (tiempo =
   suma). Aquí cada FFN y la matriz de salida se cortan por *neuronas*: la GPU calcula su
   fracción desde la VRAM mientras la CPU calcula el resto desde la RAM (tiempo = máximo;
   los dos anchos de banda se suman). La GPU publica la entrada normalizada en memoria
   fijada del host; la CPU la ve, calcula su parte y solo entonces encola el kernel que
   suma ambas. **Ningún kernel espera dentro de la GPU**, así que la GPU compartida con
   el escritorio nunca queda bloqueada.
2. **VRAM elástica.** La caché KV se reserva para el contexto realmente usado y se duplica
   al crecer la conversación. Mientras el contexto es corto, esa VRAM la ocupan pesos;
   al crecer, los pesos ceden espacio a la CPU. La caché KV se conserva: nunca se
   reprocesa el prompt.
3. **Lotes por PCIe.** Al procesar prompts, la parte del FFN que no cabe en VRAM ya no la
   calcula la CPU (lenta en lotes): se envía por PCIe a un búfer doble mientras la GPU
   calcula la capa anterior.
4. **Kernels JIT especializados.** Cada kernel se escribe como PTX con las dimensiones,
   tipos y número de tokens del modelo como constantes. Decuantización sin conversiones
   enteras (el byte se coloca en la mantisa de 2^23 con `prmt`), escalas de Q4_K
   reempaquetadas al subir el modelo, kernels para 1/2/4/8 tokens (verificación
   especulativa casi gratis: 2 tokens cuestan lo mismo que 1) y GEMM por mosaicos para
   prompts.
5. **Activaciones en f32 exactas.** La GPU no cuantiza las activaciones (llama.cpp las
   pasa a 8 bits): sus logprobs coinciden con la referencia exacta f32 hasta la 2.ª-3.ª decimal.
6. **Caché KV híbrida VRAM + RAM.** Las primeras posiciones viven en VRAM y las siguientes
   en memoria fijada del host. En la generación la CPU calcula la atención sobre su parte
   mientras la GPU hace la suya, y un kernel combina los dos softmax parciales
   (flash-decoding con una parte en la CPU). En el prompt, la parte en RAM se sube por
   trozos a un búfer doble que se solapa con el cálculo. El contexto deja de estar limitado
   por la VRAM.
7. **Caché KV en 8 bits con rotación de Hadamard.** K y V se guardan en int8 con escala por
   32 valores (la mitad que f16). Antes de cuantizar se rotan con una transformada de
   Walsh-Hadamard en registros (q y K con la misma rotación, así que q·K no cambia). La
   rotación reparte los valores atípicos y deja el error en el nivel del f16. V se
   desrota tras la atención.
8. **Atención en mosaicos estilo GEMM para prompts.** 32 filas (token, cabeza) por bloque;
   cada hilo calcula un bloque 4×2 de puntuaciones y 4×4 de la suma de V. K y V se
   convierten de int8 a f32 una vez por mosaico, y los bytes del mosaico siguiente viajan
   en registros mientras se calcula el actual. Softmax en línea, sin escribir puntuaciones
   en memoria.
9. **Matvec "mágico 2^15".** El cuanto se coloca en el byte 2 de un float con exponente
   2^15 (`f = 32768 + 256·q`). La resta del desplazamiento sale del bucle interno y se
   aplica una vez por grupo con la suma de x. Queda 1 `prmt` + 1 FMA por peso, en una GPU
   donde la generación está limitada por instrucciones y no por memoria.
10. **Logits por candidatos.** En la GPU va una copia Q4_0 de la matriz de salida (la mitad
    de bytes que Q8_0, un tercio menos que Q6_K) que da logits aproximados de todo el
    vocabulario. La CPU recalcula exactos, con la matriz original, los mejores candidatos
    (los que están a menos de 16 del máximo, hasta 128). Solo esos importan para top-k,
    top-p o el máximo: la salida es la misma con temperatura 0 y los logprobs coinciden.
    Cuando el modelo no cabe en VRAM, los logits aproximados entran primero, porque cada
    byte suyo en VRAM ahorra 1,5-1,9 bytes de lectura a la CPU.

Tipos soportados en GPU: Q4_0, Q5_0, Q8_0, Q4_K, Q6_K, F16 (otros caen a CPU).

### Decodificación especulativa (exacta)

Se buscan en el contexto n-gramas repetidos y se proponen como borrador los tokens
que los siguieron; el modelo verifica todo el borrador en **una sola pasada**.
En cada posición se muestrea de la distribución real del modelo y el borrador se
acepta solo si coincide, así que **la salida es idéntica** a la decodificación
normal (verificado byte a byte con temperatura 0). La longitud del borrador se
adapta en línea a la tasa de aceptación y al costo de verificación medido.
Rinde más en tareas que copian del contexto: corregir textos, editar código o documentos.

## Rendimiento (medido)

Equipo: Intel i7-3770 (4 núcleos, AVX sin AVX2), DDR3 16 GB, **GTX 750 Ti (2 GB, ~1,2 GB
libres porque también maneja el escritorio)**, PCIe 3.0 x8. Mismos prompts, contexto 4096
en ambos, mejor de ejecuciones alternadas (`python3 bench/compare_gpu.py <modelo>`).
Ollama con su configuración por defecto: con tan poca VRAM libre ejecuta estos modelos
~93-96 % en CPU.

| Prueba (tok/s) | gemma3:1b Ollama | gemma3:1b Cerberus | qwen3:1.7b Ollama | qwen3:1.7b Cerberus |
|---|---|---|---|---|
| Prompt ~200 tokens | 229 | **465** (2,0×) | 200 | **287** (1,4×) |
| Prompt ~1300 tokens | 443 | **548** (1,2×) | 254 | **296** (1,2×) |
| Generación libre | 22,9 | **64,1** (2,8×) | 16,0 | **45,6** (2,9×) |
| Generación corrigiendo un texto | 22,4 | **74,9** (3,3×) | 15,5 | **48,3** (3,1×) |

**Modelo mayor que la VRAM** — `ifm/k2-horizon:3.7b-q4_K_M` (3,2 GB de pesos en una GPU
con ~1,2 GB libres):

| Prueba (tok/s) | Ollama | Cerberus |
|---|---|---|
| Prompt ~200 tokens | 56,4 | **88,6** (1,6×) |
| Prompt ~1300 tokens | 101,8 | **119,3** (1,2×) |
| Generación libre | 7,12 | **9,78** (1,4×) |
| Generación corrigiendo un texto | 7,18 | **11,47** (1,6×) |

**Qwen3.5 con GPU** — `qwen3.5:2b-q4_K_M`, backend dedicado: la FFN (cortada por neuronas
entre GPU y CPU), la matriz de salida y las proyecciones Gated DeltaNet van a la GPU; la
atención y la recurrencia secuencial siguen en la CPU:

| Prueba (tok/s) | Ollama | Cerberus GPU+CPU |
|---|---|---|
| Prompt ~200 tokens | 120,0 | 115,5 (0,96×) |
| Prompt ~1300 tokens | 224,2 | 155,1 (0,7×) |
| Generación libre | 13,31 | **30,29** (2,3×) |
| Generación corrigiendo un texto | 12,91 | **29,21** (2,3×) |

Frente al mismo motor en CPU (`--no-gpu`), la GPU multiplica por ~3,7 el prompt
(42 → 157 tok/s) y por ~2 la generación (13,1 → 25-27 tok/s). En prompts largos Ollama
gana porque hace la atención en la GPU; el resto del cálculo es más rápido aquí. Los
logprobs de ambos coinciden con un error típico < 0,1 (máximo ~0,2) sobre el mismo prefijo
(`python3 bench/compare_logprobs.py`).

**Contexto largo** — qwen3:1.7b, contexto 16k, prompt de 8653 tokens
(`scratchpad longctx`, ambos con caché KV cuantizada: Ollama q4_0 + flash attention,
Cerberus int8 + Hadamard, la mitad en VRAM y el resto en RAM):

| | Ollama | Cerberus |
|---|---|---|
| Prompt (tok/s) | 162 | **191** (1,2×) |
| Generación (tok/s) | 7,4 | **18,9** (2,6×) |
| Tiempo total | 64,9 s | **52 s** |

Y el modelo de 3,7B (mayor que la VRAM) con contexto 16k y prompt de 6030 tokens: prompt
72,6 → **85,6** tok/s, generación 4,41 → **6,16** tok/s (1,4×), total 101,6 s → **84,1 s**.

Solo CPU (`--no-gpu`, frente a Ollama con `num_gpu: 0`): a la par en prompt y generación,
+26 % en tareas que copian del contexto (`python3 bench/compare.py`).

## Hoja de ruta

1. Medir qwen3 4B/8B (falta descargarlos).
2. Borrador especulativo con un modelo pequeño completo en GPU para verificar uno grande.
3. Atención de prompt para cabezas de 256 dimensiones (Gemma) en mosaicos 2D.
4. Esparsidad de activaciones en la parte de la CPU (opcional, con pérdida controlada).
5. Más arquitecturas: Phi-3, MoE, YaRN; atención de Qwen3.5 en GPU para prompts largos.

## Depuración

- `CERBERUS_PROFILE=1 cardinal bench …`: tiempo por fase (qkv, atención, ffn…).
- `CERBERUS_REF=1`: matmul de referencia exacto en f32 para comparar la precisión.
- `cardinal logprobs <modelo> -p "…"`: los 4 tokens más probables en cada paso.
- `cardinal tokenize <modelo> --raw -p "…"`: IDs de tokens.
- `cardinal microbench`: GMAC/s de cada kernel en un hilo.
- `cardinal gpubw`: ancho de banda real de lectura de la VRAM.
- `CERBERUS_NO_APX`, `CERBERUS_NO_M15`, `CERBERUS_AT1`, `CERBERUS_KV_DEV=N`: desactivan
  los logits por candidatos, el matvec 2^15, la atención 2D, o fijan las posiciones KV en VRAM.
- `CERBERUS_PROFILE=1` con GPU: tiempo por tipo de kernel y registros/spills de cada uno.
- `CERBERUS_DUMP_PTX=1`: guarda el PTX generado en `/tmp/cerberus.ptx`.
