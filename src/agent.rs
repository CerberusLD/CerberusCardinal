//! Cardinal: mini agente en la consola. El modelo local puede llamar herramientas
//! (buscar en internet, leer paginas, leer/escribir archivos, listar carpetas y
//! ejecutar comandos) con bloques `<tool_call>{json}</tool_call>`, el formato con
//! el que se entrenan Qwen y muchos otros modelos. Las acciones que modifican el
//! sistema (escribir archivos, ejecutar comandos) piden confirmacion salvo con /auto.

use crate::chat::Message;
use crate::engine::{Engine, GenRequest};
use crate::json::Json;
use crate::sampler::SamplerCfg;
use std::io::{BufRead, IsTerminal, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_TOOL_OUT: usize = 10_000;
/// Lectura de archivos por partes: por defecto solo se devuelven estas lineas.
const READ_LINES_DEFAULT: usize = 150;
const READ_LINES_MAX: usize = 400;
const READ_CHARS_DEFAULT: usize = 8_000;
const READ_CHARS_MAX: usize = 9_000;
/// Una linea minificada (JS, JSON, CSV) no puede copar toda la lectura.
const MAX_LINE_CHARS: usize = 2_000;
/// Respuestas web: nunca se vuelca la pagina entera en el contexto.
const HTTP_CHARS_DEFAULT: usize = 4_000;
const HTTP_CHARS_MAX: usize = 9_000;
const FETCH_CHARS_DEFAULT: usize = 6_000;
const FETCH_CHARS_MAX: usize = 9_000;
const SEARCH_LINES_DEFAULT: usize = 120;
const SEARCH_LINES_MAX: usize = 400;
const UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36";

/// Tiempo maximo de un comando de shell (CARDINAL_CMD_TIMEOUT, 120 s por defecto).
fn cmd_timeout() -> u64 {
    std::env::var("CARDINAL_CMD_TIMEOUT").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(120)
}

/// Configuracion recomendada para un modelo concreto (contexto, pasos de herramientas).
pub struct ModelRec {
    pub ctx: usize,
    pub max_steps: usize,
}

/// Recomendaciones por familia de modelo; para modelos desconocidos se usan los valores
/// generales (contexto 8192, 40 pasos).
pub fn recommended(model: &str) -> ModelRec {
    let m = model.to_ascii_lowercase();
    if m.contains("gemma") {
        return ModelRec { ctx: 4096, max_steps: 25 };
    }
    if m.contains("qwen3.5") {
        return ModelRec { ctx: 8192, max_steps: 30 };
    }
    if m.contains("qwen3") {
        let small = m.contains("1b") || m.contains("0.6b") || m.contains("1.5b") || m.contains("0.9b");
        return ModelRec { ctx: if small { 4096 } else { 8192 }, max_steps: if small { 25 } else { 30 } };
    }
    if m.contains("k2") || m.contains("horizon") {
        return ModelRec { ctx: 8192, max_steps: 30 };
    }
    ModelRec { ctx: 8192, max_steps: 40 }
}

/// Paso de configuracion antes de iniciar el chat con el modelo: permite cambiar el
/// contexto, los pasos de herramientas y los max tokens, o cargar la ultima configuracion
/// usada para ese modelo. No pregunta nada si la entrada no es un terminal (p. ej. -p).
pub fn pre_chat_cfg(model: &str, mut cfg: crate::config::AgentCfg, saved: Option<crate::config::AgentCfg>) -> crate::config::AgentCfg {
    if !std::io::stdin().is_terminal() {
        return cfg;
    }
    let mut conf = crate::config::Config::load();
    loop {
        let s = cfg.sampler.clone().unwrap_or_else(|| crate::ollama::default_sampler(model));
        eprintln!("\n\x1b[1mConfiguracion del modelo para el chat\x1b[0m: \x1b[1m{model}\x1b[0m");
        eprintln!("  \x1b[1;36m1\x1b[0m  Contexto: {} tokens", cfg.ctx);
        eprintln!("  \x1b[1;36m2\x1b[0m  Pasos maximos de herramientas: {}", cfg.max_steps);
        eprintln!("  \x1b[1;36m3\x1b[0m  Max tokens por respuesta: {} (0 = sin limite)", cfg.max_tokens);
        eprintln!(
            "  \x1b[1;36m4\x1b[0m  Muestreo: temp {:.2} · top_p {:.2} · top_k {} · repeat {:.2} · mirostat {}",
            s.temperature, s.top_p, s.top_k, s.repeat_penalty, s.mirostat
        );
        eprintln!("  \x1b[1;36m5\x1b[0m  Cargar la ultima configuracion usada para este modelo");
        eprintln!("  \x1b[1;36m6\x1b[0m  Empezar con la configuracion actual");
        let Some(o) = crate::menu::read_line("Opcion [6]: ") else { return cfg };
        let t = o.trim();
        match t {
            "1" => {
                let v = crate::menu::read_line("Contexto en tokens: ").unwrap_or_default();
                if let Ok(n) = v.trim().parse::<usize>() {
                    if n > 0 {
                        cfg.ctx = n;
                        conf.set_agent_cfg(model, &cfg).ok();
                    }
                }
            }
            "2" => {
                let v = crate::menu::read_line("Pasos maximos de herramientas: ").unwrap_or_default();
                if let Ok(n) = v.trim().parse::<usize>() {
                    if n > 0 {
                        cfg.max_steps = n;
                        conf.set_agent_cfg(model, &cfg).ok();
                    }
                }
            }
            "3" => {
                let v = crate::menu::read_line("Max tokens por respuesta (0 = sin limite): ").unwrap_or_default();
                if let Ok(n) = v.trim().parse::<usize>() {
                    cfg.max_tokens = n;
                    conf.set_agent_cfg(model, &cfg).ok();
                }
            }
            "4" => {
                let mut s = cfg.sampler.clone().unwrap_or_else(|| crate::ollama::default_sampler(model));
                loop {
                    eprintln!("\n\x1b[1mParametros de muestreo\x1b[0m:");
                    eprintln!("  \x1b[1;36m1\x1b[0m  temperature: {:.2}", s.temperature);
                    eprintln!("  \x1b[1;36m2\x1b[0m  top_p: {:.2}", s.top_p);
                    eprintln!("  \x1b[1;36m3\x1b[0m  top_k: {}", s.top_k);
                    eprintln!("  \x1b[1;36m4\x1b[0m  min_p: {:.2}", s.min_p);
                    eprintln!("  \x1b[1;36m5\x1b[0m  repeat_penalty: {:.2}", s.repeat_penalty);
                    eprintln!("  \x1b[1;36m6\x1b[0m  repeat_last_n: {}", s.repeat_last_n);
                    eprintln!("  \x1b[1;36m7\x1b[0m  mirostat: {} (0 off, 1 v1, 2 v2)", s.mirostat);
                    eprintln!("  \x1b[1;36m8\x1b[0m  seed: {}", if s.seed == 0 { "aleatoria".to_string() } else { s.seed.to_string() });
                    eprintln!("  \x1b[1;36m9\x1b[0m  Volver");
                    let Some(o) = crate::menu::read_line("Opcion [9]: ") else { return cfg };
                    match o.trim() {
                        "1" => {
                            let v = crate::menu::read_line("temperature (0 = avido): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<f32>() {
                                s.temperature = x.max(0.0);
                            }
                        }
                        "2" => {
                            let v = crate::menu::read_line("top_p (0-1): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<f32>() {
                                s.top_p = x.clamp(0.0, 1.0);
                            }
                        }
                        "3" => {
                            let v = crate::menu::read_line("top_k (0 = sin limite): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<usize>() {
                                s.top_k = x;
                            }
                        }
                        "4" => {
                            let v = crate::menu::read_line("min_p (0-1): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<f32>() {
                                s.min_p = x.clamp(0.0, 1.0);
                            }
                        }
                        "5" => {
                            let v = crate::menu::read_line("repeat_penalty (1 = sin penalizacion): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<f32>() {
                                s.repeat_penalty = x.max(0.0);
                            }
                        }
                        "6" => {
                            let v = crate::menu::read_line("repeat_last_n tokens (0 = desactivar): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<usize>() {
                                s.repeat_last_n = x;
                            }
                        }
                        "7" => {
                            let v = crate::menu::read_line("mirostat (0 off, 1 v1, 2 v2): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<u8>() {
                                s.mirostat = x.min(2);
                            }
                        }
                        "8" => {
                            let v = crate::menu::read_line("seed (0 = aleatoria): ").unwrap_or_default();
                            if let Ok(x) = v.trim().parse::<u64>() {
                                s.seed = x;
                            }
                        }
                        _ => break,
                    }
                    cfg.sampler = Some(s.clone());
                    conf.set_agent_cfg(model, &cfg).ok();
                }
            }
            "5" => {
                if let Some(s) = &saved { cfg = s.clone(); } else { eprintln!("\x1b[33m(no hay configuracion guardada para este modelo)\x1b[0m"); }
            }
            _ => return cfg,
        }
    }
}

pub struct AgentOpts {
    pub think: Option<bool>,
    pub max_tokens: usize,
    pub quiet: bool,
    pub auto: bool,
    pub system: Option<String>,
    /// Pasos maximos de herramientas por turno.
    pub max_steps: usize,
}

/// Modelo ya cargado, listo para sustituir al actual sin reiniciar el agente.
/// Lo construye quien llama a `run` (main), porque sabe resolver rutas y leer la
/// configuracion guardada de cada modelo.
pub struct LoadedModel {
    pub engine: Engine,
    pub sampler: SamplerCfg,
    pub stops: Vec<String>,
    pub system: Option<String>,
    pub max_tokens: usize,
    pub max_steps: usize,
}

/// Estilo de llamada a herramientas segun la plantilla del modelo.
fn style_of(engine: &Engine) -> Style {
    if engine.template == crate::chat::Template::Ifm {
        Style::Ifm
    } else if engine.xml_tools {
        Style::Xml
    } else {
        Style::Hermes
    }
}

/// Tokens de parada: los del modelo mas los cierres de su formato de herramientas.
fn stop_tokens(style: Style, base: &[String]) -> Vec<String> {
    let mut v = base.to_vec();
    match style {
        Style::Hermes | Style::Xml => v.extend(["</tool_call>".to_string(), "<tool_response>".to_string()]),
        Style::Ifm => v.extend(["</ifm|tool_call>".to_string(), "</ifm|tool_calls>".to_string()]),
    }
    v
}

fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    // dias civiles desde 1970-01-01 (algoritmo de H. Hinnant)
    let z = (secs / 86400) as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

const TOOLS: &[(&str, &str, &[(&str, &str, bool)])] = &[
    ("list_dir", "List the files in a folder (with sizes). Start here when exploring a project.", &[("path", "folder path, '.' for the working directory", true)]),
    ("find_files", "Find files by name or glob under a folder (like find). Use it to locate a file before reading it, instead of listing everything.", &[("pattern", "file name or glob, e.g. '*.rs', 'main', 'package.json'", true), ("path", "folder to search, '.' for the working directory", false), ("limit", "max results, default 100", false)]),
    ("read_file", "Read PART of a text file (not the whole file unless it is small). Large files are paginated: use start/limit to read only the lines you need. numbers=true adds line numbers, useful before edit_lines.", &[("path", "file path", true), ("start", "first line, 1-based (default 1)", false), ("limit", "how many lines, default 150 (max 400)", false), ("numbers", "true to prefix each line with its line number", false), ("max_chars", "max characters to return (default 8000, max 9000)", false)]),
    ("search_files", "Search for text or a regular expression INSIDE files (like grep -rn). Use it before reading whole files. Returns file:line: text and can show context lines.", &[("pattern", "text or regex to search for", true), ("path", "folder or file to search, '.' for the working directory", false), ("include", "only files matching this glob, e.g. '*.rs'", false), ("context", "lines of context around each match (default 0)", false), ("limit", "max output lines, default 120", false), ("ignore_case", "true for case-insensitive search", false)]),
    ("write_file", "Create a file or replace it completely with the given content. Use it only for new files or full rewrites. The content must be the COMPLETE file: never use placeholders like '...' or '// rest of the code'.", &[("path", "file path", true), ("content", "complete text content of the file", true)]),
    ("edit_file", "Replace one exact fragment of an existing file with new text. Best for small, unique changes. old_text must be copied exactly from read_file output (same spaces and line breaks) and appear only once in the file.", &[("path", "file path", true), ("old_text", "exact text currently in the file", true), ("new_text", "text that replaces it", true)]),
    ("edit_lines", "Replace an inclusive range of lines (1-based) with new_text. Read the range with read_file numbers=true first. An empty new_text deletes those lines. Use it for larger line-based changes without rewriting the whole file.", &[("path", "file path", true), ("start", "first line to replace, 1-based", true), ("end", "last line to replace, inclusive", true), ("new_text", "replacement text (may be several lines; empty deletes them)", true)]),
    ("insert_lines", "Insert text after a given line without touching the rest of the file (after=0 inserts at the beginning).", &[("path", "file path", true), ("after", "line number after which to insert (0 = before the first line)", true), ("text", "text to insert (may be several lines)", true)]),
    ("append_file", "Append text to the end of a file, creating it if it does not exist. Useful for logs and notes.", &[("path", "file path", true), ("content", "text to append", true)]),
    ("check_file", "Check a file for errors after writing it: syntax of Python, JavaScript, JSON and shell scripts; for HTML, the JavaScript inside <script> tags and missing local files (images, sounds, scripts, styles) it references.", &[("path", "file path", true)]),
    ("run_command", "Run a bash command in the working directory: git, builds, tests, running scripts, installing, moving files. Read-only and build/test commands run without asking; others may ask the user for confirmation. Output is capped: use head/tail/grep for big output.", &[("command", "bash command line", true)]),
    ("http_request", "Send an HTTP request (GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS) and return the status, content type, size and at most max_chars of the body from an optional offset. Identical repeated responses are not repeated. For HTML APIs start with a small max_chars and grep the body; never dump a full page into the context.", &[("method", "HTTP method, e.g. GET, POST, PUT, PATCH, DELETE, HEAD", true), ("url", "full URL starting with http:// or https://", true), ("headers", "optional JSON object of request headers, e.g. {\"Content-Type\": \"application/json\"}", false), ("body", "optional request body as text", false), ("max_chars", "max body characters to return, default 4000 (max 9000)", false), ("offset", "character offset to continue reading the same body (default 0)", false)]),
    ("web_search", "Search the internet. Use this for free-text search queries; if you already have a full URL, use the fetch_url tool instead. Returns titles, URLs and snippets.", &[("query", "search terms", true)]),
    ("fetch_url", "Download a web page and return its readable text in chunks. Use max_chars/offset to read more only if needed; huge pages are never returned whole.", &[("url", "full URL starting with http:// or https://", true), ("max_chars", "max characters to return, default 6000 (max 9000)", false), ("offset", "character offset to continue reading (default 0)", false)]),
];

/// Formato de llamada a herramientas que espera cada familia de modelos.
#[derive(Clone, Copy, PartialEq)]
enum Style {
    /// `<tool_call>{json}</tool_call>`; respuesta en un turno de usuario `<tool_response>` (Qwen, Hermes...)
    Hermes,
    /// `<tool_call><function=nombre><parameter=k>valor</parameter></function></tool_call>` (Qwen3.5, Qwen3-Coder)
    Xml,
    /// `<ifm|tool_calls><ifm|tool_call>nombre <ifm|arg_key>..</ifm|arg_key><ifm|arg_value>..</ifm|arg_value>`; respuesta con rol `tool`
    Ifm,
}

/// Marca con la que el modelo declara terminado un objetivo (/goal).
const GOAL_DONE: &str = "GOAL COMPLETE";

/// Vista rapida de la carpeta de trabajo para el prompt de sistema.
fn workspace_snapshot() -> String {
    let Ok(rd) = std::fs::read_dir(".") else { return "(no se puede leer la carpeta)".into() };
    let mut v: Vec<String> = rd
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name() != ".git")
        .map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            match e.metadata() {
                Ok(m) if m.is_dir() => format!("{n}/"),
                Ok(m) => format!("{n} ({} bytes)", m.len()),
                Err(_) => n,
            }
        })
        .collect();
    v.sort();
    let total = v.len();
    v.truncate(60);
    let mut s = if v.is_empty() { "(empty folder)".to_string() } else { v.join("\n") };
    if total > 60 {
        s += &format!("\n... and {} more", total - 60);
    }
    if std::path::Path::new(".git").exists() {
        s += "\n(this folder is a git repository)";
    }
    s
}

fn intro(extra: Option<&str>, goal: Option<&str>) -> String {
    let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| ".".into());
    let mut s = format!(
        "You are Cardinal, an autonomous software-engineering agent running on the user's Linux computer. You have tools to list, read, search, write, edit and check files, run shell commands, search the internet and read web pages.\n\
         Current date: {}. Working directory: {cwd}.\n\
         \n# Files in the working directory\n{}\n\
         \n# Rules\n\
         1. You already have permission to use every tool. NEVER ask the user for permission to explore, read files or run commands, and never ask them to paste file contents: read the files yourself.\n\
         2. Do not ask clarifying questions that the files can answer. When the request is vague (\"complete the project\", \"fix it\"), inspect the files, decide what is missing or broken, and do it.\n\
         3. Act, don't announce. If you say you will do something, call the tool in that same reply. A reply without a tool call ends your turn, so only write a reply without a tool call when the whole task is finished (or truly impossible).\n\
         4. Inspect intelligently to keep the context small: use list_dir, find_files and search_files to locate what matters, then read ONLY the relevant range with read_file (start/limit). Never assume you need a whole file or a whole web page.\n\
         5. Work in this loop until the task is done: explore (list_dir, find_files, search_files, read_file in ranges) -> change (edit_file for a unique fragment, edit_lines for line ranges, insert_lines/append_file for additions, write_file for new files or full rewrites) -> verify (check_file, run tests or the program with run_command) -> fix any error you find -> verify again. Before editing, read the exact region you will change (read_file with numbers=true for edit_lines).\n\
         6. When you write a file, write the complete, working content. Never leave placeholders, TODOs or '...'. If the code references files that do not exist (images, sounds), either create them or change the code so it works without them (for example draw with canvas or CSS).\n\
         7. Base everything on real tool results. Never invent file contents, command output or facts. If a tool returns an error, read it, fix the cause and try again with a different approach; do not repeat the same failing call.\n\
         8. Do not delete the user's work or run destructive commands (rm -rf, git reset --hard, git clean, dd, mkfs, sudo...) unless the user explicitly asked.\n\
         9. Tool output is capped on purpose. If it says it was truncated or that more lines/characters exist, ask for the next range (read_file start=..., fetch_url offset=..., http_request offset=..., or run_command with head/tail/grep); do not repeat the same call. For web pages start with a small max_chars. If a site keeps returning the same body for different routes (typical of a SPA returning index.html), stop probing routes blindly and look for real API endpoints, JS bundles or use run_command with curl and grep/head.\n\
         10. Your final answer (in the user's language) says briefly what you changed, in which files, and how you verified it.",
        today(),
        workspace_snapshot()
    );
    if let Some(g) = goal {
        s += &format!(
            "\n\n# Current goal\n{g}\nWork autonomously toward this goal with tools, step after step, without waiting for the user. Only when the goal is fully achieved and verified, end your final answer with the exact line: {GOAL_DONE}"
        );
    }
    if let Some(e) = extra {
        s += "\n\n";
        s += e;
    }
    s
}

fn tools_json() -> Vec<String> {
    TOOLS
        .iter()
        .map(|(n, d, ps)| {
            let props: Vec<String> = ps.iter().map(|(k, pd, _)| format!("\"{k}\": {{\"type\": \"string\", \"description\": {}}}", Json::from(pd.to_string()).dump())).collect();
            let req: Vec<String> = ps.iter().filter(|(_, _, required)| *required).map(|(k, _, _)| format!("\"{k}\"")).collect();
            format!(
                "{{\"type\": \"function\", \"function\": {{\"name\": \"{n}\", \"description\": {}, \"parameters\": {{\"type\": \"object\", \"properties\": {{{}}}, \"required\": [{}]}}}}}}",
                Json::from(d.to_string()).dump(),
                props.join(", "),
                req.join(", ")
            )
        })
        .collect()
}

fn system_prompt(style: Style, extra: Option<&str>, goal: Option<&str>) -> String {
    match style {
        Style::Hermes => {
            let mut s = intro(extra, goal);
            s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
            for t in tools_json() {
                s += "\n";
                s += &t;
            }
            s += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
            s
        }
        Style::Xml => {
            // mismo texto que la plantilla oficial de Qwen3.5 cuando se pasan herramientas
            let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for t in tools_json() {
                s += "\n";
                s += &t;
            }
            s += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- Parameter values are written as plain text (file contents exactly as they should be saved, without escaping)\n</IMPORTANT>\n\n";
            s += &intro(extra, goal);
            s
        }
        Style::Ifm => {
            let mut s = String::from("# Tools\nYou may call one or more tools to assist with the user query.\n\nAvailable tools are:\n\n<ifm|tools>");
            for (n, d, ps) in TOOLS {
                s += &format!("\n## {n}\n{d}\n\n**Parameters**");
                for (k, pd, required) in ps.iter() {
                    s += &format!("\n- `{k}` *(string, {})* - {pd}", if *required { "required" } else { "optional" });
                }
            }
            s += "\n</ifm|tools>\n\nWhen calling tools, you MUST follow the tool-call format below:\n\n";
            s += "Wrap all tool calls in a single <ifm|tool_calls></ifm|tool_calls> block. For each call, write the function name at the start of <ifm|tool_call>, followed by paired <ifm|arg_key> and <ifm|arg_value> tags for each argument:\n\n<ifm|tool_calls>\n<ifm|tool_call>$FUNCTION_NAME\n<ifm|arg_key>$PARAMETER_NAME</ifm|arg_key>\n<ifm|arg_value>$PARAMETER_VALUE</ifm|arg_value>\n...\n</ifm|tool_call>\n</ifm|tool_calls>\n\nString and scalar parameters should be written as plain text. Array and object parameters should be written as JSON literals.";
            s += "\n\n";
            s += &intro(extra, goal);
            s
        }
    }
}

// ------------------------------------------------------------------ utilidades

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n[... recortado, {} caracteres en total]", &s[..end], s.len())
}

// ------------------------------------------------------- politica de comandos

/// Que comandos puede ejecutar el agente sin preguntar. El resto pide confirmacion;
/// `/auto` lo aprueba todo. Los de solo lectura nunca modifican nada; los de
/// "workspace" son compilaciones/pruebas que escriben como mucho artefactos del
/// propio proyecto (target/, node_modules temporales, etc.).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Trust {
    ReadOnly,
    Workspace,
    Ask,
}

fn looks_destructive(cmd: &str) -> bool {
    let c = format!(" {} ", cmd.to_ascii_lowercase());
    [" rm ", " rmdir ", " mv ", " cp ", " dd ", " mkfs", " chmod ", " chown ", " truncate ", " shred ",
     " git reset", " git clean", " git checkout", " git restore", " git revert", " git push", " git stash drop",
     " kill", " pkill", " killall", " shutdown", " reboot", " systemctl", " sudo ", " su ", " doas "]
        .iter()
        .any(|p| c.contains(p))
}

/// Clasifica una linea de shell. Rechaza redirecciones, sustituciones y comandos
/// encadenados con `&` suelto; los separadores `;`, `&&` y `|` se clasifican por su
/// peor tramo.
fn classify_command(cmd: &str) -> Trust {
    let c = cmd.trim();
    if c.is_empty() || c.contains('`') || c.contains("$(") || c.contains("${") || c.contains('\n') || c.contains('>') || c.contains('<') {
        return Trust::Ask;
    }
    if c.replace("&&", "").contains('&') {
        return Trust::Ask;
    }
    let mut worst = Trust::ReadOnly;
    for seg in c.split([';', '|']).flat_map(|s| s.split("&&")) {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        worst = worst.max(classify_segment(seg));
        if worst == Trust::Ask {
            break;
        }
    }
    worst
}

fn classify_segment(seg: &str) -> Trust {
    let mut it = seg.split_whitespace();
    let Some(head) = it.next() else { return Trust::ReadOnly };
    if head.contains('=') && !head.starts_with('-') {
        return Trust::Ask; // VAR=valor comando ...
    }
    let name = head.rsplit('/').next().unwrap_or(head);
    let args: Vec<&str> = it.collect();
    if name == "cd" {
        return Trust::ReadOnly;
    }
    match name {
        "ls" | "dir" | "pwd" | "cat" | "head" | "tail" | "wc" | "grep" | "egrep" | "fgrep" | "rg" | "ag"
        | "tree" | "file" | "stat" | "du" | "df" | "uname" | "whoami" | "id" | "hostname" | "date"
        | "uptime" | "free" | "which" | "whereis" | "type" | "echo" | "printf" | "cut" | "sort" | "uniq"
        | "tr" | "diff" | "cmp" | "jq" | "yq" | "xxd" | "od" | "md5sum" | "sha1sum" | "sha256sum"
        | "realpath" | "readlink" | "basename" | "dirname" | "nl" | "comm" | "paste" | "join" | "tac" => Trust::ReadOnly,
        "sed" => Trust::ReadOnly, // sin redirecciones no puede escribir
        "awk" | "gawk" | "mawk" => {
            if args.iter().any(|a| a.contains("system(")) { Trust::Ask } else { Trust::ReadOnly }
        }
        "find" => {
            if args.iter().any(|a| matches!(*a, "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir" | "-fprint" | "-fprint0" | "-fprintf" | "-fls")) {
                Trust::Ask
            } else {
                Trust::ReadOnly
            }
        }
        "git" => classify_git(&args),
        "cargo" => classify_cargo(&args),
        "make" | "ninja" | "ctest" => Trust::Workspace,
        "cmake" => if args.first().is_some_and(|a| *a == "--build") { Trust::Workspace } else { Trust::Ask },
        "go" => match args.first().copied() {
            Some("test" | "build" | "vet") => Trust::Workspace,
            _ => Trust::Ask,
        },
        "pytest" | "py.test" | "tox" | "nox" => Trust::Workspace,
        "python" | "python3" => match (args.first().copied(), args.get(1).copied()) {
            (Some("-m"), Some("pytest" | "unittest" | "mypy" | "ruff")) => Trust::Workspace,
            _ => Trust::Ask,
        },
        "npm" | "pnpm" | "yarn" | "bun" => classify_node_tool(&args),
        "tsc" => if args.iter().any(|a| *a == "--noEmit" || *a == "--noemit") { Trust::Workspace } else { Trust::Ask },
        "eslint" | "ruff" | "flake8" | "mypy" | "shellcheck" | "rubocop" | "phpcs" => Trust::Workspace,
        "black" | "prettier" | "rustfmt" | "gofmt" => {
            if args.iter().any(|a| *a == "--check" || *a == "--diff" || *a == "-l" || *a == "-d") { Trust::Workspace } else { Trust::Ask }
        }
        "dotnet" => match args.first().copied() {
            Some("test" | "build" | "restore") => Trust::Workspace,
            _ => Trust::Ask,
        },
        "mvn" | "gradle" => match args.first().copied() {
            Some("test" | "check" | "compile" | "verify") => Trust::Workspace,
            _ => Trust::Ask,
        },
        "rspec" | "phpunit" => Trust::Workspace,
        _ => Trust::Ask,
    }
}

fn classify_git(args: &[&str]) -> Trust {
    let sub = args.first().copied().unwrap_or("");
    match sub {
        "status" | "log" | "diff" | "show" | "rev-parse" | "ls-files" | "ls-tree" | "blame" | "describe"
        | "shortlog" | "reflog" | "grep" | "show-ref" | "cat-file" | "whatchanged" | "count-objects" | "fsck" => Trust::ReadOnly,
        "branch" | "tag" => {
            if args[1..].iter().any(|a| !a.starts_with('-')) { Trust::Ask } else { Trust::ReadOnly }
        }
        "remote" => {
            if matches!(args.get(1).copied(), Some("add" | "remove" | "rm" | "set-url" | "rename" | "prune")) { Trust::Ask } else { Trust::ReadOnly }
        }
        "config" => {
            if args.iter().any(|a| matches!(*a, "--get" | "--get-all" | "--list" | "-l")) { Trust::ReadOnly } else { Trust::Ask }
        }
        "stash" => {
            if matches!(args.get(1).copied(), Some("list" | "show")) { Trust::ReadOnly } else { Trust::Ask }
        }
        "worktree" => {
            if matches!(args.get(1).copied(), Some("list")) { Trust::ReadOnly } else { Trust::Ask }
        }
        "submodule" => {
            if matches!(args.get(1).copied(), Some("status" | "summary")) { Trust::ReadOnly } else { Trust::Ask }
        }
        _ => Trust::Ask,
    }
}

fn classify_cargo(args: &[&str]) -> Trust {
    match args.first().copied() {
        Some("build" | "check" | "test" | "clippy" | "bench" | "metadata" | "tree" | "doc" | "nextest" | "audit" | "rustc") => Trust::Workspace,
        Some("fmt") => {
            if args.iter().any(|a| *a == "--check") { Trust::Workspace } else { Trust::Ask }
        }
        _ => Trust::Ask,
    }
}

fn classify_node_tool(args: &[&str]) -> Trust {
    match args.first().copied() {
        Some("test") => Trust::Workspace,
        Some("run" | "exec") => match args.get(1).copied() {
            Some("test" | "check" | "lint" | "typecheck" | "build" | "tsc" | "eslint" | "vitest" | "jest") => Trust::Workspace,
            _ => Trust::Ask,
        },
        _ => Trust::Ask,
    }
}

/// Cantidad de tokens: "16000", "16k", "1m".
fn parse_amount(s: &str) -> Option<usize> {
    let s = s.trim().to_ascii_lowercase();
    let (num, mult) = if let Some(n) = s.strip_suffix('k') {
        (n, 1000.0)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 1_000_000.0)
    } else {
        (s.as_str(), 1.0)
    };
    num.trim().parse::<f64>().ok().filter(|v| *v > 0.0).map(|v| (v * mult) as usize)
}

// ------------------------------------------------------------ compactado

const COMPACT_SYS: &str = "You compress a coding-agent conversation into a handoff summary. Preserve the user's goal and intent, decisions and constraints, files inspected or changed (exact paths), commands run with their key results or errors, and pending work. Be concise and factual; never invent details. Keep exact paths, commands and identifiers. Write in the same language as the conversation. Output only the summary, with short headings and bullets.";

fn strip_think(s: &str) -> String {
    let mut out = s.to_string();
    for (open, close) in [("<think", "</think>"), ("<ifm|think", "</ifm|think>")] {
        while let Some(a) = out.find(open) {
            match out[a..].find(close) {
                Some(b) => {
                    let end = a + b + close.len();
                    out.replace_range(a..end, "");
                }
                None => {
                    out.truncate(a);
                    break;
                }
            }
        }
    }
    out.trim().to_string()
}

/// Quita los bloques de llamada a herramienta de una respuesta (para guardarla como
/// texto final cuando ya no se permiten mas herramientas).
fn strip_tool_call(s: &str) -> String {
    let mut out = s.to_string();
    for (open, close) in [("<tool_call>", "</tool_call>"), ("<ifm|tool_calls>", "</ifm|tool_calls>"), ("<ifm|tool_call>", "</ifm|tool_call>")] {
        while let Some(a) = out.find(open) {
            match out[a..].find(close) {
                Some(b) => {
                    let end = a + b + close.len();
                    out.replace_range(a..end, "");
                }
                None => {
                    out.truncate(a);
                    break;
                }
            }
        }
    }
    if let Some(a) = out.find("<function=") {
        out.truncate(a);
    }
    out.trim().to_string()
}

fn estimate_history(engine: &Engine, history: &[Message]) -> usize {
    let text = engine.template.render(history, Some(false), "");
    engine.tok.encode(&text, true, true).len()
}

/// Parte la conversacion en trozos que quepan en el contexto del resumen.
fn split_history(history: &[Message], budget_tokens: usize) -> Vec<String> {
    let max_chars = budget_tokens.saturating_mul(3).max(2000);
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for m in history {
        let mut text = format!("### {}\n{}\n\n", m.role, m.content.trim());
        if text.chars().count() > max_chars {
            text = truncate(&text, max_chars);
        }
        if !cur.is_empty() && cur.chars().count() + text.chars().count() > max_chars {
            chunks.push(std::mem::take(&mut cur));
        }
        cur.push_str(&text);
    }
    if !cur.trim().is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn summarize(engine: &mut Engine, sampler: &SamplerCfg, user: &str, max_tokens: usize) -> Result<String, String> {
    let msgs = [
        Message { role: "system".into(), content: COMPACT_SYS.to_string() },
        Message { role: "user".into(), content: user.to_string() },
    ];
    let text = engine.template.render(&msgs, Some(false), "");
    let prompt = engine.tok.encode(&text, true, true);
    let mut cfg = sampler.clone();
    cfg.temperature = 0.2;
    cfg.top_k = 20;
    cfg.top_p = 0.9;
    cfg.repeat_penalty = 1.05;
    let mut out = String::new();
    engine.generate(GenRequest { prompt, max_tokens, sampler: cfg, stop: vec![] }, &mut |t| {
        out += t;
        !crate::tui::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed)
    });
    let s = strip_think(&out);
    if s.is_empty() {
        Err("el modelo no devolvio resumen".into())
    } else {
        Ok(s)
    }
}

/// Resume la conversacion y conserva los mensajes recientes, dejando el historial
/// en torno a `target` tokens. Devuelve (tokens antes, tokens despues).
fn compact_history(engine: &mut Engine, history: &mut Vec<Message>, system: &Message, target: usize, sampler: &SamplerCfg) -> Result<(usize, usize), String> {
    if history.len() <= 2 {
        return Err("no hay suficiente conversacion para compactar".into());
    }
    let before = estimate_history(engine, history);
    let original = history.clone();
    let ctx = engine.st.ctx;
    let hi = ctx.saturating_sub(256).max(512);
    let target = target.clamp(512.min(hi), hi);
    let out_tokens = (target / 4).clamp(128, 1024);
    let chunks = split_history(&history[1..], (ctx / 2).max(512));
    if chunks.is_empty() {
        return Err("no hay nada que resumir".into());
    }
    let mut acc = String::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if chunks.len() > 1 {
            eprintln!("\x1b[2m(compactando {}/{})\x1b[0m", i + 1, chunks.len());
        }
        let user = if acc.is_empty() {
            format!("Conversation to summarize:\n\n{chunk}")
        } else {
            format!("Summary so far:\n\n{acc}\n\nNew conversation to merge into the summary:\n\n{chunk}")
        };
        acc = summarize(engine, sampler, &user, out_tokens)?;
        if crate::tui::INTERRUPT.swap(false, std::sync::atomic::Ordering::Relaxed) {
            return Err("interrumpido".into());
        }
    }
    // conservar el tramo reciente que quepa junto al resumen
    let mut keep: Vec<Message> = Vec::new();
    let mut used = acc.chars().count() / 4 + 8;
    let recent_budget = target.saturating_sub(used).max(target / 2);
    for m in history[1..].iter().rev() {
        let t = m.content.chars().count() / 4 + 8;
        if !keep.is_empty() && used + t > recent_budget {
            break;
        }
        used += t;
        keep.push(m.clone());
    }
    keep.reverse();
    if let Some(p) = keep.iter().position(|m| m.role == "user" && !m.content.starts_with("<tool_response>")) {
        keep.drain(..p);
    }
    let summary = Message {
        role: "user".into(),
        content: format!("[Resumen de la conversacion anterior; continua desde aqui]\n\n{acc}"),
    };
    // Solo sustituir el historial si de verdad reduce el contexto.
    loop {
        let mut cand = Vec::with_capacity(2 + keep.len());
        cand.push(system.clone());
        cand.push(summary.clone());
        cand.extend(keep.iter().cloned());
        let after = estimate_history(engine, &cand);
        if after < before {
            *history = cand;
            return Ok((before, after));
        }
        if keep.is_empty() {
            *history = original;
            return Err("la conversacion ya es mas corta que su resumen; no se compacta".into());
        }
        keep.remove(0);
        while keep.first().is_some_and(|m| m.role != "user" || m.content.starts_with("<tool_response>")) {
            keep.remove(0);
        }
    }
}

fn url_encode(s: &str) -> String {
    let mut o = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => o.push(b as char),
            b' ' => o.push('+'),
            _ => o += &format!("%{b:02X}"),
        }
    }
    o
}

fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut o = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                o.push(v);
                i += 3;
                continue;
            }
        }
        o.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&o).into_owned()
}

fn decode_entities(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        o += &rest[..p];
        rest = &rest[p..];
        let end = rest.as_bytes().iter().take(12).position(|&c| c == b';');
        let Some(e) = end else {
            o.push('&');
            rest = &rest[1..];
            continue;
        };
        let ent = &rest[1..e];
        let rep = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ if ent.starts_with("#x") || ent.starts_with("#X") => u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32),
            _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
            _ => None,
        };
        match rep {
            Some(c) => {
                o.push(c);
                rest = &rest[e + 1..];
            }
            None => {
                o.push('&');
                rest = &rest[1..];
            }
        }
    }
    o += rest;
    o
}

/// HTML -> texto legible: quita script/style/etiquetas y comprime espacios.
fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::new();
    let mut i = 0;
    let b = html.as_bytes();
    while i < b.len() {
        if b[i] == b'<' {
            // bloques cuyo contenido se descarta
            let mut skipped = false;
            for tag in ["script", "style", "noscript", "svg", "head"] {
                if lower[i + 1..].starts_with(tag) {
                    let close = format!("</{tag}");
                    i = match lower[i..].find(&close) {
                        Some(p) => i + p + close.len(),
                        None => b.len(),
                    };
                    skipped = true;
                    break;
                }
            }
            if !skipped {
                let block = ["p", "/p", "br", "div", "/div", "li", "h1", "h2", "h3", "h4", "tr", "/tr", "/h1", "/h2", "/h3", "/li"]
                    .iter()
                    .any(|t| lower[i + 1..].starts_with(t) && lower.get(i + 1 + t.len()..).is_some_and(|r| r.starts_with(|c: char| c == '>' || c == ' ' || c == '/')));
                if block {
                    out.push('\n');
                }
            }
            match html[i..].find('>') {
                Some(p) if !skipped => i += p + 1,
                None if !skipped => break,
                _ => {
                    if let Some(p) = html[i..].find('>') {
                        i += p + 1;
                    }
                }
            }
        } else {
            let next = html[i..].find('<').map(|p| i + p).unwrap_or(b.len());
            out += &html[i..next];
            i = next;
        }
    }
    let text = decode_entities(&out);
    let mut res = String::new();
    let mut blank = 0;
    for line in text.lines() {
        let l = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if l.is_empty() {
            blank += 1;
            if blank == 1 && !res.is_empty() {
                res.push('\n');
            }
        } else {
            blank = 0;
            res += &l;
            res.push('\n');
        }
    }
    res.trim().to_string()
}

fn expand_path(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(h) = std::env::var("HOME") {
            return PathBuf::from(h).join(rest);
        }
    }
    PathBuf::from(p)
}

/// Ejecuta un proceso con limite de tiempo y devuelve (codigo, stdout+stderr).
fn run_capture(mut cmd: Command, timeout: Duration, max: usize) -> Result<(i32, String), String> {
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    let mut so = child.stdout.take().unwrap();
    let mut se = child.stderr.take().unwrap();
    let h1 = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = so.by_ref().take(8 << 20).read_to_end(&mut v);
        v
    });
    let h2 = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = se.by_ref().take(1 << 20).read_to_end(&mut v);
        v
    });
    let t0 = Instant::now();
    let code = loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(s) => break s.code().unwrap_or(-1),
            None if t0.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("tiempo agotado ({} s)", timeout.as_secs()));
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    let mut out = h1.join().unwrap_or_default();
    let err = h2.join().unwrap_or_default();
    if !err.is_empty() {
        if !out.is_empty() {
            out.push(b'\n');
        }
        out.extend_from_slice(&err);
    }
    Ok((code, truncate(&String::from_utf8_lossy(&out), max)))
}

/// GET que devuelve (codigo HTTP, cuerpo). No falla con 4xx/5xx: el cuerpo se
/// inspecciona para distinguir "sin resultados" de un bloqueo anti-bots.
fn curl_status(url: &str, headers: &[String], timeout_s: u64) -> Result<(u16, String), String> {
    let mut c = Command::new("curl");
    c.args(["-sS", "-L", "--compressed", "--max-time", &timeout_s.to_string(), "-A", UA, "-w", "\n%{http_code}"]);
    for h in headers {
        c.args(["-H", h]);
    }
    c.arg(url);
    let (code, out) = run_capture(c, Duration::from_secs(timeout_s + 5), 4 << 20)?;
    if code != 0 {
        return Err(format!("curl fallo ({code}): {}", out.trim()));
    }
    let (body, status) = match out.rfind('\n') {
        Some(p) => (&out[..p], out[p + 1..].trim()),
        None => (out.as_str(), ""),
    };
    Ok((status.parse::<u16>().unwrap_or(0), body.to_string()))
}

fn curl(url: &str, timeout_s: u64) -> Result<String, String> {
    Ok(curl_status(url, &[], timeout_s)?.1)
}

// ------------------------------------------------------------------ herramientas

fn curl_h(url: &str, headers: &[String], timeout_s: u64) -> Result<String, String> {
    let mut c = Command::new("curl");
    c.args(["-sS", "-L", "--compressed", "--max-time", &timeout_s.to_string(), "-A", UA]);
    for h in headers {
        c.args(["-H", h]);
    }
    c.arg(url);
    let (code, out) = run_capture(c, Duration::from_secs(timeout_s + 5), 4 << 20)?;
    if code != 0 {
        return Err(format!("curl fallo ({code}): {}", out.trim()));
    }
    Ok(out)
}

fn fmt_results(items: &[(String, String, String)]) -> String {
    let mut s = String::new();
    for (i, (t, u, d)) in items.iter().enumerate() {
        s += &format!("{}. {}\n   {}\n   {}\n", i + 1, t, u, d);
    }
    s
}

/// base64url sin dependencias (para las URLs de redireccion de Bing).
fn b64url_decode(s: &str) -> Option<String> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a') as u32 + 26,
            b'0'..=b'9' => (c - b'0') as u32 + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            _ => return None,
        })
    }
    let mut out = Vec::new();
    let (mut buf, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        buf = (buf << 6) | val(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Bing envuelve los enlaces en `bing.com/ck/a?...&u=a1<base64url>`.
fn bing_target(href: &str) -> String {
    if let Some(p) = href.find("u=a1") {
        let enc = href[p + 4..].split('&').next().unwrap_or("");
        if let Some(t) = b64url_decode(enc) {
            if t.starts_with("http://") || t.starts_with("https://") {
                return t;
            }
        }
    }
    href.to_string()
}

/// Extrae los resultados de la pagina HTML de Bing (`<li class="b_algo">`).
fn parse_bing(html: &str) -> Vec<(String, String, String)> {
    let mut res = Vec::new();
    for block in html.split("class=\"b_algo\"").skip(1) {
        let Some(h2) = block.find("<h2") else { continue };
        let Some(hp) = block[h2..].find("href=\"") else { continue };
        let hs = h2 + hp + 6;
        let Some(he) = block[hs..].find('"') else { continue };
        let url = bing_target(&decode_entities(&block[hs..hs + he]));
        if !(url.starts_with("http://") || url.starts_with("https://")) || url.contains("bing.com/ck/a") {
            continue;
        }
        let Some(gt) = block[hs + he..].find('>') else { continue };
        let ts = hs + he + gt + 1;
        let Some(te) = block[ts..].find("</a>") else { continue };
        let title = html_to_text(&block[ts..ts + te]);
        let snippet = block[ts + te..]
            .find("<p")
            .and_then(|p| {
                let p = ts + te + p;
                let gt = block[p..].find('>')? + p + 1;
                let end = block[gt..].find("</p>")? + gt;
                Some(html_to_text(&block[gt..end]))
            })
            .unwrap_or_default();
        // Bing anade su enlace "Mas informacion" al final del fragmento.
        let snippet = snippet.replace("Más información", "").replace("Read more", "").trim().to_string();
        if title.is_empty() && snippet.is_empty() {
            continue;
        }
        res.push((title, url, snippet));
        if res.len() == 10 {
            break;
        }
    }
    res
}

/// Busqueda web en Bing (sin clave). Es el motor principal por defecto.
fn search_bing(q: &str) -> Result<Vec<(String, String, String)>, String> {
    let url = format!("https://www.bing.com/search?q={}&count=10&setlang=es", url_encode(q));
    let (status, html) = curl_status(&url, &["Accept-Language: es-ES,es;q=0.9,en;q=0.8".into()], 20)?;
    if matches!(status, 202 | 403 | 429) {
        return Err(format!("Bing bloqueo la peticion (HTTP {status})"));
    }
    let res = parse_bing(&html);
    if res.is_empty() {
        let l = html.to_ascii_lowercase();
        if l.contains("captcha") || l.contains("unusual traffic") || l.contains("anomaly") {
            return Err("Bing pidio una verificacion anti-bots".into());
        }
    }
    Ok(res)
}

/// Extrae los resultados del HTML de DuckDuckGo (result__a / result__snippet).
fn parse_ddg(html: &str) -> Vec<(String, String, String)> {
    let mut res = Vec::new();
    for part in html.split("class=\"result__a\"").skip(1) {
        let Some(h) = part.find("href=\"") else { continue };
        let href = &part[h + 6..];
        let href = decode_entities(&href[..href.find('"').unwrap_or(0)]);
        let url = match href.find("uddg=") {
            Some(p) => url_decode(href[p + 5..].split('&').next().unwrap_or("")),
            None => href.clone(),
        };
        if url.contains("duckduckgo.com/y.js") || url.is_empty() {
            continue; // anuncios
        }
        let title = part.find('>').map(|p| &part[p + 1..]).and_then(|t| t.find("</a>").map(|e| &t[..e])).unwrap_or("");
        let snippet = part
            .find("class=\"result__snippet\"")
            .and_then(|p| part[p..].find('>').map(|q| &part[p + q + 1..]))
            .and_then(|t| t.find("</a>").map(|e| &t[..e]))
            .map(html_to_text)
            .unwrap_or_default();
        res.push((html_to_text(title), url, snippet));
        if res.len() == 8 {
            break;
        }
    }
    res
}

/// Pagina HTML de DuckDuckGo; su anti-bots responde 202 con un reto.
fn search_ddg(q: &str) -> Result<Vec<(String, String, String)>, String> {
    let (status, html) = curl_status(&format!("https://html.duckduckgo.com/html/?q={}", url_encode(q)), &[], 15)?;
    if matches!(status, 202 | 403 | 429) {
        return Err(format!("DuckDuckGo bloqueo la peticion (HTTP {status}, anti-bots)"));
    }
    let res = parse_ddg(&html);
    if res.is_empty() {
        let l = html.to_ascii_lowercase();
        if l.contains("anomaly") || l.contains("challenge") || l.contains("captcha") {
            return Err("DuckDuckGo pidio una verificacion anti-bots".into());
        }
    }
    Ok(res)
}

/// API instantanea de DuckDuckGo: util para definiciones y temas con ficha.
fn search_ddg_api(q: &str) -> Result<Vec<(String, String, String)>, String> {
    let j = Json::parse(&curl_h(
        &format!("https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1", url_encode(q)),
        &[],
        12,
    )?)?;
    fn topics(v: &Json, out: &mut Vec<(String, String, String)>) {
        for t in v.arr().unwrap_or(&[]) {
            let text = t.get("Text").and_then(|v| v.str()).unwrap_or("");
            let url = t.get("FirstURL").and_then(|v| v.str()).unwrap_or("");
            if !text.is_empty() && !url.is_empty() {
                out.push((text.chars().take(80).collect(), url.to_string(), text.to_string()));
            }
            if let Some(sub) = t.get("Topics") {
                topics(sub, out);
            }
        }
    }
    let mut res = Vec::new();
    let abs = j.get("AbstractText").and_then(|v| v.str()).unwrap_or("");
    if !abs.is_empty() {
        let heading = j.get("Heading").and_then(|v| v.str()).unwrap_or("DuckDuckGo");
        let url = j.get("AbstractURL").and_then(|v| v.str()).unwrap_or("");
        res.push((heading.to_string(), url.to_string(), abs.to_string()));
    }
    if let Some(rt) = j.get("RelatedTopics") {
        topics(rt, &mut res);
    }
    res.truncate(8);
    Ok(res)
}

/// API publica de busqueda de Wikipedia (idioma: CARDINAL_WIKI_LANG, por defecto en y es).
fn search_wiki(q: &str) -> Result<Vec<(String, String, String)>, String> {
    let langs = std::env::var("CARDINAL_WIKI_LANG").unwrap_or_else(|_| "en,es".into());
    let mut res = Vec::new();
    for lang in langs.split(',').map(str::trim).filter(|l| !l.is_empty()) {
        let url = format!("https://{lang}.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=4&srsearch={}", url_encode(q));
        let Ok(body) = curl_h(&url, &[], 12) else { continue };
        let Ok(j) = Json::parse(&body) else { continue };
        for r in j.get("query").and_then(|v| v.get("search")).and_then(|v| v.arr()).unwrap_or(&[]) {
            let t = r.get("title").and_then(|v| v.str()).unwrap_or("").to_string();
            let sn = r.get("snippet").and_then(|v| v.str()).map(html_to_text).unwrap_or_default();
            res.push((t.clone(), format!("https://{lang}.wikipedia.org/wiki/{}", url_encode(&t.replace(' ', "_"))), sn));
        }
    }
    Ok(res)
}

/// SearXNG propio (CARDINAL_SEARXNG=https://mi-instancia) con salida JSON.
fn search_searx(base: &str, q: &str) -> Result<Vec<(String, String, String)>, String> {
    let j = Json::parse(&curl_h(&format!("{}/search?q={}&format=json", base.trim_end_matches('/'), url_encode(q)), &[], 15)?)?;
    Ok(j.get("results")
        .and_then(|v| v.arr())
        .unwrap_or(&[])
        .iter()
        .take(8)
        .map(|r| {
            let f = |k| r.get(k).and_then(|v| v.str()).unwrap_or("").to_string();
            (f("title"), f("url"), f("content"))
        })
        .collect())
}

/// API oficial de Brave Search (BRAVE_API_KEY).
fn search_brave(key: &str, q: &str) -> Result<Vec<(String, String, String)>, String> {
    let j = Json::parse(&curl_h(
        &format!("https://api.search.brave.com/res/v1/web/search?q={}&count=8", url_encode(q)),
        &["Accept: application/json".into(), format!("X-Subscription-Token: {key}")],
        15,
    )?)?;
    Ok(j.get("web")
        .and_then(|w| w.get("results"))
        .and_then(|v| v.arr())
        .unwrap_or(&[])
        .iter()
        .map(|r| {
            let f = |k| r.get(k).and_then(|v| v.str()).map(html_to_text).unwrap_or_default();
            (f("title"), f("url"), f("description"))
        })
        .collect())
}

fn web_search(q: &str) -> Result<String, String> {
    if q.trim().is_empty() {
        return Err("falta \"query\"".into());
    }
    let mut errs = Vec::new();
    let mut tries: Vec<(&str, Box<dyn Fn() -> Result<Vec<(String, String, String)>, String>>)> = Vec::new();
    if let Ok(b) = std::env::var("CARDINAL_SEARXNG") {
        tries.push(("searxng", Box::new(move || search_searx(&b, q))));
    }
    if let Ok(k) = std::env::var("BRAVE_API_KEY") {
        tries.push(("brave", Box::new(move || search_brave(&k, q))));
    }
    // CARDINAL_SEARCH permite forzar un motor: bing (por defecto), ddg, wiki.
    let forced = std::env::var("CARDINAL_SEARCH").unwrap_or_default().to_ascii_lowercase();
    let order: &[(&str, fn(&str) -> Result<Vec<(String, String, String)>, String>)] = match forced.as_str() {
        "ddg" | "duckduckgo" => &[("duckduckgo", search_ddg), ("bing", search_bing), ("wikipedia", search_wiki)],
        "wiki" | "wikipedia" => &[("wikipedia", search_wiki), ("bing", search_bing), ("duckduckgo", search_ddg)],
        _ => &[("bing", search_bing), ("duckduckgo", search_ddg), ("ddg-api", search_ddg_api), ("wikipedia", search_wiki)],
    };
    for (name, f) in order {
        tries.push((name, Box::new(move || f(q))));
    }
    for (name, f) in &tries {
        match f() {
            Ok(v) if !v.is_empty() => {
                let note = if *name == "wikipedia" { "(resultados de Wikipedia; para datos recientes abre la pagina oficial con fetch_url)\n" } else { "" };
                return Ok(format!("{note}{}", fmt_results(&v)));
            }
            Ok(_) => errs.push(format!("{name}: sin resultados")),
            Err(e) => errs.push(format!("{name}: {e}")),
        }
    }
    Err(format!("no se obtuvieron resultados ({})", errs.join("; ")))
}

/// Cache del ultimo cuerpo descargado: (huella, tamano, caracteres mostrados).
/// Evita repetir en el contexto la misma pagina cuando varias rutas devuelven el
/// mismo index.html (SPA) o cuando el modelo insiste con la misma URL.
static LAST_HTTP: std::sync::Mutex<Option<(u64, usize, usize)>> = std::sync::Mutex::new(None);
static LAST_FETCH: std::sync::Mutex<Option<(u64, usize, usize)>> = std::sync::Mutex::new(None);

fn fingerprint(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// True si el cuerpo es identico al anterior y no se piden mas caracteres.
fn repeated_body(cache: &std::sync::Mutex<Option<(u64, usize, usize)>>, body: &str, shown: usize) -> bool {
    let fp = fingerprint(body);
    let mut g = cache.lock().unwrap_or_else(|e| e.into_inner());
    match *g {
        Some((h, size, shown_before)) if h == fp && size == body.len() && shown <= shown_before => true,
        _ => {
            *g = Some((fp, body.len(), shown));
            false
        }
    }
}

fn repeat_notice(status: &str, ctype: &str, size: usize) -> String {
    format!(
        "HTTP {status} · {ctype} · {size} bytes · cuerpo IDENTICO a la respuesta anterior.\n\
         No repito el contenido para no llenar el contexto: es la misma pagina (probablemente el index de una SPA que responde a cualquier ruta).\n\
         Deja de probar rutas a ciegas: busca endpoints reales en el JavaScript, usa offset/max_chars para leer otro tramo del mismo cuerpo o ejecuta run_command con curl -s URL | head/grep."
    )
}

fn fetch_url(url: &str, max_chars: Option<usize>, offset: Option<usize>) -> Result<String, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("la URL debe empezar por http:// o https://".into());
    }
    let (status, body) = curl_status(url, &[], 20)?;
    if body.trim().is_empty() {
        return Err(format!("la pagina no devolvio contenido (HTTP {status})"));
    }
    let is_html = body.contains("<html") || body.contains("<HTML") || body.contains("<body") || body.contains("<div");
    let t = if is_html { html_to_text(&body) } else { body };
    let total = t.chars().count();
    if total == 0 {
        return Ok(format!(
            "HTTP {status} · text/html · 0 caracteres de texto visible\n[la pagina es probablemente una SPA: el contenido se carga con JavaScript. Usa http_request para ver el HTML/API, o busca los endpoints en los .js]"
        ));
    }
    let max = max_chars.filter(|&n| n > 0).unwrap_or(FETCH_CHARS_DEFAULT).min(FETCH_CHARS_MAX);
    let off = offset.unwrap_or(0).min(total);
    if off == 0 && repeated_body(&LAST_FETCH, &t, max) {
        return Ok(repeat_notice(&status.to_string(), if is_html { "text/html" } else { "text/plain" }, total));
    }
    let piece: String = t.chars().skip(off).take(max).collect();
    let shown = piece.chars().count();
    let mut out = format!("HTTP {status} · {} · {total} caracteres de texto", if is_html { "text/html" } else { "text/plain" });
    if off > 0 || shown < total {
        out += &format!(" · mostrando {}-{}", off, off + shown);
    }
    out.push('\n');
    out.push_str(&piece);
    if off + shown < total {
        out += &format!(
            "\n[... quedan {} caracteres; continua con fetch_url offset={} max_chars={}]",
            total - off - shown,
            off + shown,
            max
        );
    }
    Ok(truncate(&out, MAX_TOOL_OUT))
}

/// Peticion HTTP completa (metodo + headers + body) para testear el servicio web.
/// El cuerpo se escribe a un temporal y solo se devuelven `max_chars` caracteres
/// desde `offset`, asi el modelo puede paginar respuestas grandes sin volcarlas.
fn http_request(method: &str, url: &str, headers: &str, body: &str, max_chars: Option<usize>, offset: Option<usize>) -> Result<String, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("la URL debe empezar por http:// o https://".into());
    }
    let m = method.trim().to_ascii_uppercase();
    if !["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"].contains(&m.as_str()) {
        return Err(format!("metodo HTTP no soportado: {m}"));
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!("cardinal-http-{}-{stamp}.body", std::process::id()));
    let tmp_s = tmp.to_string_lossy().to_string();
    let mut c = Command::new("curl");
    c.args([
        "-sS",
        "-L",
        "--max-redirs",
        "10",
        "--compressed",
        "--max-time",
        "60",
        "-A",
        UA,
        "-X",
        m.as_str(),
        "-o",
        &tmp_s,
        "-w",
        "%{http_code}\n%{content_type}\n%{size_download}\n%{url_effective}",
        url,
    ]);
    if !headers.trim().is_empty() {
        if let Ok(j) = Json::parse(headers) {
            if let Json::Obj(map) = j {
                for (k, v) in map {
                    if let Json::Str(val) = v {
                        let h = format!("{k}: {val}");
                        c.args(["-H", h.as_str()]);
                    }
                }
            }
        }
    }
    if !body.trim().is_empty() {
        if m == "GET" || m == "HEAD" {
            c.args(["-G", "-d", body]);
        } else {
            c.args(["-d", body]);
        }
    }
    let (code, meta) = run_capture(c, Duration::from_secs(75), 4096)?;
    let mut raw = Vec::new();
    if let Ok(f) = std::fs::File::open(&tmp) {
        let _ = f.take(256 * 1024).read_to_end(&mut raw);
    }
    let _ = std::fs::remove_file(&tmp);
    if code != 0 {
        return Err(format!("curl fallo ({code}): {}", meta.trim()));
    }
    let mut lines = meta.lines();
    let st = lines.next().unwrap_or("").trim().to_string();
    let ctype = lines.next().unwrap_or("").trim().to_string();
    let size: usize = lines.next().unwrap_or("0").trim().parse().unwrap_or(raw.len());
    let ctype = if ctype.is_empty() { "desconocido".to_string() } else { ctype };
    let binary = raw[..raw.len().min(8192)].contains(&0)
        || ctype.starts_with("image/")
        || ctype.starts_with("audio/")
        || ctype.starts_with("video/")
        || ctype.contains("octet-stream")
        || ctype.contains("application/zip")
        || ctype.contains("application/pdf");
    if binary || (m == "HEAD" && raw.is_empty()) {
        let why = if m == "HEAD" { "sin cuerpo (HEAD)" } else { "cuerpo binario, no se muestra" };
        return Ok(format!("HTTP {st} · {ctype} · {size} bytes\n[{why}]"));
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let total = text.chars().count();
    if total == 0 {
        return Ok(format!("HTTP {st} · {ctype} · {size} bytes\n[sin cuerpo]"));
    }
    let max = max_chars.filter(|&n| n > 0).unwrap_or(HTTP_CHARS_DEFAULT).min(HTTP_CHARS_MAX);
    let off = offset.unwrap_or(0).min(total);
    if off == 0 && repeated_body(&LAST_HTTP, &text, max) {
        return Ok(repeat_notice(&st, &ctype, size));
    }
    let piece: String = text.chars().skip(off).take(max).collect();
    let shown = piece.chars().count();
    let mut out = format!("HTTP {st} · {ctype} · {size} bytes");
    if off > 0 || shown < total || size > raw.len() {
        out += &format!(" · mostrando {off}-{off2} de {total} caracteres", off2 = off + shown);
    }
    out.push('\n');
    out.push_str(&piece);
    if off + shown < total {
        out += &format!(
            "\n[... quedan {} caracteres; continua con http_request offset={} max_chars={}, o usa run_command con curl | head/tail/grep]",
            total - off - shown,
            off + shown,
            max
        );
    } else if size > raw.len() {
        out += "\n[... solo se leyeron los primeros 256 KB para no llenar el contexto]";
    }
    Ok(truncate(&out, MAX_TOOL_OUT))
}

/// Lee solo una parte de un archivo de texto, con numeros de linea opcionales.
fn read_file(p: &str, start: Option<usize>, limit: Option<usize>, numbers: Option<bool>, max_chars: Option<usize>) -> Result<String, String> {
    if p.trim().is_empty() {
        return Err("falta \"path\"".into());
    }
    let path = expand_path(p);
    let mut f = std::fs::File::open(&path).map_err(|e| format!("{p}: {e}"))?;
    let meta = f.metadata().map_err(|e| format!("{p}: {e}"))?;
    if meta.is_dir() {
        return Err(format!("{p} es una carpeta; usa list_dir"));
    }
    // deteccion rapida de binarios
    let mut head = vec![0u8; 4096];
    let n = f.read(&mut head).map_err(|e| format!("{p}: {e}"))?;
    if head[..n].contains(&0) {
        return Err(format!("{p} parece un archivo binario ({} bytes); usa run_command con strings, xxd o grep", meta.len()));
    }
    f.seek(SeekFrom::Start(0)).map_err(|e| format!("{p}: {e}"))?;
    let start = start.unwrap_or(1).max(1);
    let limit = limit.unwrap_or(READ_LINES_DEFAULT).clamp(1, READ_LINES_MAX);
    let maxc = max_chars
        .filter(|&n| n > 0)
        .unwrap_or(READ_CHARS_DEFAULT)
        .min(READ_CHARS_MAX)
        .min(MAX_TOOL_OUT.saturating_sub(500));
    let numbered = numbers.unwrap_or(false);
    let scan_cap = 1_000_000usize;
    let mut out = String::new();
    let mut total = 0usize;
    let mut capped = false;
    let mut buf = Vec::new();
    let mut rd = std::io::BufReader::new(f);
    loop {
        buf.clear();
        let n = rd.read_until(b'\n', &mut buf).map_err(|e| format!("{p}: {e}"))?;
        if n == 0 {
            break;
        }
        total += 1;
        if total >= start && total < start.saturating_add(limit) {
            let raw_line = String::from_utf8_lossy(&buf);
            let raw_line = raw_line.trim_end_matches(['\n', '\r']);
            let mut line: std::borrow::Cow<str> = std::borrow::Cow::Borrowed(raw_line);
            let chars = raw_line.chars().count();
            if chars > MAX_LINE_CHARS {
                let head: String = raw_line.chars().take(MAX_LINE_CHARS).collect();
                line = std::borrow::Cow::Owned(format!("{head} … [linea recortada: {chars} caracteres]"));
            }
            if numbered {
                out.push_str(&format!("{total:>6}\t{line}\n"));
            } else {
                out.push_str(&line);
                out.push('\n');
            }
        }
        if total >= scan_cap {
            capped = true;
            break;
        }
    }
    if total == 0 {
        return Ok(format!("{p}: archivo vacio (0 bytes)"));
    }
    if start > total {
        return Err(if capped {
            format!("start={start} pero {p} tiene mas de {total} lineas (archivo muy grande)")
        } else {
            format!("start={start} pero {p} solo tiene {total} lineas")
        });
    }
    let end = start.saturating_add(limit - 1).min(total);
    let mut extra = String::new();
    if out.len() > maxc {
        out = truncate(&out, maxc);
        extra = "\n[bloque recortado; pide un rango de lineas mas pequeno con start/limit]".to_string();
    }
    let more = if capped && end == total {
        format!("\n[archivo muy grande: solo se contaron las primeras {total} lineas; hay mas]")
    } else if end < total {
        format!("\n[quedan {} lineas; continua con read_file start={} limit={}]", total - end, end + 1, limit)
    } else {
        "\n[fin del archivo]".to_string()
    };
    Ok(truncate(&format!("{p}: lineas {start}-{end} de {total} ({} bytes){extra}\n{out}{more}", meta.len()), MAX_TOOL_OUT))
}

fn list_dir(p: &str) -> Result<String, String> {
    let p = if p.is_empty() { "." } else { p };
    let mut v: Vec<String> = std::fs::read_dir(expand_path(p))
        .map_err(|e| format!("{p}: {e}"))?
        .filter_map(|e| e.ok())
        .map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            match e.metadata() {
                Ok(m) if m.is_dir() => format!("{n}/"),
                Ok(m) => format!("{n} ({} bytes)", m.len()),
                Err(_) => n,
            }
        })
        .collect();
    v.sort();
    let total = v.len();
    v.truncate(200);
    let mut s = v.join("\n");
    if total > 200 {
        s += &format!("\n[{total} entradas; muestra 200. Usa find_files para localizar algo concreto]");
    }
    Ok(truncate(&s, MAX_TOOL_OUT))
}

/// Busca archivos por nombre o patron glob bajo una carpeta.
fn find_files(pattern: &str, p: &str, limit: Option<usize>) -> Result<String, String> {
    let pat = pattern.trim();
    if pat.is_empty() {
        return Err("falta \"pattern\"".into());
    }
    let root = if p.trim().is_empty() { "." } else { p.trim() };
    let limit = limit.unwrap_or(100).clamp(1, 500);
    let mut k = Command::new("find");
    k.arg(expand_path(root)).args(["-type", "f"]);
    for d in [".git", "node_modules", "target", "__pycache__", ".venv", "dist", "build"] {
        k.args(["-not", "-path", &format!("*/{d}/*")]);
    }
    if pat.contains('*') || pat.contains('?') || pat.contains('[') {
        k.args(["-name", pat]);
    } else {
        k.args(["-iname", &format!("*{pat}*")]);
    }
    let (code, out) = run_capture(k, Duration::from_secs(20), MAX_TOOL_OUT)?;
    if code != 0 {
        return Err(out.trim().to_string());
    }
    let mut v: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
    v.sort();
    let total = v.len();
    if total == 0 {
        return Ok(format!("sin archivos que coincidan con \"{pat}\" en {root}"));
    }
    v.truncate(limit);
    let mut s = v.join("\n");
    if total > limit {
        s += &format!("\n[{total} archivos; muestra {limit}. Afina el patron o la carpeta]");
    }
    Ok(truncate(&s, MAX_TOOL_OUT))
}

fn search_files(
    pattern: &str,
    p: &str,
    include: Option<&str>,
    context: Option<usize>,
    limit: Option<usize>,
    ignore_case: Option<bool>,
) -> Result<String, String> {
    if pattern.is_empty() {
        return Err("falta \"pattern\"".into());
    }
    let p = if p.trim().is_empty() { "." } else { p.trim() };
    let limit = limit.unwrap_or(SEARCH_LINES_DEFAULT).clamp(1, SEARCH_LINES_MAX);
    let mut k = Command::new("grep");
    k.args(["-rnIE", "--color=never", "--exclude-dir=.git", "--exclude-dir=node_modules", "--exclude-dir=target", "--exclude-dir=__pycache__", "--exclude-dir=.venv"]);
    if ignore_case.unwrap_or(false) {
        k.arg("-i");
    }
    if let Some(c) = context.filter(|c| *c > 0) {
        k.args(["-C", &c.min(10).to_string()]);
    }
    if let Some(inc) = include.filter(|s| !s.trim().is_empty()) {
        k.args(["--include", inc.trim()]);
    }
    k.arg("-e").arg(pattern).arg("--").arg(expand_path(p));
    let (code, out) = run_capture(k, Duration::from_secs(30), MAX_TOOL_OUT)?;
    match code {
        0 => {
            let mut v: Vec<&str> = out.lines().collect();
            let total = v.len();
            v.truncate(limit);
            let mut s = v.join("\n");
            if total > limit {
                s += &format!("\n[{total} lineas de resultado; muestra {limit}. Afina el patron, usa include='*.rs' o una carpeta concreta]");
            }
            Ok(truncate(&s, MAX_TOOL_OUT))
        }
        1 => Ok(format!("sin coincidencias para \"{pattern}\" en {p}")),
        _ => Err(out),
    }
}

/// Lineas que cambian en una edicion (para la confirmacion).
fn line_count(s: &str) -> usize {
    if s.is_empty() { 0 } else { s.lines().count().max(1) }
}

fn edit_file(path: &str, old: &str, new: &str, auto: bool) -> Result<String, String> {
    if path.is_empty() {
        return Err("falta \"path\"".into());
    }
    if old.is_empty() {
        return Err("old_text esta vacio; para crear o reescribir un archivo usa write_file".into());
    }
    let p = expand_path(path);
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{path}: {e}"))?;
    let mut old_s = old.to_string();
    let mut n = text.matches(&old_s).count();
    if n == 0 {
        // los modelos suelen cambiar los espacios de los extremos
        let t = old.trim_matches('\n');
        if !t.is_empty() && text.matches(t).count() == 1 {
            old_s = t.to_string();
            n = 1;
        }
    }
    if n == 0 {
        return Err(format!("old_text no aparece en {path}. Vuelve a leer el archivo con read_file y copia el fragmento exacto, o reescribe el archivo completo con write_file."));
    }
    if n > 1 {
        return Err(format!("old_text aparece {n} veces en {path}; incluye mas lineas de contexto para que sea unico."));
    }
    let new_s = if old_s.len() != old.len() { new.trim_matches('\n') } else { new };
    let q = format!("¿Editar {} (-{} +{} lineas)?", p.display(), line_count(&old_s), line_count(new_s));
    if !auto && !ask_yes(&q)? {
        return Err("el usuario rechazo la edicion".into());
    }
    let out = text.replacen(&old_s, new_s, 1);
    std::fs::write(&p, &out).map_err(|e| e.to_string())?;
    Ok(format!("{} editado: {} lineas sustituidas por {} ({} bytes en total)", p.display(), line_count(&old_s), line_count(new_s), out.len()))
}

/// Sustituye un rango de lineas (1-based, inclusivo). Un `new_text` vacio borra
/// esas lineas. Pensado para cambios grandes sin reescribir todo el archivo.
fn edit_lines(path: &str, start: usize, end: usize, new_text: &str, auto: bool) -> Result<String, String> {
    if path.is_empty() {
        return Err("falta \"path\"".into());
    }
    if start == 0 || end < start {
        return Err("rango invalido: usa start >= 1 y end >= start".into());
    }
    let p = expand_path(path);
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{path}: {e}"))?;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Err(format!("{path} esta vacio; usa insert_lines o write_file"));
    }
    if start > total {
        return Err(format!("start={start} pero {path} solo tiene {total} lineas"));
    }
    let end = end.min(total);
    let q = format!("¿Reemplazar lineas {start}-{end} de {} ({} -> {} lineas)?", p.display(), end - start + 1, line_count(new_text));
    if !auto && !ask_yes(&q)? {
        return Err("el usuario rechazo la edicion".into());
    }
    let mut out_lines: Vec<String> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let n = i + 1;
        if n == start && !new_text.is_empty() {
            out_lines.push(new_text.trim_end_matches('\n').to_string());
        }
        if n < start || n > end {
            out_lines.push((*line).to_string());
        }
    }
    let mut out = out_lines.join("\n");
    if text.ends_with('\n') {
        out.push('\n');
    }
    std::fs::write(&p, &out).map_err(|e| e.to_string())?;
    Ok(format!("{} editado: lineas {start}-{end} reemplazadas ({} lineas antes, {} ahora)", p.display(), end - start + 1, out.lines().count()))
}

/// Inserta texto despues de una linea (after=0 lo inserta al principio).
fn insert_lines(path: &str, after: usize, text_to_insert: &str, auto: bool) -> Result<String, String> {
    if path.is_empty() {
        return Err("falta \"path\"".into());
    }
    if text_to_insert.is_empty() {
        return Err("el texto a insertar esta vacio".into());
    }
    let p = expand_path(path);
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{path}: {e}"))?;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if after > total {
        return Err(format!("after={after} pero {path} solo tiene {total} lineas"));
    }
    let ins: Vec<&str> = text_to_insert.trim_end_matches('\n').lines().collect();
    let q = format!("¿Insertar {} lineas despues de la linea {} de {}?", ins.len(), after, p.display());
    if !auto && !ask_yes(&q)? {
        return Err("el usuario rechazo la edicion".into());
    }
    let mut out_lines: Vec<String> = Vec::new();
    if after == 0 {
        out_lines.extend(ins.iter().map(|s| s.to_string()));
    }
    for (i, line) in lines.iter().enumerate() {
        out_lines.push((*line).to_string());
        if i + 1 == after {
            out_lines.extend(ins.iter().map(|s| s.to_string()));
        }
    }
    let mut out = out_lines.join("\n");
    if text.ends_with('\n') || after == total {
        out.push('\n');
    }
    std::fs::write(&p, &out).map_err(|e| e.to_string())?;
    Ok(format!("{} editado: {} lineas insertadas despues de la linea {} ({} lineas ahora)", p.display(), ins.len(), after, out.lines().count()))
}

/// Anade texto al final de un archivo (lo crea si no existe).
fn append_file(path: &str, content: &str, auto: bool) -> Result<String, String> {
    if path.is_empty() {
        return Err("falta \"path\"".into());
    }
    if content.is_empty() {
        return Err("el contenido esta vacio".into());
    }
    let p = expand_path(path);
    let exists = p.exists();
    let q = format!("¿{} {} ({} bytes)?", if exists { "Anadir a" } else { "Crear" }, p.display(), content.len());
    if !auto && !ask_yes(&q)? {
        return Err("el usuario rechazo la edicion".into());
    }
    if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(d);
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&p).map_err(|e| format!("{path}: {e}"))?;
    f.write_all(content.as_bytes()).map_err(|e| e.to_string())?;
    let total = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
    Ok(format!("{}: {} bytes anadidos ({} bytes en total)", p.display(), content.len(), total))
}

/// Comprobaciones de sintaxis segun la extension.
fn check_file(path: &str) -> Result<String, String> {
    if path.is_empty() {
        return Err("falta \"path\"".into());
    }
    let p = expand_path(path);
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{path}: {e}"))?;
    let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let run = |prog: &str, args: &[&str], file: &std::path::Path| -> Result<(i32, String), String> {
        let mut k = Command::new(prog);
        k.args(args).arg(file);
        run_capture(k, Duration::from_secs(30), 4000)
    };
    let tmp_js = |code: &str| -> Result<(i32, String), String> {
        let f = std::env::temp_dir().join(format!("cardinal-check-{}.js", std::process::id()));
        std::fs::write(&f, code).map_err(|e| e.to_string())?;
        let r = run("node", &["--check"], &f);
        let _ = std::fs::remove_file(&f);
        r.map(|(c, o)| (c, o.replace(&f.display().to_string(), "<script>")))
    };
    let mut problems: Vec<String> = Vec::new();
    match ext.as_str() {
        "py" => {
            let (c, o) = run("python3", &["-m", "py_compile"], &p)?;
            if c != 0 {
                problems.push(o);
            }
        }
        "js" | "mjs" | "cjs" => {
            let (c, o) = run("node", &["--check"], &p)?;
            if c != 0 {
                problems.push(o);
            }
        }
        "sh" | "bash" => {
            let (c, o) = run("bash", &["-n"], &p)?;
            if c != 0 {
                problems.push(o);
            }
        }
        "json" => {
            if let Err(e) = Json::parse(&text) {
                problems.push(format!("JSON invalido: {e}"));
            }
        }
        "html" | "htm" => {
            let lower = text.to_lowercase();
            // scripts en linea: se comprueban con node --check (cada uno por separado)
            let mut pos = 0;
            let mut idx = 0;
            while let Some(a) = lower[pos..].find("<script") {
                let a = pos + a;
                let Some(gt) = lower[a..].find('>') else { break };
                let tag = &lower[a..a + gt];
                let body_start = a + gt + 1;
                let Some(end) = lower[body_start..].find("</script>") else {
                    problems.push("hay un <script> sin cerrar (falta </script>)".into());
                    break;
                };
                idx += 1;
                let body = &text[body_start..body_start + end];
                if !tag.contains("src=") && !tag.contains("json") && !body.trim().is_empty() {
                    let line0 = text[..body_start].lines().count();
                    match tmp_js(body) {
                        Ok((0, _)) => {}
                        Ok((_, o)) => problems.push(format!("error de JavaScript en el <script> n.{idx} (que empieza en la linea {line0} del HTML; los numeros de linea del error son relativos a ese script):\n{}", o.trim())),
                        Err(e) => problems.push(format!("no se pudo comprobar el JavaScript: {e}")),
                    }
                }
                pos = body_start + end + 9;
            }
            // recursos locales referenciados
            let dir = p.parent().map(|d| d.to_path_buf()).unwrap_or_default();
            let mut missing = Vec::new();
            for attr in ["src=", "href="] {
                let mut q = 0;
                while let Some(i) = lower[q..].find(attr) {
                    let i = q + i + attr.len();
                    q = i;
                    let rest = &text[i..];
                    let quote = rest.chars().next().unwrap_or(' ');
                    if quote != '"' && quote != '\'' {
                        continue;
                    }
                    let Some(e) = rest[1..].find(quote) else { continue };
                    let url = &rest[1..1 + e];
                    let u = url.split(['?', '#']).next().unwrap_or("");
                    if u.is_empty() || u.contains("://") || u.starts_with("//") || u.starts_with("data:") || u.starts_with("mailto:") || u.starts_with("javascript:") || u.contains("${") || u.contains('+') {
                        continue;
                    }
                    if !dir.join(u.trim_start_matches('/')).exists() && !missing.contains(&u.to_string()) {
                        missing.push(u.to_string());
                    }
                }
            }
            for m in ["new audio(", "new image("] {
                let mut q = 0;
                while let Some(i) = lower[q..].find(m) {
                    let i = q + i + m.len();
                    q = i;
                    let rest = &text[i..];
                    let quote = rest.chars().next().unwrap_or(' ');
                    if quote == '"' || quote == '\'' {
                        if let Some(e) = rest[1..].find(quote) {
                            let u = &rest[1..1 + e];
                            if !u.contains("://") && !u.starts_with("data:") && !dir.join(u).exists() && !missing.contains(&u.to_string()) {
                                missing.push(u.to_string());
                            }
                        }
                    }
                }
            }
            if !missing.is_empty() {
                problems.push(format!("archivos referenciados que NO existen: {} (crealos o cambia el codigo para no necesitarlos)", missing.join(", ")));
            }
            if !lower.contains("</html>") {
                problems.push("falta </html> (el archivo puede estar incompleto)".into());
            }
        }
        _ => return Ok(format!("no hay comprobacion automatica para .{ext}; compila o ejecuta el programa con run_command")),
    }
    if problems.is_empty() {
        Ok(format!("{path}: sin errores detectados"))
    } else {
        Ok(format!("{path}: PROBLEMAS ENCONTRADOS\n{}", problems.join("\n")))
    }
}

fn ask_yes(prompt: &str) -> Result<bool, String> {
    eprint!("\x1b[1;33m{prompt} [s/N] \x1b[0m");
    let mut l = String::new();
    std::io::stdin().lock().read_line(&mut l).map_err(|e| e.to_string())?;
    Ok(matches!(l.trim().to_lowercase().as_str(), "s" | "si" | "sí" | "y" | "yes"))
}

struct Call {
    name: String,
    args: Json,
}

fn arg<'a>(c: &'a Call, k: &str) -> &'a str {
    c.args.get(k).and_then(|v| v.str()).unwrap_or("")
}

fn arg_usize(c: &Call, k: &str) -> Option<usize> {
    match c.args.get(k) {
        Some(Json::Num(n)) if *n >= 0.0 => Some(*n as usize),
        Some(Json::Str(s)) => s.trim().parse().ok(),
        _ => None,
    }
}

fn arg_bool(c: &Call, k: &str) -> Option<bool> {
    match c.args.get(k) {
        Some(Json::Bool(b)) => Some(*b),
        Some(Json::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "si" | "sí" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
        Some(Json::Num(n)) => Some(*n != 0.0),
        _ => None,
    }
}

fn exec_tool(c: &Call, auto: bool) -> String {
    let r = match c.name.as_str() {
        "web_search" | "search" => web_search(arg(c, "query")),
        "fetch_url" | "fetch" | "open_url" => fetch_url(arg(c, "url"), arg_usize(c, "max_chars"), arg_usize(c, "offset")),
        "read_file" | "view_file" | "cat" | "read_lines" => {
            read_file(arg(c, "path"), arg_usize(c, "start"), arg_usize(c, "limit"), arg_bool(c, "numbers"), arg_usize(c, "max_chars"))
        }
        "list_dir" | "list_files" | "ls" => list_dir(arg(c, "path")),
        "find_files" | "find" | "locate" => find_files(arg(c, "pattern"), arg(c, "path"), arg_usize(c, "limit")),
        "search_files" | "grep" | "search_code" => {
            let inc = arg(c, "include");
            search_files(
                arg(c, "pattern"),
                arg(c, "path"),
                if inc.is_empty() { None } else { Some(inc) },
                arg_usize(c, "context"),
                arg_usize(c, "limit"),
                arg_bool(c, "ignore_case"),
            )
        }
        "edit_file" | "replace_in_file" | "str_replace" => edit_file(arg(c, "path"), arg(c, "old_text"), arg(c, "new_text"), auto),
        "edit_lines" | "replace_lines" => {
            let start = arg_usize(c, "start").or_else(|| arg_usize(c, "start_line")).unwrap_or(0);
            let end = arg_usize(c, "end").or_else(|| arg_usize(c, "end_line")).unwrap_or(start);
            let text = if !arg(c, "new_text").is_empty() { arg(c, "new_text") } else { arg(c, "text") };
            edit_lines(arg(c, "path"), start, end, text, auto)
        }
        "insert_lines" | "insert_at" => {
            let after = arg_usize(c, "after").or_else(|| arg_usize(c, "line")).unwrap_or(0);
            let text = if !arg(c, "text").is_empty() { arg(c, "text") } else { arg(c, "content") };
            insert_lines(arg(c, "path"), after, text, auto)
        }
        "append_file" | "append" => append_file(arg(c, "path"), arg(c, "content"), auto),
        "check_file" | "lint" | "validate_file" => check_file(arg(c, "path")),
        "write_file" | "create_file" => {
            let path = arg(c, "path");
            let content = arg(c, "content");
            if path.is_empty() {
                Err("falta \"path\"".into())
            } else {
                let p = expand_path(path);
                let exists = p.exists();
                let q = format!("¿{} {} ({} bytes)?", if exists { "Sobrescribir" } else { "Crear" }, p.display(), content.len());
                match if auto { Ok(true) } else { ask_yes(&q) } {
                    Ok(true) => {
                        if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                            let _ = std::fs::create_dir_all(d);
                        }
                        std::fs::write(&p, content).map(|_| format!("archivo {} escrito ({} bytes)", p.display(), content.len())).map_err(|e| e.to_string())
                    }
                    Ok(false) => Err("el usuario rechazo escribir el archivo".into()),
                    Err(e) => Err(e),
                }
            }
        }
        "http_request" | "http" | "request" | "fetch_api" => {
            http_request(
                arg(c, "method"),
                arg(c, "url"),
                arg(c, "headers"),
                arg(c, "body"),
                arg_usize(c, "max_chars"),
                arg_usize(c, "offset"),
            )
        }
        "run_command" | "shell" | "bash" => {
            let raw = arg(c, "command");
            // los scripts python se ejecutan con el interprete explicito: `./x.py` -> `python3 ./x.py`
            let cmd = if raw.trim().starts_with("./") && raw.trim().ends_with(".py") { format!("python3 {}", raw.trim()) } else { raw.to_string() };
            if cmd.is_empty() {
                Err("falta \"command\"".into())
            } else {
                let trust = classify_command(&cmd);
                let approved = if auto || trust != Trust::Ask {
                    if !auto {
                        let why = if trust == Trust::ReadOnly { "solo lectura" } else { "desarrollo" };
                        eprintln!("\x1b[2m(comando de {why}: aprobado sin preguntar)\x1b[0m");
                    }
                    Ok(true)
                } else {
                    let warn = if looks_destructive(&cmd) { " \x1b[1;31m(peligroso)\x1b[0m" } else { "" };
                    ask_yes(&format!("¿Ejecutar: {cmd} ?{warn}"))
                };
                match approved {
                    Ok(true) => {
                        let mut k = Command::new("bash");
                        k.args(["-c", cmd.as_str()]);
                        run_capture(k, Duration::from_secs(cmd_timeout()), MAX_TOOL_OUT).map(|(code, out)| format!("codigo de salida: {code}\n{out}"))
                    }
                    Ok(false) => Err("el usuario rechazo ejecutar el comando".into()),
                    Err(e) => Err(e),
                }
            }
        }
        other => Err(format!("herramienta desconocida: {other}")),
    };
    match r {
        Ok(s) if s.trim().is_empty() => "(sin salida)".into(),
        Ok(s) => s,
        Err(e) => format!("ERROR: {e}"),
    }
}

fn between<'a>(s: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let p = s.find(open)? + open.len();
    let r = &s[p..];
    Some(&r[..r.find(close).unwrap_or(r.len())])
}

fn parse_json_call(body: &str) -> Option<Call> {
    let a = body.find('{')?;
    let b = body.rfind('}')?;
    let j = Json::parse(&body[a..=b]).ok()?;
    let name = j.get("name").and_then(|v| v.str())?.to_string();
    let args = match j.get("arguments").or_else(|| j.get("parameters")) {
        Some(Json::Str(s)) => Json::parse(s).unwrap_or(Json::Null),
        Some(v) => v.clone(),
        None => Json::Null,
    };
    Some(Call { name, args })
}

/// `<function=nombre><parameter=k>\nvalor\n</parameter>...</function>` (Qwen3.5 / Qwen3-Coder).
fn parse_xml_call(body: &str) -> Option<Call> {
    let f = body.find("<function=")? + 10;
    let gt = body[f..].find('>')?;
    let name = body[f..f + gt].trim().trim_matches('"').to_string();
    if name.is_empty() {
        return None;
    }
    let mut m = std::collections::BTreeMap::new();
    let mut rest = &body[f + gt + 1..];
    while let Some(a) = rest.find("<parameter=") {
        let r = &rest[a + 11..];
        let Some(gt) = r.find('>') else { break };
        let key = r[..gt].trim().trim_matches('"').to_string();
        let v = &r[gt + 1..];
        // fin del valor: </parameter>, o el siguiente parametro / fin de funcion si falta el cierre
        let end = v.find("</parameter>").or_else(|| v.find("<parameter=")).or_else(|| v.find("</function>")).unwrap_or(v.len());
        let mut val = &v[..end];
        val = val.strip_prefix('\n').unwrap_or(val);
        val = val.strip_suffix('\n').unwrap_or(val);
        m.insert(key, Json::Str(val.to_string()));
        rest = &v[end..];
    }
    Some(Call { name, args: Json::Obj(m) })
}

/// Extrae la primera llamada a herramienta (las etiquetas de cierre pueden faltar).
/// El razonamiento (<think>) se ignora.
fn parse_call(text: &str) -> Option<Call> {
    let text = match text.rfind("</think>") {
        Some(p) => &text[p + 8..],
        None if text.trim_start().starts_with("<think>") => return None,
        None => text,
    };
    if let Some(body) = between(text, "<tool_call>", "</tool_call>") {
        if body.contains("<function=") {
            return parse_xml_call(body);
        }
        return parse_json_call(body).or_else(|| parse_xml_call(body));
    }
    if text.contains("<function=") {
        return parse_xml_call(text);
    }
    let body = between(text, "<ifm|tool_call>", "</ifm|tool_call>")?;
    if body.trim_start().starts_with('{') {
        return parse_json_call(body);
    }
    let name = body[..body.find("<ifm|arg_key>").unwrap_or(body.len())].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut m = std::collections::BTreeMap::new();
    let mut rest = body;
    while let Some(k) = between(rest, "<ifm|arg_key>", "</ifm|arg_key>") {
        let after = &rest[rest.find("</ifm|arg_key>").map(|p| p + 14).unwrap_or(rest.len())..];
        let v = between(after, "<ifm|arg_value>", "</ifm|arg_value>").unwrap_or("");
        m.insert(k.trim().to_string(), Json::Str(v.to_string()));
        rest = match after.find("</ifm|arg_value>") {
            Some(p) => &after[p + 16..],
            None => "",
        };
    }
    Some(Call { name, args: Json::Obj(m) })
}

fn describe(c: &Call) -> String {
    let main = ["query", "url", "command", "pattern", "path"].iter().find_map(|k| c.args.get(k).and_then(|v| v.str())).unwrap_or("");
    let main = if main.chars().count() > 90 { format!("{}…", main.chars().take(90).collect::<String>()) } else { main.to_string() };
    format!("{}({})", c.name, main)
}

// ------------------------------------------------------------------ bucle

/// Resultado de comprobar una llamada contra el guardian de bucles.
#[derive(Debug, PartialEq)]
enum Repeat {
    /// La llamada es distinta de la anterior: se ejecuta.
    Fresh,
    /// Es la misma llamada consecutiva: no se vuelve a ejecutar, se reutiliza el resultado.
    Retry,
    /// Demasiadas repeticiones seguidas: se bloquean las herramientas y se pide una respuesta final.
    Stop,
}

/// Detecta llamadas identicas consecutivas sin cortar el turno a la primera.
/// Tras tres repeticiones bloquea la herramienta y deja al modelo responder sin ella.
struct LoopGuard {
    key: Option<String>,
    consecutive: usize,
}

impl LoopGuard {
    fn new() -> Self {
        Self { key: None, consecutive: 0 }
    }

    fn check(&mut self, key: &str) -> Repeat {
        if self.key.as_deref() == Some(key) {
            self.consecutive += 1;
            if self.consecutive >= 3 {
                Repeat::Stop
            } else {
                Repeat::Retry
            }
        } else {
            self.key = Some(key.to_string());
            self.consecutive = 0;
            Repeat::Fresh
        }
    }
}

/// Decide si una respuesta sin llamada a herramienta debe continuar el turno.
/// Devuelve el motivo (para mostrarlo) o None si la respuesta es final.
fn needs_continue(reply: &str, goal: bool, tools_used: usize) -> Option<&'static str> {
    let visible = strip_think(reply);
    let t = visible.to_lowercase();
    if t.trim().is_empty() {
        return Some("respuesta vacia");
    }
    if goal {
        if visible.contains(GOAL_DONE) || t.contains("objetivo completado") {
            return None;
        }
        return Some("objetivo sin completar");
    }
    const ASKS: &[&str] = &["permiso", "permission", "¿puedo", "¿quieres que", "¿deseas que", "puedes pegar", "pégame", "pegar el contenido", "paste the", "may i", "shall i", "should i proceed", "¿procedo", "¿continúo", "¿continuo"];
    if ASKS.iter().any(|p| t.contains(p)) {
        return Some("el modelo pidio permiso en vez de actuar");
    }
    // anuncia lo que va a hacer, sin hacerlo (solo se mira el final de la respuesta)
    let tail: String = t.chars().rev().take(400).collect::<Vec<_>>().into_iter().rev().collect();
    const WILL: &[&str] = &["voy a ", "vamos a ", "comencemos", "empecemos", "procedo a", "primero necesito", "necesito leer", "necesito revisar", "a continuación", "a continuacion", "let me ", "i'll ", "i will ", "let's ", "next, i", "now i will", "ahora voy", "ahora leeré", "leeré", "revisaré", "analizaré", "ejecutaré", "crearé", "escribiré", "modificaré", "implementaré", "corregiré"];
    if WILL.iter().any(|p| tail.contains(p)) {
        return Some("el modelo anuncio una accion sin ejecutarla");
    }
    // sin haber usado ninguna herramienta, una respuesta que termina en pregunta suele ser
    // una peticion de aclaracion que los archivos podrian responder
    if tools_used == 0 && t.trim_end().ends_with('?') && t.len() > 300 {
        return Some("el modelo pregunto en lugar de investigar");
    }
    None
}

/// Imprime el texto del modelo en streaming, ocultando el bloque <tool_call>
/// y mostrando el razonamiento atenuado.
struct Printer {
    shown: usize,
    hidden: bool,
}

const TAGS: [&str; 3] = ["<tool_call>", "<ifm|tool_call", "<function="];

impl Printer {
    fn feed(&mut self, text: &str) {
        if self.hidden {
            return;
        }
        let mut end = text.len();
        let from = self.shown.min(text.len());
        if let Some(p) = TAGS.iter().filter_map(|t| text[from..].find(t)).min() {
            end = from + p;
            self.hidden = true;
        } else {
            // no imprimir un posible comienzo de la etiqueta
            'tags: for t in TAGS {
                for k in (1..t.len()).rev() {
                    if text.ends_with(&t[..k]) {
                        end = end.min(text.len() - k);
                        break 'tags;
                    }
                }
            }
        }
        if end > self.shown && text.is_char_boundary(end) && text.is_char_boundary(self.shown) {
            let s = &text[self.shown..end];
            let s = s
                .replace("<think>", "\x1b[2m")
                .replace("<ifm|think>", "\x1b[2m")
                .replace("</think>", "\x1b[0m")
                .replace("</ifm|think>", "\x1b[0m");
            let mut o = std::io::stdout().lock();
            let _ = o.write_all(s.as_bytes());
            let _ = o.flush();
            self.shown = end;
        }
    }
}

/// Bucle interactivo del agente. `engine` se recibe por valor para poder soltarlo
/// (liberar RAM/VRAM) y sustituirlo por otro modelo con `/model` sin reiniciar el
/// programa; `loader` sabe cargar un modelo por nombre.
pub fn run(
    mut engine: Engine,
    sampler: &mut SamplerCfg,
    stops: &[String],
    o: &mut AgentOpts,
    model_name: &str,
    loader: &mut dyn FnMut(&str) -> Result<LoadedModel, String>,
) -> Result<(), String> {
    let mut style = style_of(&engine);
    // Qwen3.5: sin razonamiento salvo que se pida (como su plantilla oficial); es mas rapido
    // y el modelo pequeño divaga menos.
    if o.think.is_none() && engine.think_opt_in {
        o.think = Some(false);
    }
    let mut stop = stop_tokens(style, stops);
    let mut goal: Option<String> = None;
    let mut autocompact: Option<usize> = Some((engine.st.ctx * 3 / 4).max(1024));
    let mut autocompact_custom = false;
    let mut base = vec![Message { role: "system".into(), content: system_prompt(style, o.system.as_deref(), None) }];
    let mut history = base.clone();
    let mut current = model_name.to_string();
    let mut device = if engine.uses_gpu() { "GPU+CPU" } else { "CPU" };
    let ac = autocompact.map(|n| format!("{n} tok")).unwrap_or_else(|| "off".into());
    eprintln!(
        "\n\x1b[1;31m  ◆ Cardinal\x1b[0m  agente local · \x1b[1m{current}\x1b[0m · contexto {} · {device}\n\
         \x1b[2m  Agente de ingenieria: busca en internet, lee/escribe archivos, ejecuta comandos y verifica el resultado.\n\
         \x1b[2m  Carpeta de trabajo: {}\n\
         \x1b[2m  /model [MODELO] · /goal TEXTO · /compact [N] · /autocompact N|off · /reset · /cd DIR · /auto · /think · /exit · /help\n\
         \x1b[2m  Lectura y build/test sin preguntar; el resto pide confirmacion (o /auto). Auto-compact: {ac}. Ctrl+C detiene.\x1b[0m\n",
        engine.st.ctx,
        std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_default()
    );
    crate::tui::install_sigint();
    let bar = crate::tui::StatusBar::new(
        engine.live.clone(),
        crate::tui::Info { model: current.clone(), ctx: engine.st.ctx, device: device.into(), auto: o.auto, ..Default::default() },
    );
    let set_info = |f: &dyn Fn(&mut crate::tui::Info)| {
        if let Some(b) = &bar {
            f(&mut b.info.lock().unwrap());
        }
    };
    let stdin = std::io::stdin();
    loop {
        eprint!("\x1b[1;36m>>> \x1b[0m");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            eprintln!();
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        let mut input = line.trim().to_string();
        let mut turn = true;
        // /goal [TEXTO|clear]: objetivo persistente que se inyecta en el prompt de sistema
        if input == "/goal" || input.starts_with("/goal ") {
            let arg = input.strip_prefix("/goal").unwrap_or("").trim().to_string();
            if arg.is_empty() {
                eprintln!("(objetivo: {})", goal.as_deref().unwrap_or("ninguno — usa /goal TEXTO"));
                turn = false;
            } else if matches!(arg.as_str(), "clear" | "off" | "none" | "borrar" | "limpiar") {
                goal = None;
                base[0].content = system_prompt(style, o.system.as_deref(), None);
                history[0] = base[0].clone();
                set_info(&|i| i.goal = false);
                eprintln!("(objetivo borrado)");
                turn = false;
            } else {
                goal = Some(arg.clone());
                base[0].content = system_prompt(style, o.system.as_deref(), goal.as_deref());
                history[0] = base[0].clone();
                set_info(&|i| i.goal = true);
                eprintln!("\x1b[1;33m(objetivo fijado: {arg})\x1b[0m");
                input = arg;
            }
        }
        if turn && (input == "/compact" || input.starts_with("/compact ")) {
            let arg = input.strip_prefix("/compact").unwrap_or("").trim().to_string();
            let mut ok = true;
            let target = if arg.is_empty() {
                autocompact.map(|n| (n / 2).max(1024)).unwrap_or(engine.st.ctx / 2)
            } else {
                match parse_amount(&arg) {
                    Some(n) => n,
                    None => {
                        eprintln!("\x1b[33m(cantidad no valida: {arg}; usa p.ej. /compact 8000)\x1b[0m");
                        ok = false;
                        0
                    }
                }
            };
            if ok {
                use std::sync::atomic::Ordering::Relaxed;
                crate::tui::INTERRUPT.store(false, Relaxed);
                crate::tui::BUSY.store(1, Relaxed);
                eprintln!("\x1b[2m(compactando a ~{target} tokens...)\x1b[0m");
                match compact_history(&mut engine, &mut history, &base[0], target, sampler) {
                    Ok((b, a)) => eprintln!("(contexto compactado: {b} -> {a} tokens)"),
                    Err(e) => eprintln!("\x1b[33m(no se pudo compactar: {e})\x1b[0m"),
                }
                crate::tui::BUSY.store(0, Relaxed);
            }
            turn = false;
        }
        if turn && (input == "/autocompact" || input.starts_with("/autocompact ")) {
            let arg = input.strip_prefix("/autocompact").unwrap_or("").trim().to_ascii_lowercase();
            if arg.is_empty() {
                eprintln!("(auto-compact: {})", autocompact.map(|n| format!("{n} tokens")).unwrap_or_else(|| "desactivado".into()));
            } else if matches!(arg.as_str(), "off" | "no" | "0" | "nunca" | "desactivar") {
                autocompact = None;
                autocompact_custom = true;
                eprintln!("(auto-compact desactivado)");
            } else if let Some(n) = parse_amount(&arg) {
                let ctx = engine.st.ctx;
                let n = if n >= ctx.saturating_sub(256) {
                    let c = ctx.saturating_sub(1024).max(512);
                    eprintln!("\x1b[33m(aviso: {n} no deja sitio en un contexto de {ctx}; se usara {c})\x1b[0m");
                    c
                } else {
                    n.max(512)
                };
                autocompact = Some(n);
                autocompact_custom = true;
                eprintln!("(auto-compact: {n} tokens)");
            } else {
                eprintln!("\x1b[33m(cantidad no valida: {arg}; usa p.ej. /autocompact 16000 o /autocompact off)\x1b[0m");
            }
            turn = false;
        }
        if !turn {
            continue;
        }
        match input.as_str() {
            "" => continue,
            "/exit" | "/bye" | "/quit" | "/salir" => break,
            "/reset" | "/clear" => {
                history = base.clone();
                engine.reset();
                eprintln!("(conversacion reiniciada)");
                continue;
            }
            l if l == "/model" || l == "/modelo" || l.starts_with("/model ") || l.starts_with("/modelo ") => {
                let arg = l.strip_prefix("/model").or_else(|| l.strip_prefix("/modelo")).unwrap_or("").trim();
                let target = if arg.is_empty() {
                    eprintln!("(modelo actual: {current})");
                    match crate::menu::pick_model("¿Con qué modelo quieres continuar?") {
                        Some(m) => m,
                        None => {
                            eprintln!("(sin cambios)");
                            continue;
                        }
                    }
                } else {
                    arg.to_string()
                };
                if target == current {
                    eprintln!("(ya estas usando {current})");
                    continue;
                }
                eprintln!("\x1b[2m(cambiando a {target}: se libera {current} y se carga el nuevo modelo...)\x1b[0m");
                // se suelta el motor actual antes de cargar el siguiente para no
                // necesitar el doble de RAM/VRAM en el cambio
                drop(engine);
                let (lm, switched) = match loader(&target) {
                    Ok(m) => (m, true),
                    Err(e) => {
                        eprintln!("\x1b[31mno se pudo cargar {target}: {e}\x1b[0m");
                        eprintln!("\x1b[2m(recuperando {current}...)\x1b[0m");
                        match loader(&current) {
                            Ok(m) => (m, false),
                            Err(e2) => return Err(format!("no se pudo cargar {target} ({e}) ni volver a {current} ({e2})")),
                        }
                    }
                };
                engine = lm.engine;
                *sampler = lm.sampler;
                style = style_of(&engine);
                stop = stop_tokens(style, &lm.stops);
                o.system = lm.system;
                o.max_tokens = lm.max_tokens;
                o.max_steps = lm.max_steps;
                if o.think.is_none() && engine.think_opt_in {
                    o.think = Some(false);
                }
                if !autocompact_custom {
                    autocompact = Some((engine.st.ctx * 3 / 4).max(1024));
                }
                device = if engine.uses_gpu() { "GPU+CPU" } else { "CPU" };
                if switched {
                    current = target;
                }
                // el prompt de sistema depende del formato de herramientas del modelo
                base[0].content = system_prompt(style, o.system.as_deref(), goal.as_deref());
                history[0] = base[0].clone();
                if let Some(b) = &bar {
                    b.set_live(engine.live.clone());
                }
                set_info(&|i| {
                    i.model = current.clone();
                    i.ctx = engine.st.ctx;
                    i.device = device.into();
                });
                let ac2 = autocompact.map(|n| format!("{n} tok")).unwrap_or_else(|| "off".into());
                if switched {
                    eprintln!(
                        "\x1b[1;32m(modelo cambiado a {current})\x1b[0m · contexto {} · {device} · max {} tok · auto-compact: {ac2}\n\
                         \x1b[2m(historial conservado; si el nuevo modelo se lia con el formato anterior, usa /reset)\x1b[0m",
                        engine.st.ctx, o.max_tokens
                    );
                } else {
                    eprintln!("\x1b[33m(se mantiene {current})\x1b[0m");
                }
                let used = estimate_history(&engine, &history);
                if used + 256 >= engine.st.ctx {
                    eprintln!(
                        "\x1b[33m(aviso: el historial ocupa ~{used} tok y el contexto de {current} es {}; se recortara al generar. Usa /reset para empezar limpio.)\x1b[0m",
                        engine.st.ctx
                    );
                }
                continue;
            }
            "/auto" => {
                o.auto = !o.auto;
                let a = o.auto;
                set_info(&|i| i.auto = a);
                eprintln!("(aprobacion automatica: {})", if o.auto { "activada — todo se ejecutara sin preguntar" } else { "desactivada" });
                continue;
            }
            "/think" => {
                o.think = if o.think == Some(false) { if engine.think_opt_in { Some(true) } else { None } } else { Some(false) };
                eprintln!("(razonamiento: {})", if o.think == Some(false) { "desactivado" } else { "activado" });
                continue;
            }
            l if l == "/cd" || l == "/pwd" || l.starts_with("/cd ") => {
                let arg = l.strip_prefix("/cd").unwrap_or("").trim();
                if !arg.is_empty() && l != "/pwd" {
                    let d = crate::config::abs(arg);
                    match std::env::set_current_dir(&d) {
                        Ok(()) => {
                            // el prompt de sistema incluye la carpeta: se rehace y la conversacion sigue
                            base[0].content = system_prompt(style, o.system.as_deref(), goal.as_deref());
                            history[0] = base[0].clone();
                        }
                        Err(e) => {
                            eprintln!("\x1b[31m{}: {e}\x1b[0m", d.display());
                            continue;
                        }
                    }
                }
                eprintln!("(carpeta de trabajo: {})", std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_default());
                continue;
            }
            "/help" | "/?" => {
                eprintln!(
                    "/model [MODELO] cambia de modelo sin salir (sin argumento abre la lista) · \
                     /goal [TEXTO|clear] fija o borra un objetivo persistente · /compact [N] resume la conversacion ahora \
                     (objetivo ~N tokens) · /autocompact N|off compacta sola al llegar a N tokens\n\
                     /reset nueva conversacion · /cd DIR cambiar carpeta de trabajo · /auto aprobar todo sin preguntar \
                     · /think razonamiento · /exit salir\n\
                     Los comandos de solo lectura y de build/test se ejecutan sin preguntar; el resto pide confirmacion salvo /auto."
                );
                continue;
            }
            _ => {}
        }
        history.push(Message { role: "user".into(), content: input });
        use std::sync::atomic::Ordering::Relaxed;
        crate::tui::INTERRUPT.store(false, Relaxed);
        crate::tui::BUSY.store(1, Relaxed);
        // auto-compact: si el contexto se acerca al limite, resumir antes de generar
        if let Some(th) = autocompact {
            let used = estimate_history(&engine, &history);
            if used >= th {
                let target = ((th * 3 / 5).max(1024)).min(engine.st.ctx.saturating_sub(256));
                // el mensaje actual no se resume: se aparta y se vuelve a añadir despues
                let last = history.pop();
                eprintln!("\x1b[2m(contexto {used} >= {th}; compactando a ~{target}...)\x1b[0m");
                match compact_history(&mut engine, &mut history, &base[0], target, sampler) {
                    Ok((b, a)) => eprintln!("(contexto compactado: {b} -> {a} tokens)"),
                    Err(e) => eprintln!("\x1b[33m(no se pudo compactar: {e})\x1b[0m"),
                }
                if let Some(m) = last {
                    history.push(m);
                }
                crate::tui::INTERRUPT.store(false, Relaxed);
            }
        }
        let turn_t0 = Instant::now();
        let mut turn_tok = 0usize;
        let mut turn_tools = 0usize;
        let steps = o.max_steps.max(1);
        // guarda la ultima llamada ejecutada (clave y salida) para detectar bucles
        let mut guard = LoopGuard::new();
        let mut last_result: Option<(String, String)> = None;
        // tras detectar un bucle se deja al modelo dar una respuesta final sin herramientas
        let mut no_tools = false;
        // veces que se ha empujado al modelo a seguir en este turno
        let mut nudges = 0usize;
        let max_nudges = if goal.is_some() { steps } else { 2 };
        for step in 0..steps {
            let text = engine.template.render(&history, o.think, "");
            let prompt = engine.tok.encode(&text, true, true);
            // con el razonamiento ya abierto por la plantilla, el texto empieza dentro de <think>
            let mut reply = if o.think == Some(true) && engine.template == crate::chat::Template::ChatMl { "<think>\n".to_string() } else { String::new() };
            let mut pr = Printer { shown: 0, hidden: false };
            let st = engine.generate(GenRequest { prompt, max_tokens: o.max_tokens, sampler: sampler.clone(), stop: stop.clone() }, &mut |t| {
                reply += t;
                pr.feed(&reply);
                !crate::tui::INTERRUPT.load(Relaxed)
            });
            turn_tok += st.gen_tokens;
            let interrupted = crate::tui::INTERRUPT.swap(false, Relaxed);
            if pr.shown > 0 {
                let mut so = std::io::stdout().lock();
                let _ = so.write_all(b"\x1b[0m");
                let _ = so.flush();
            }
            let call = if no_tools { None } else { parse_call(&reply) };
            // guardar el turno del asistente con la llamada bien cerrada
            let mut stored = if no_tools { strip_tool_call(&reply) } else { reply.trim_end().to_string() };
            if call.is_some() {
                match style {
                    Style::Hermes | Style::Xml => {
                        if stored.contains("<function=") && !stored.contains("</function>") {
                            stored += "\n</function>";
                        }
                        if !stored.contains("</tool_call>") {
                            stored += "\n</tool_call>";
                        }
                    }
                    Style::Ifm => {
                        if !stored.contains("</ifm|tool_call>") {
                            stored += "\n</ifm|tool_call>";
                        }
                        if !stored.contains("</ifm|tool_calls>") {
                            stored += "\n</ifm|tool_calls>";
                        }
                    }
                }
            }
            history.push(Message { role: "assistant".into(), content: stored });
            if interrupted {
                println!();
                eprintln!("\x1b[33m(respuesta detenida)\x1b[0m");
                break;
            }
            let Some(c) = call else {
                println!();
                // el modelo anuncio una accion (o pidio permiso) sin llamar a ninguna herramienta,
                // o hay un objetivo sin terminar: se le empuja a seguir en lugar de acabar el turno
                if !no_tools && nudges < max_nudges && step + 1 < steps {
                    if let Some(why) = needs_continue(&reply, goal.is_some(), turn_tools) {
                        nudges += 1;
                        eprintln!("\x1b[2m(continuando: {why})\x1b[0m");
                        let msg = if goal.is_some() {
                            format!("Continue working on the goal now: call the next tool. Do not ask me anything and do not just describe a plan. If the goal is completely achieved and verified, give the final summary ending with the line {GOAL_DONE}.")
                        } else {
                            "Do it now: call the right tool in this reply. You already have permission for every tool; do not ask me, do not just describe the plan. If the task is finished, give the final answer.".to_string()
                        };
                        history.push(Message { role: "user".into(), content: msg });
                        continue;
                    }
                }
                if !o.quiet {
                    eprintln!(
                        "\x1b[2m[{} tok prompt ({} en cache) {:.0} tok/s | {} tok {:.1} tok/s]\x1b[0m",
                        st.prompt_tokens,
                        st.cached_tokens,
                        st.prompt_tps(),
                        st.gen_tokens,
                        st.gen_tps()
                    );
                }
                break;
            };
            // bucle: si la misma herramienta con los mismos argumentos se repite
            // consecutivamente no se vuelve a ejecutar; se reutiliza el resultado y se
            // avisa al modelo. Tras varias repeticiones se bloquea y se pide una respuesta final.
            let key = format!("{}|{}", c.name, c.args.dump());
            match guard.check(&key) {
                Repeat::Fresh => {}
                Repeat::Retry => {
                    let prev = last_result.as_ref().filter(|(k, _)| *k == key).map(|(_, o)| o.as_str()).unwrap_or("(sin resultado previo)");
                    eprintln!("\x1b[2m(llamada repetida a {}: no se ejecuta otra vez; se reutiliza el resultado)\x1b[0m", c.name);
                    let out = if guard.consecutive <= 1 {
                        format!("This exact call was already executed and its result is below. Do not repeat it: use this result and do the NEXT step (read another file, edit/write it, check it), or give the final answer.\n\n{prev}")
                    } else {
                        format!("BLOCKED: this exact call has already run 3 times and will not run again. Choose a different action now, or answer the user with what you know.\n\n{prev}")
                    };
                    history.push(match style {
                        Style::Hermes | Style::Xml => Message { role: "user".into(), content: format!("<tool_response>\n{out}\n</tool_response>") },
                        Style::Ifm => Message { role: "tool".into(), content: out },
                    });
                    continue;
                }
                Repeat::Stop => {
                    eprintln!(
                        "\x1b[33m(bucle: el modelo repitio la misma llamada 4 veces seguidas; se bloquea y se le pide una respuesta final)\x1b[0m"
                    );
                    history.push(Message {
                        role: "user".into(),
                        content: "STOP: you repeated the exact same tool call too many times and it is now blocked. Do not call any tool again. Answer the user now with what you already know, or explain clearly what is blocking you and what you need.".into(),
                    });
                    no_tools = true;
                    continue;
                }
            }
            eprintln!("\n\x1b[1;35m⚙ {}\x1b[0m", describe(&c));
            turn_tools += 1;
            let name = c.name.clone();
            set_info(&|i| {
                i.tool = name.clone();
                i.tool_start = Some(Instant::now());
            });
            let out = exec_tool(&c, o.auto);
            last_result = Some((key, out.clone()));
            set_info(&|i| i.tool.clear());
            if crate::tui::INTERRUPT.swap(false, Relaxed) {
                eprintln!("\x1b[33m(detenido)\x1b[0m");
                break;
            }
            let preview: String = out.lines().take(4).collect::<Vec<_>>().join("\n");
            eprintln!("\x1b[2m{}{}\x1b[0m", preview, if out.lines().count() > 4 { "\n…" } else { "" });
            history.push(match style {
                Style::Hermes | Style::Xml => Message { role: "user".into(), content: format!("<tool_response>\n{out}\n</tool_response>") },
                Style::Ifm => Message { role: "tool".into(), content: out },
            });
            if step + 1 == steps {
                eprintln!("\x1b[33m(limite de {steps} pasos de herramientas alcanzado)\x1b[0m");
            }
        }
        crate::tui::BUSY.store(0, Relaxed);
        let dt = turn_t0.elapsed().as_secs_f64();
        let summary = format!("último turno: {turn_tok} tok en {dt:.1}s{}", if turn_tools > 0 { format!(", {turn_tools} herramienta(s)") } else { String::new() });
        set_info(&|i| i.last = summary.clone());
    }
    drop(bar);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_xml_tool_call() {
        let t = "<think>\nplan <tool_call>{\"name\":\"x\"}</tool_call>\n</think>\n\nVoy a escribir.\n<tool_call>\n<function=write_file>\n<parameter=path>\na.html\n</parameter>\n<parameter=content>\n<html>\n  \"hola\"\n</html>\n</parameter>\n</function>\n";
        let c = parse_call(t).unwrap();
        assert_eq!(c.name, "write_file");
        assert_eq!(arg(&c, "path"), "a.html");
        assert_eq!(arg(&c, "content"), "<html>\n  \"hola\"\n</html>");
        // sin cierres
        let c = parse_call("<tool_call>\n<function=read_file>\n<parameter=path>\nx.py").unwrap();
        assert_eq!(arg(&c, "path"), "x.py");
        // razonamiento sin cerrar: no hay llamada
        assert!(parse_call("<think>\n<tool_call>{\"name\":\"read_file\"}</tool_call>").is_none());
    }

    #[test]
    fn continue_heuristics() {
        assert!(needs_continue("Voy a leer el archivo para entenderlo.", false, 1).is_some());
        assert!(needs_continue("¿Puedes darme permiso para ejecutar ls?", false, 0).is_some());
        assert!(needs_continue("<think>\nx\n</think>\n\n", false, 0).is_some());
        assert!(needs_continue("He corregido el juego en index.html y lo verifique con check_file.", false, 3).is_none());
        assert!(needs_continue("Hecho.", true, 3).is_some());
        assert!(needs_continue("Listo.\nGOAL COMPLETE", true, 3).is_none());
    }

    #[test]
    fn check_html() {
        let d = std::env::temp_dir().join(format!("cardinal-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("x.html");
        std::fs::write(&f, "<html><img src=\"dino.png\"><script>let a = 'x;</script></html>").unwrap();
        let r = check_file(f.to_str().unwrap()).unwrap();
        assert!(r.contains("dino.png") && r.contains("JavaScript"), "{r}");
        std::fs::write(&f, "<html><script>let a = 1;</script></html>").unwrap();
        assert!(check_file(f.to_str().unwrap()).unwrap().contains("sin errores"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn edit() {
        let d = std::env::temp_dir().join(format!("cardinal-edit-{}.txt", std::process::id()));
        std::fs::write(&d, "a\nb\nc\nb\n").unwrap();
        let p = d.to_str().unwrap();
        assert!(edit_file(p, "b", "x", true).unwrap_err().contains("2 veces"));
        assert!(edit_file(p, "zz", "x", true).is_err());
        edit_file(p, "c\n", "C\n", true).unwrap();
        assert_eq!(std::fs::read_to_string(&d).unwrap(), "a\nb\nC\nb\n");
        let _ = std::fs::remove_file(&d);
    }

    #[test]
    fn parse_tool_call() {
        let c = parse_call("ok <tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"hola\"}}\n</tool_call>").unwrap();
        assert_eq!(c.name, "web_search");
        assert_eq!(arg(&c, "query"), "hola");
        let c = parse_call("<tool_call>{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}").unwrap();
        assert_eq!(arg(&c, "path"), "a.txt");
        let c = parse_call("<ifm|tool_calls>\n<ifm|tool_call>write_file\n<ifm|arg_key>path</ifm|arg_key>\n<ifm|arg_value>a.txt</ifm|arg_value>\n<ifm|arg_key>content</ifm|arg_key>\n<ifm|arg_value>hola\nmundo</ifm|arg_value>\n").unwrap();
        assert_eq!(c.name, "write_file");
        assert_eq!(arg(&c, "path"), "a.txt");
        assert_eq!(arg(&c, "content"), "hola\nmundo");
    }

    #[test]
    fn html() {
        let t = html_to_text("<html><head><title>x</title></head><body><script>var a=1;</script><p>Hola &amp; adi&oacute;s</p><div>Dos</div></body></html>");
        assert!(t.contains("Hola & adi"));
        assert!(t.contains("Dos"));
        assert!(!t.contains("var a"));
    }

    #[test]
    fn date() {
        assert_eq!(today().len(), 10);
    }

    #[test]
    fn command_trust() {
        // solo lectura: se ejecutan sin preguntar
        assert_eq!(classify_command("ls -la"), Trust::ReadOnly);
        assert_eq!(classify_command("cat src/main.rs | head -20"), Trust::ReadOnly);
        assert_eq!(classify_command("git status --short"), Trust::ReadOnly);
        assert_eq!(classify_command("git diff --stat"), Trust::ReadOnly);
        assert_eq!(classify_command("grep -rn TODO src/"), Trust::ReadOnly);
        assert_eq!(classify_command("cd src && ls"), Trust::ReadOnly);
        assert_eq!(classify_command("find . -name '*.rs'"), Trust::ReadOnly);
        // desarrollo: build/test se ejecutan sin preguntar
        assert_eq!(classify_command("cargo test"), Trust::Workspace);
        assert_eq!(classify_command("cargo build --release"), Trust::Workspace);
        assert_eq!(classify_command("cargo fmt --check"), Trust::Workspace);
        assert_eq!(classify_command("python3 -m pytest -q"), Trust::Workspace);
        assert_eq!(classify_command("npm test"), Trust::Workspace);
        // escrituras, borrados y comandos desconocidos: piden confirmacion
        assert_eq!(classify_command("cargo fmt"), Trust::Ask);
        assert_eq!(classify_command("git reset --hard"), Trust::Ask);
        assert_eq!(classify_command("git checkout main"), Trust::Ask);
        assert_eq!(classify_command("rm -rf target"), Trust::Ask);
        assert_eq!(classify_command("echo hola > f.txt"), Trust::Ask);
        assert_eq!(classify_command("echo $(rm x)"), Trust::Ask);
        assert_eq!(classify_command("comando-desconocido --x"), Trust::Ask);
    }

    #[test]
    fn amounts() {
        assert_eq!(parse_amount("16000"), Some(16000));
        assert_eq!(parse_amount("16k"), Some(16000));
        assert_eq!(parse_amount("1m"), Some(1_000_000));
        assert_eq!(parse_amount("0"), None);
        assert_eq!(parse_amount("mucho"), None);
    }

    #[test]
    fn b64url() {
        assert_eq!(b64url_decode("aHR0cHM6Ly9vd2FzcC5vcmc").as_deref(), Some("https://owasp.org"));
        assert_eq!(b64url_decode("aHR0cHM6Ly9vd2FzcC5vcmcvcHJvamVjdHMvanVpY2Utc2hvcA").as_deref(), Some("https://owasp.org/projects/juice-shop"));
        assert!(b64url_decode("").is_some());
        assert!(b64url_decode("!!").is_none());
    }

    #[test]
    fn bing_results() {
        let html = r#"<ol id="b_results">
<li class="b_algo" data-id><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;u=a1aHR0cHM6Ly9vd2FzcC5vcmcvcHJvamVjdHMvanVpY2Utc2hvcA&amp;ntb=1">OWASP Juice Shop</a></h2><div class="b_caption"><p>Insecure web application for security training.</p></div></li>
<li class="b_algo"><h2><a href="https://github.com/juice-shop/juice-shop">GitHub</a></h2><p>Probably the most modern insecure app.</p></li>
</ol>"#;
        let v = parse_bing(html);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].1, "https://owasp.org/projects/juice-shop");
        assert_eq!(v[0].0, "OWASP Juice Shop");
        assert!(v[0].2.contains("Insecure web application"));
        assert_eq!(v[1].1, "https://github.com/juice-shop/juice-shop");
    }

    #[test]
    fn ddg_results() {
        let html = r##"<div class="result"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fowasp.org%2Fprojects%2Fjuice-shop&amp;rut=abc">OWASP Juice Shop</a><a class="result__snippet" href="#">An insecure web application.</a></div>"##;
        let v = parse_ddg(html);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].1, "https://owasp.org/projects/juice-shop");
        assert_eq!(v[0].0, "OWASP Juice Shop");
        assert!(v[0].2.contains("insecure web application"));
    }

    #[test]
    fn loop_guard() {
        let mut g = LoopGuard::new();
        assert_eq!(g.check("a"), Repeat::Fresh);
        assert_eq!(g.check("a"), Repeat::Retry);
        assert_eq!(g.check("a"), Repeat::Retry);
        assert_eq!(g.check("a"), Repeat::Stop);
        // una llamada distinta reinicia el contador
        assert_eq!(g.check("b"), Repeat::Fresh);
        assert_eq!(g.check("b"), Repeat::Retry);
        assert_eq!(g.check("a"), Repeat::Fresh);
    }

    #[test]
    fn strip_calls() {
        let t = strip_tool_call("Voy a leer.\n<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(t, "Voy a leer.");
        assert_eq!(strip_tool_call("Hecho <tool_call>{\"name\":\"x\"}"), "Hecho");
    }

    /// Prueba real de red: `cargo test live_search -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live_search() {
        let r = web_search("OWASP Juice Shop").unwrap();
        println!("{r}");
        assert!(r.contains("http"), "{r}");
        assert!(!r.contains("Más información"), "{r}");
    }

    /// Prueba real de red: `cargo test live_fetch -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live_fetch() {
        let r = fetch_url("https://example.com/", None, None).unwrap();
        println!("{r}");
        assert!(r.starts_with("HTTP 200"), "{r}");
        assert!(r.len() > 40, "{r}");
    }

    /// Prueba real de red: `cargo test live_http_offset -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live_http_offset() {
        let a = http_request("GET", "https://example.com/", "", "", Some(200), None).unwrap();
        println!("{a}");
        assert!(a.starts_with("HTTP 200"), "{a}");
        assert!(a.contains("mostrando 0-200"), "{a}");
        let b = http_request("GET", "https://example.com/", "", "", Some(200), Some(200)).unwrap();
        println!("{b}");
        assert!(b.contains("mostrando 200-400"), "{b}");
        assert!(!b.contains("cuerpo IDENTICO"), "{b}");
    }

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("cardinal-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn read_parts() {
        let d = tmpdir("read");
        let f = d.join("big.txt");
        let body: String = (1..=300).map(|i| format!("linea {i}\n")).collect();
        std::fs::write(&f, body).unwrap();
        let p = f.to_str().unwrap();
        let r = read_file(p, Some(100), Some(5), Some(true), None).unwrap();
        assert!(r.contains("lineas 100-104 de 300"), "{r}");
        assert!(r.contains("   100\tlinea 100"), "{r}");
        assert!(r.contains("start=105"), "{r}");
        let r = read_file(p, Some(1), Some(2), None, None).unwrap();
        assert!(r.contains("linea 1\nlinea 2"), "{r}");
        assert!(!r.contains("\tlinea"), "{r}");
        assert!(read_file(p, Some(999), None, None, None).is_err());
        // una linea gigante (JS minificado) se recorta y no copa la lectura
        let g = d.join("min.js");
        std::fs::write(&g, format!("var x = \"{}\";\n", "a".repeat(5000))).unwrap();
        let r = read_file(g.to_str().unwrap(), None, None, None, None).unwrap();
        assert!(r.contains("linea recortada: 5011 caracteres"), "{r}");
        assert!(r.len() < 3000, "{}", r.len());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn line_edit_tools() {
        let d = tmpdir("editlines");
        let f = d.join("x.txt");
        std::fs::write(&f, "a\nb\nc\nd\n").unwrap();
        let p = f.to_str().unwrap();
        edit_lines(p, 2, 3, "B\nC2", true).unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "a\nB\nC2\nd\n");
        insert_lines(p, 0, "top", true).unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "top\na\nB\nC2\nd\n");
        insert_lines(p, 3, "after-b", true).unwrap();
        assert!(std::fs::read_to_string(&f).unwrap().contains("a\nB\nafter-b\nC2"));
        append_file(p, "end\n", true).unwrap();
        assert!(std::fs::read_to_string(&f).unwrap().ends_with("end\n"));
        edit_lines(p, 1, 1, "", true).unwrap();
        assert!(!std::fs::read_to_string(&f).unwrap().starts_with("top\n"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn find_and_search() {
        let d = tmpdir("find");
        std::fs::create_dir_all(d.join("src")).unwrap();
        std::fs::write(d.join("src/a.rs"), "fn main() { let needle = 1; }\n").unwrap();
        std::fs::write(d.join("src/b.txt"), "needle\n").unwrap();
        let p = d.to_str().unwrap();
        let r = find_files("*.rs", p, None).unwrap();
        assert!(r.contains("a.rs") && !r.contains("b.txt"), "{r}");
        let r = search_files("needle", p, Some("*.rs"), None, None, None).unwrap();
        assert!(r.contains("a.rs") && r.contains("needle"), "{r}");
        let r = search_files("NEEDLE", p, None, None, None, Some(true)).unwrap();
        assert!(r.contains("a.rs") && r.contains("b.txt"), "{r}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn repeat_detection() {
        let cache: std::sync::Mutex<Option<(u64, usize, usize)>> = std::sync::Mutex::new(None);
        assert!(!repeated_body(&cache, "misma pagina", 100));
        assert!(repeated_body(&cache, "misma pagina", 100));
        // pedir mas caracteres no se bloquea
        assert!(!repeated_body(&cache, "misma pagina", 200));
        assert!(!repeated_body(&cache, "otra pagina", 100));
    }
}
