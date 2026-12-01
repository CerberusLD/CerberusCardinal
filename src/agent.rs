//! Cardinal: mini agente en la consola. El modelo local puede llamar herramientas
//! (buscar en internet, leer paginas, leer/escribir archivos, listar carpetas y
//! ejecutar comandos) con bloques `<tool_call>{json}</tool_call>`, el formato con
//! el que se entrenan Qwen y muchos otros modelos. Las acciones que modifican el
//! sistema (escribir archivos, ejecutar comandos) piden confirmacion salvo con /auto.

use crate::chat::Message;
use crate::engine::{Engine, GenRequest};
use crate::json::Json;
use crate::sampler::SamplerCfg;
use std::io::{BufRead, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_STEPS: usize = 15;
const MAX_TOOL_OUT: usize = 6000;
const UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36";

pub struct AgentOpts {
    pub think: Option<bool>,
    pub max_tokens: usize,
    pub quiet: bool,
    pub auto: bool,
    pub system: Option<String>,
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

const TOOLS: &[(&str, &str, &[(&str, &str)])] = &[
    ("web_search", "Search the internet. Returns titles, URLs and snippets.", &[("query", "search terms")]),
    ("fetch_url", "Download a web page and return its readable text.", &[("url", "full URL starting with http:// or https://")]),
    ("read_file", "Read a text file.", &[("path", "file path")]),
    ("write_file", "Create or overwrite a text file with the given full content.", &[("path", "file path"), ("content", "full text content of the file")]),
    ("list_dir", "List the files in a folder.", &[("path", "folder path, '.' for the working directory")]),
    ("run_command", "Run a bash command in the working directory and return its output.", &[("command", "bash command line")]),
];

/// Formato de llamada a herramientas que espera cada familia de modelos.
#[derive(Clone, Copy, PartialEq)]
enum Style {
    /// `<tool_call>{json}</tool_call>`; respuesta en un turno de usuario `<tool_response>` (Qwen, Hermes...)
    Hermes,
    /// `<ifm|tool_calls><ifm|tool_call>nombre <ifm|arg_key>..</ifm|arg_key><ifm|arg_value>..</ifm|arg_value>`; respuesta con rol `tool`
    Ifm,
}

fn intro(extra: Option<&str>) -> String {
    let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| ".".into());
    let mut s = format!(
        "You are Cardinal, a helpful AI assistant running locally on the user's Linux computer, with tools to search the internet, read web pages, read and write files and run commands.\n\
         Current date: {}. Working directory: {cwd}.\n\
         Use tools whenever you need current information or need to act on files or the system; call one tool at a time and wait for its result. \
         Never invent tool results or facts: base answers about current events or versions on what the tools returned. \
         Never say you created a file or ran a command unless you actually called the tool and got its result. \
         When you have what you need, give the final answer to the user, in the same language the user writes in.",
        today()
    );
    if let Some(e) = extra {
        s += "\n\n";
        s += e;
    }
    s
}

fn system_prompt(style: Style, extra: Option<&str>) -> String {
    match style {
        Style::Hermes => {
            let mut s = intro(extra);
            s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
            for (n, d, ps) in TOOLS {
                let props: Vec<String> = ps.iter().map(|(k, pd)| format!("\"{k}\": {{\"type\": \"string\", \"description\": \"{pd}\"}}")).collect();
                let req: Vec<String> = ps.iter().map(|(k, _)| format!("\"{k}\"")).collect();
                s += &format!(
                    "\n{{\"type\": \"function\", \"function\": {{\"name\": \"{n}\", \"description\": \"{d}\", \"parameters\": {{\"type\": \"object\", \"properties\": {{{}}}, \"required\": [{}]}}}}}}",
                    props.join(", "),
                    req.join(", ")
                );
            }
            s += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
            s
        }
        Style::Ifm => {
            let mut s = String::from("# Tools\nYou may call one or more tools to assist with the user query.\n\nAvailable tools are:\n\n<ifm|tools>");
            for (n, d, ps) in TOOLS {
                s += &format!("\n## {n}\n{d}\n\n**Parameters**");
                for (k, pd) in ps.iter() {
                    s += &format!("\n- `{k}` *(string, required)* - {pd}");
                }
            }
            s += "\n</ifm|tools>\n\nWhen calling tools, you MUST follow the tool-call format below:\n\n";
            s += "Wrap all tool calls in a single <ifm|tool_calls></ifm|tool_calls> block. For each call, write the function name at the start of <ifm|tool_call>, followed by paired <ifm|arg_key> and <ifm|arg_value> tags for each argument:\n\n<ifm|tool_calls>\n<ifm|tool_call>$FUNCTION_NAME\n<ifm|arg_key>$PARAMETER_NAME</ifm|arg_key>\n<ifm|arg_value>$PARAMETER_VALUE</ifm|arg_value>\n...\n</ifm|tool_call>\n</ifm|tool_calls>\n\nString and scalar parameters should be written as plain text. Array and object parameters should be written as JSON literals.";
            s += "\n\n";
            s += &intro(extra);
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

fn curl(url: &str, timeout_s: u64) -> Result<String, String> {
    let mut c = Command::new("curl");
    c.args(["-sSL", "--compressed", "--max-time", &timeout_s.to_string(), "-A", UA, url]);
    let (code, out) = run_capture(c, Duration::from_secs(timeout_s + 5), 4 << 20)?;
    if code != 0 {
        return Err(format!("curl fallo ({code}): {}", out.trim()));
    }
    Ok(out)
}

// ------------------------------------------------------------------ herramientas

fn curl_h(url: &str, headers: &[String], timeout_s: u64) -> Result<String, String> {
    let mut c = Command::new("curl");
    c.args(["-sSL", "--compressed", "--max-time", &timeout_s.to_string(), "-A", UA]);
    for h in headers {
        c.args(["-H", h]);
    }
    c.arg(url);
    let (code, out) = run_capture(c, Duration::from_secs(timeout_s + 5), 4 << 20)?;
    if code != 0 {
        return Err(format!("curl fallo ({code})"));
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

/// Pagina HTML de DuckDuckGo; si responde con su verificacion anti-bots se descarta.
fn search_ddg(q: &str) -> Result<Vec<(String, String, String)>, String> {
    let html = curl(&format!("https://html.duckduckgo.com/html/?q={}", url_encode(q)), 15)?;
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
            res.push((t.clone(), format!("https://{lang}.wikipedia.org/wiki/{}", url_encode(&t.replace(' ', "_")).replace('+', "_")), sn));
        }
    }
    Ok(res)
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
    tries.push(("duckduckgo", Box::new(|| search_ddg(q))));
    tries.push(("wikipedia", Box::new(|| search_wiki(q))));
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

fn fetch_url(url: &str) -> Result<String, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("la URL debe empezar por http:// o https://".into());
    }
    let body = curl(url, 20)?;
    let t = if body.contains("<html") || body.contains("<HTML") || body.contains("<body") || body.contains("<div") {
        html_to_text(&body)
    } else {
        body
    };
    Ok(truncate(&t, MAX_TOOL_OUT))
}

fn read_file(p: &str) -> Result<String, String> {
    let b = std::fs::read(expand_path(p)).map_err(|e| format!("{p}: {e}"))?;
    Ok(truncate(&String::from_utf8_lossy(&b), MAX_TOOL_OUT))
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
    Ok(truncate(&v.join("\n"), MAX_TOOL_OUT))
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

fn exec_tool(c: &Call, auto: bool) -> String {
    let r = match c.name.as_str() {
        "web_search" | "search" => web_search(arg(c, "query")),
        "fetch_url" | "fetch" | "open_url" => fetch_url(arg(c, "url")),
        "read_file" => read_file(arg(c, "path")),
        "list_dir" | "list_files" => list_dir(arg(c, "path")),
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
        "run_command" | "shell" | "bash" => {
            let cmd = arg(c, "command");
            if cmd.is_empty() {
                Err("falta \"command\"".into())
            } else {
                match if auto { Ok(true) } else { ask_yes(&format!("¿Ejecutar: {cmd} ?")) } {
                    Ok(true) => {
                        let mut k = Command::new("bash");
                        k.args(["-c", cmd]);
                        run_capture(k, Duration::from_secs(120), MAX_TOOL_OUT).map(|(code, out)| format!("codigo de salida: {code}\n{out}"))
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

/// Extrae la primera llamada a herramienta (las etiquetas de cierre pueden faltar).
fn parse_call(text: &str) -> Option<Call> {
    if let Some(body) = between(text, "<tool_call>", "</tool_call>") {
        return parse_json_call(body);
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
    let main = ["query", "url", "path", "command"].iter().find_map(|k| c.args.get(k).and_then(|v| v.str())).unwrap_or("");
    let main = if main.chars().count() > 90 { format!("{}…", main.chars().take(90).collect::<String>()) } else { main.to_string() };
    format!("{}({})", c.name, main)
}

// ------------------------------------------------------------------ bucle

/// Imprime el texto del modelo en streaming, ocultando el bloque <tool_call>
/// y mostrando el razonamiento atenuado.
struct Printer {
    shown: usize,
    hidden: bool,
}

const TAGS: [&str; 2] = ["<tool_call>", "<ifm|tool_call"];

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

pub fn run(engine: &mut Engine, sampler: &SamplerCfg, stops: &[String], o: &mut AgentOpts, model_name: &str) -> Result<(), String> {
    let style = if engine.template == crate::chat::Template::Ifm { Style::Ifm } else { Style::Hermes };
    let mut stop = stops.to_vec();
    match style {
        Style::Hermes => stop.extend(["</tool_call>".to_string(), "<tool_response>".to_string()]),
        Style::Ifm => stop.extend(["</ifm|tool_call>".to_string(), "</ifm|tool_calls>".to_string()]),
    }
    let mut base = vec![Message { role: "system".into(), content: system_prompt(style, o.system.as_deref()) }];
    let mut history = base.clone();
    let device = if engine.gpu.is_some() { "GPU+CPU" } else { "CPU" };
    eprintln!(
        "\n\x1b[1;31m  ◆ Cardinal\x1b[0m  agente local · \x1b[1m{model_name}\x1b[0m · contexto {} · {device}\n\
         \x1b[2m  Busca en internet, lee paginas, lee/escribe archivos y ejecuta comandos.\n\
         \x1b[2m  Carpeta de trabajo: {}\n\
         \x1b[2m  /reset nueva conversacion · /cd DIR carpeta de trabajo · /auto aprobar acciones ({}) · /think razonamiento · /exit salir · Ctrl+C detiene la respuesta\x1b[0m\n",
        engine.st.ctx,
        std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_default(),
        if o.auto { "si" } else { "no" }
    );
    crate::tui::install_sigint();
    let bar = crate::tui::StatusBar::new(
        engine.live.clone(),
        crate::tui::Info { model: model_name.to_string(), ctx: engine.st.ctx, device: device.into(), auto: o.auto, ..Default::default() },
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
        match line.trim() {
            "" => continue,
            "/exit" | "/bye" | "/quit" | "/salir" => break,
            "/reset" | "/clear" => {
                history = base.clone();
                engine.reset();
                eprintln!("(conversacion reiniciada)");
                continue;
            }
            "/auto" => {
                o.auto = !o.auto;
                let a = o.auto;
                set_info(&|i| i.auto = a);
                eprintln!("(aprobacion automatica: {})", if o.auto { "activada — el agente escribira y ejecutara sin preguntar" } else { "desactivada" });
                continue;
            }
            "/think" => {
                o.think = if o.think == Some(false) { None } else { Some(false) };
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
                            base[0].content = system_prompt(style, o.system.as_deref());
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
                eprintln!("/reset nueva conversacion | /cd DIR cambiar carpeta de trabajo | /auto aprobar acciones sin preguntar | /think activar o desactivar razonamiento | /exit salir");
                continue;
            }
            _ => {}
        }
        history.push(Message { role: "user".into(), content: line });
        use std::sync::atomic::Ordering::Relaxed;
        crate::tui::INTERRUPT.store(false, Relaxed);
        crate::tui::BUSY.store(1, Relaxed);
        let turn_t0 = Instant::now();
        let mut turn_tok = 0usize;
        let mut turn_tools = 0usize;
        for step in 0..MAX_STEPS {
            let text = engine.template.render(&history, o.think, "");
            let prompt = engine.tok.encode(&text, true, true);
            let mut reply = String::new();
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
            let call = parse_call(&reply);
            // guardar el turno del asistente con la llamada bien cerrada
            let mut stored = reply.trim_end().to_string();
            if call.is_some() {
                match style {
                    Style::Hermes if !stored.contains("</tool_call>") => stored += "\n</tool_call>",
                    Style::Ifm => {
                        if !stored.contains("</ifm|tool_call>") {
                            stored += "\n</ifm|tool_call>";
                        }
                        if !stored.contains("</ifm|tool_calls>") {
                            stored += "\n</ifm|tool_calls>";
                        }
                    }
                    _ => {}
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
            eprintln!("\n\x1b[1;35m⚙ {}\x1b[0m", describe(&c));
            turn_tools += 1;
            let name = c.name.clone();
            set_info(&|i| {
                i.tool = name.clone();
                i.tool_start = Some(Instant::now());
            });
            let out = exec_tool(&c, o.auto);
            set_info(&|i| i.tool.clear());
            if crate::tui::INTERRUPT.swap(false, Relaxed) {
                eprintln!("\x1b[33m(detenido)\x1b[0m");
                break;
            }
            let preview: String = out.lines().take(4).collect::<Vec<_>>().join("\n");
            eprintln!("\x1b[2m{}{}\x1b[0m", preview, if out.lines().count() > 4 { "\n…" } else { "" });
            history.push(match style {
                Style::Hermes => Message { role: "user".into(), content: format!("<tool_response>\n{out}\n</tool_response>") },
                Style::Ifm => Message { role: "tool".into(), content: out },
            });
            if step + 1 == MAX_STEPS {
                eprintln!("\x1b[33m(limite de {MAX_STEPS} pasos de herramientas alcanzado)\x1b[0m");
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
}
