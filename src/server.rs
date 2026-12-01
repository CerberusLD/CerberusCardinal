//! Servidor HTTP compatible con la API de Ollama (/api/generate, /api/chat, ...)
//! y con la API de OpenAI (/v1/chat/completions, /v1/completions, /v1/models).
//! Cualquier cliente de Ollama/OpenAI puede apuntar aqui sin cambios.

use crate::chat::Message;
use crate::engine::{Engine, GenRequest, GenStats};
use crate::json::{obj, Json};
use crate::sampler::SamplerCfg;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone)]
pub struct Defaults {
    pub sampler: SamplerCfg,
    pub stop: Vec<String>,
    pub system: Option<String>,
    pub think: Option<bool>,
    pub max_tokens: usize,
}

struct Shared {
    engine: Mutex<Engine>,
    defaults: Defaults,
    model_name: String,
    model_size: u64,
    family: String,
    quant: String,
}

pub fn serve(engine: Engine, defaults: Defaults, addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let model_size = engine.model.gguf.mmap.len() as u64;
    let shared = Arc::new(Shared {
        model_name: engine.name.clone(),
        family: engine.model.cfg.arch.clone(),
        quant: engine.model.quant_summary(),
        model_size,
        engine: Mutex::new(engine),
        defaults,
    });
    eprintln!("[cerberus] servidor escuchando en http://{addr}  (API Ollama + OpenAI)");
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let sh = shared.clone();
        std::thread::spawn(move || {
            let _ = stream.set_nodelay(true);
            if let Err(e) = handle(stream, &sh) {
                if e.kind() != std::io::ErrorKind::BrokenPipe {
                    eprintln!("[cerberus] error de conexion: {e}");
                }
            }
        });
    }
    Ok(())
}

struct Req {
    method: String,
    path: String,
    body: String,
}

fn read_req(s: &mut TcpStream) -> std::io::Result<Option<Req>> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut it = line.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let path = it.next().unwrap_or("/").split('?').next().unwrap_or("/").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 {
            break;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; len.min(64 << 20)];
    r.read_exact(&mut body)?;
    Ok(Some(Req { method, path, body: String::from_utf8_lossy(&body).into_owned() }))
}

fn respond(s: &mut TcpStream, code: u16, ctype: &str, body: &str) -> std::io::Result<()> {
    let reason = match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    write!(
        s,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    s.flush()
}

fn json_resp(s: &mut TcpStream, code: u16, j: &Json) -> std::io::Result<()> {
    respond(s, code, "application/json; charset=utf-8", &j.dump())
}

fn err(s: &mut TcpStream, code: u16, msg: &str) -> std::io::Result<()> {
    json_resp(s, code, &obj(vec![("error", msg.into())]))
}

struct Chunked<'a> {
    s: &'a mut TcpStream,
    ok: bool,
}

impl<'a> Chunked<'a> {
    fn start(s: &'a mut TcpStream, ctype: &str) -> std::io::Result<Chunked<'a>> {
        write!(
            s,
            "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
        )?;
        s.flush()?;
        Ok(Chunked { s, ok: true })
    }
    fn send(&mut self, data: &str) -> bool {
        if !self.ok || data.is_empty() {
            return self.ok;
        }
        let r = write!(self.s, "{:x}\r\n{data}\r\n", data.len()).and_then(|_| self.s.flush());
        self.ok = r.is_ok();
        self.ok
    }
    fn end(&mut self) {
        if self.ok {
            let _ = write!(self.s, "0\r\n\r\n");
            let _ = self.s.flush();
        }
    }
}

pub fn iso_now() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // civil_from_days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dd = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{dd:02}T{:02}:{:02}:{:02}.{:09}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60,
        d.subsec_nanos()
    )
}

/// Opciones de muestreo desde `options` (Ollama) o del cuerpo (OpenAI).
fn sampler_from(j: Option<&Json>, d: &Defaults) -> (SamplerCfg, Vec<String>, usize) {
    let mut s = d.sampler.clone();
    let mut stop = d.stop.clone();
    let mut max = d.max_tokens;
    if let Some(o) = j {
        crate::ollama::apply_params(o, &mut s, &mut stop);
        if let Some(st) = o.get("stop").and_then(|v| v.str()) {
            stop.push(st.to_string());
        }
        for k in ["num_predict", "max_tokens", "max_completion_tokens"] {
            if let Some(n) = o.get(k).and_then(|v| v.num()) {
                max = if n < 0.0 { 0 } else { n as usize };
            }
        }
    }
    (s, stop, max)
}

fn parse_messages(j: &Json) -> Vec<Message> {
    let mut out = Vec::new();
    for m in j.get("messages").and_then(|v| v.arr()).unwrap_or(&[]) {
        let role = m.get("role").and_then(|v| v.str()).unwrap_or("user").to_string();
        let content = match m.get("content") {
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Arr(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        out.push(Message { role, content });
    }
    out
}

fn ns(ms: f64) -> Json {
    Json::Num((ms * 1e6).round())
}

fn stats_fields(st: &GenStats, total_ms: f64, load_ms: f64) -> Vec<(&'static str, Json)> {
    vec![
        ("done_reason", st.stop_reason.into()),
        ("total_duration", ns(total_ms)),
        ("load_duration", ns(load_ms)),
        ("prompt_eval_count", st.prompt_tokens.into()),
        ("prompt_eval_duration", ns(st.prompt_ms)),
        ("eval_count", st.gen_tokens.into()),
        ("eval_duration", ns(st.gen_ms)),
    ]
}

fn handle(mut s: TcpStream, sh: &Shared) -> std::io::Result<()> {
    let Some(req) = read_req(&mut s)? else { return Ok(()) };
    if req.method == "OPTIONS" {
        return respond(&mut s, 204, "text/plain", "");
    }
    let body = if req.body.trim().is_empty() { Json::Obj(Default::default()) } else {
        match Json::parse(&req.body) {
            Ok(j) => j,
            Err(e) => return err(&mut s, 400, &format!("JSON invalido: {e}")),
        }
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("HEAD", "/") => respond(&mut s, 200, "text/plain", "CerberusCardinal is running"),
        ("GET", "/api/version") => json_resp(&mut s, 200, &obj(vec![("version", concat!(env!("CARGO_PKG_VERSION"), "-cerberus").into())])),
        ("GET", "/api/tags") | ("GET", "/api/ps") => {
            let m = obj(vec![
                ("name", sh.model_name.clone().into()),
                ("model", sh.model_name.clone().into()),
                ("size", sh.model_size.into()),
                ("modified_at", iso_now().into()),
                ("digest", "".into()),
                (
                    "details",
                    obj(vec![
                        ("format", "gguf".into()),
                        ("family", sh.family.clone().into()),
                        ("quantization_level", sh.quant.clone().into()),
                    ]),
                ),
            ]);
            json_resp(&mut s, 200, &obj(vec![("models", Json::Arr(vec![m]))]))
        }
        ("POST", "/api/show") => {
            let e = sh.engine.lock().unwrap();
            let c = &e.model.cfg;
            json_resp(
                &mut s,
                200,
                &obj(vec![
                    ("details", obj(vec![("format", "gguf".into()), ("family", c.arch.clone().into()), ("quantization_level", sh.quant.clone().into())])),
                    (
                        "model_info",
                        obj(vec![
                            ("general.architecture", c.arch.clone().into()),
                            ("block_count", c.n_layer.into()),
                            ("embedding_length", c.dim.into()),
                            ("context_length", c.ctx_train.into()),
                        ]),
                    ),
                    ("capabilities", Json::Arr(vec!["completion".into()])),
                ]),
            )
        }
        ("GET", "/v1/models") => json_resp(
            &mut s,
            200,
            &obj(vec![
                ("object", "list".into()),
                ("data", Json::Arr(vec![obj(vec![("id", sh.model_name.clone().into()), ("object", "model".into()), ("owned_by", "cerberus".into())])])),
            ]),
        ),
        ("POST", "/api/generate") => api_generate(&mut s, sh, &body),
        ("POST", "/api/chat") => api_chat(&mut s, sh, &body),
        ("POST", "/v1/chat/completions") => openai_chat(&mut s, sh, &body, true),
        ("POST", "/v1/completions") => openai_chat(&mut s, sh, &body, false),
        _ => err(&mut s, 404, "ruta no encontrada"),
    }
}

fn think_of(body: &Json, d: &Defaults) -> Option<bool> {
    match body.get("think") {
        Some(Json::Bool(b)) => Some(*b),
        _ => d.think,
    }
}

fn run_gen(
    sh: &Shared,
    prompt_text: &str,
    sampler: SamplerCfg,
    stop: Vec<String>,
    max: usize,
    on: &mut dyn FnMut(&str) -> bool,
) -> (GenStats, f64) {
    let mut e = sh.engine.lock().unwrap();
    let prompt = e.tok.encode(prompt_text, true, true);
    let st = e.generate(GenRequest { prompt, max_tokens: max, sampler, stop }, on);
    let load_ms = st.prepare_ms;
    (st, load_ms)
}

fn api_generate(s: &mut TcpStream, sh: &Shared, body: &Json) -> std::io::Result<()> {
    let t0 = Instant::now();
    let prompt = body.get("prompt").and_then(|v| v.str()).unwrap_or("");
    let stream = body.get("stream").and_then(|v| v.bool()).unwrap_or(true);
    let raw = body.get("raw").and_then(|v| v.bool()).unwrap_or(false);
    let (sampler, stop, max) = sampler_from(body.get("options"), &sh.defaults);
    let model = sh.model_name.clone();
    if prompt.is_empty() {
        return json_resp(s, 200, &obj(vec![("model", model.into()), ("created_at", iso_now().into()), ("response", "".into()), ("done", true.into())]));
    }
    let text = if raw {
        prompt.to_string()
    } else {
        let e = sh.engine.lock().unwrap();
        let mut msgs = Vec::new();
        let sys = body.get("system").and_then(|v| v.str()).map(|x| x.to_string()).or(sh.defaults.system.clone());
        if let Some(sys) = sys {
            msgs.push(Message { role: "system".into(), content: sys });
        }
        msgs.push(Message { role: "user".into(), content: prompt.to_string() });
        e.template.render(&msgs, think_of(body, &sh.defaults), "")
    };
    let mut out = String::new();
    let (st, load) = run_gen(sh, &text, sampler, stop, max, &mut |t| {
        out += t;
        true
    });
    let cleaned = strip_think(&out);
    if stream {
        let mut ch = Chunked::start(s, "application/x-ndjson")?;
        let j = obj(vec![("model", model.clone().into()), ("created_at", iso_now().into()), ("response", cleaned.clone().into()), ("done", false.into())]);
        ch.send(&(j.dump() + "\n"));
        let mut f = vec![("model", model.clone().into()), ("created_at", iso_now().into()), ("response", "".into()), ("done", true.into())];
        f.extend(stats_fields(&st, t0.elapsed().as_secs_f64() * 1000.0, load));
        ch.send(&(obj(f).dump() + "\n"));
        ch.end();
        Ok(())
    } else {
        let mut f = vec![("model", model.into()), ("created_at", iso_now().into()), ("response", cleaned.into()), ("done", true.into())];
        f.extend(stats_fields(&st, t0.elapsed().as_secs_f64() * 1000.0, load));
        json_resp(s, 200, &obj(f))
    }
}

fn build_chat_prompt(sh: &Shared, mut msgs: Vec<Message>, think: Option<bool>) -> String {
    if !msgs.iter().any(|m| m.role == "system") {
        if let Some(sys) = &sh.defaults.system {
            msgs.insert(0, Message { role: "system".into(), content: sys.clone() });
        }
    }
    let e = sh.engine.lock().unwrap();
    e.template.render(&msgs, think, "")
}

fn api_chat(s: &mut TcpStream, sh: &Shared, body: &Json) -> std::io::Result<()> {
    let t0 = Instant::now();
    let msgs = parse_messages(body);
    let stream = body.get("stream").and_then(|v| v.bool()).unwrap_or(true);
    let (sampler, stop, max) = sampler_from(body.get("options"), &sh.defaults);
    let model = sh.model_name.clone();
    if msgs.is_empty() {
        return json_resp(s, 200, &obj(vec![("model", model.into()), ("created_at", iso_now().into()), ("message", obj(vec![("role", "assistant".into()), ("content", "".into())])), ("done", true.into())]));
    }
    let text = build_chat_prompt(sh, msgs, think_of(body, &sh.defaults));
    let msg = |c: &str| obj(vec![("role", "assistant".into()), ("content", c.into())]);
    let mut out = String::new();
    let (st, load) = run_gen(sh, &text, sampler, stop, max, &mut |t| {
        out += t;
        true
    });
    let cleaned = strip_think(&out);
    if stream {
        let mut ch = Chunked::start(s, "application/x-ndjson")?;
        let j = obj(vec![("model", model.clone().into()), ("created_at", iso_now().into()), ("message", msg(&cleaned)), ("done", false.into())]);
        ch.send(&(j.dump() + "\n"));
        let mut f = vec![("model", model.clone().into()), ("created_at", iso_now().into()), ("message", msg("")), ("done", true.into())];
        f.extend(stats_fields(&st, t0.elapsed().as_secs_f64() * 1000.0, load));
        ch.send(&(obj(f).dump() + "\n"));
        ch.end();
        Ok(())
    } else {
        let mut f = vec![("model", model.into()), ("created_at", iso_now().into()), ("message", msg(&cleaned)), ("done", true.into())];
        f.extend(stats_fields(&st, t0.elapsed().as_secs_f64() * 1000.0, load));
        json_resp(s, 200, &obj(f))
    }
}

/// Quita bloques <think>...</think> (incluidos los no cerrados) del texto generado.
fn strip_think(s: &str) -> String {
    let mut out = String::new();
    let mut i = 0;
    loop {
        match s[i..].find("<think>") {
            Some(pos) => {
                out.push_str(&s[i..i + pos]);
                let after = i + pos + "<think>".len();
                match s[after..].find("</think>") {
                    Some(end) => { i = after + end + "</think>".len(); }
                    None => break,
                }
            }
            None => { out.push_str(&s[i..]); break; }
        }
    }
    out
}

/// Extrae llamadas a herramientas del texto. Devuelve (lista de tool_calls en formato
/// OpenAI, texto limpio sin los bloques de llamada).
fn parse_tool_calls(s: &str) -> (Vec<Json>, String) {
    let mut calls: Vec<Json> = Vec::new();
    let mut clean = String::new();
    let mut i = 0;
    while i < s.len() {
        // localizar siguiente <tool_call>
        let Some(rel) = s[i..].find("<tool_call>") else {
            clean.push_str(&s[i..]);
            break;
        };
        clean.push_str(&s[i..i + rel]);
        let start = i + rel + "<tool_call>".len();
        // buscar cierre
        let end_rel = s[start..].find("</tool_call>");
        let (block, consumed) = match end_rel {
            Some(er) => (&s[start..start + er], start + er + "</tool_call>".len()),
            None => (&s[start..], s.len()),
        };
        // intentar Hermes/JSON
        let trimmed = block.trim();
        if let Ok(j) = Json::parse(trimmed) {
            // forma {"name":..., "arguments":...} o {"function":{"name":...,"arguments":...}}
            let (name, args) = if let Some(f) = j.get("function") {
                (f.get("name").and_then(|v| v.str()).unwrap_or("").to_string(),
                 f.get("arguments").cloned().unwrap_or(Json::Obj(std::collections::BTreeMap::new())))
            } else {
                (j.get("name").and_then(|v| v.str()).unwrap_or("").to_string(),
                 j.get("arguments").cloned().unwrap_or(Json::Obj(std::collections::BTreeMap::new())))
            };
            if !name.is_empty() {
                let args_str = match args {
                    Json::Str(x) => x,
                    other => other.dump(),
                };
                let idx = calls.len();
                calls.push(obj(vec![
                    ("id", format!("call_{}", idx + 1).into()),
                    ("type", "function".into()),
                    ("function", obj(vec![("name", name.into()), ("arguments", args_str.into())])),
                ]));
            }
        } else {
            // formato XML de Cardinal: <function=NAME> ... <parameter=KEY> VAL </parameter> ...
            // extraer nombre
            let mut name = String::new();
            if let Some(fr) = block.find("<function=") {
                let after = fr + "<function=".len();
                // hasta '>' o newline
                let rest = &block[after..];
                let endn = rest.find(|c: char| c == '>' || c == '\n' || c == ' ').unwrap_or(rest.len());
                name = rest[..endn].trim().to_string();
            }
            if !name.is_empty() {
                // extraer parametros
                let mut args_map: std::collections::BTreeMap<String, Json> = std::collections::BTreeMap::new();
                let mut search = 0usize;
                while let Some(pr) = block[search..].find("<parameter=") {
                    let pstart = search + pr + "<parameter=".len();
                    let rest = &block[pstart..];
                    let keyend = rest.find('>').unwrap_or(rest.len());
                    let key = rest[..keyend].trim().to_string();
                    let vstart = pstart + keyend + 1;
                    // buscar </parameter>
                    let vrel = block[vstart..].find("</parameter>").unwrap_or(block.len() - vstart);
                    let val = block[vstart..vstart + vrel].trim().to_string();
                    if !key.is_empty() {
                        args_map.insert(key, val.into());
                    }
                    search = vstart + vrel;
                }
                let args_str = Json::Obj(args_map).dump();
                let idx = calls.len();
                calls.push(obj(vec![
                    ("id", format!("call_{}", idx + 1).into()),
                    ("type", "function".into()),
                    ("function", obj(vec![("name", name.into()), ("arguments", args_str.into())])),
                ]));
            } else {
                // no se pudo parsear: dejar el bloque en el texto
                clean.push_str(&s[i + rel..consumed]);
                i = consumed;
                continue;
            }
        }
        i = consumed;
    }
    (calls, clean)
}

/// Construye un bloque de texto describiendo las herramientas disponibles para inyectar
/// en el prompt del sistema.
fn tools_prompt(body: &Json) -> Option<String> {
    let tools = body.get("tools").and_then(|v| v.arr())?;
    if tools.is_empty() { return None; }
    let mut s = String::from("\n\nYou have access to the following tools. To call a tool, output a <tool_call> block containing a JSON object with \"name\" and \"arguments\" (arguments as an object). You may call multiple tools.\n\nAvailable tools:\n");
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name").and_then(|v| v.str()).unwrap_or("");
        let desc = f.get("description").and_then(|v| v.str()).unwrap_or("");
        let params = f.get("parameters").map(|p| p.dump()).unwrap_or_else(|| "{}".into());
        s.push_str(&format!("- {}: {}
  parameters: {}
", name, desc, params));
    }
    Some(s)
}

fn openai_chat(s: &mut TcpStream, sh: &Shared, body: &Json, chat: bool) -> std::io::Result<()> {
    let stream = body.get("stream").and_then(|v| v.bool()).unwrap_or(false);
    let (sampler, stop, max) = sampler_from(Some(body), &sh.defaults);
    let model = sh.model_name.clone();
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let id = format!("chatcmpl-{created}");
    // mensajes + inyeccion de herramientas
    let mut msgs = parse_messages(body);
    if let Some(tp) = tools_prompt(body) {
        // anadir al mensaje de sistema existente o crear uno
        if let Some(sys) = msgs.iter_mut().find(|m| m.role == "system") {
            sys.content.push_str(&tp);
        } else {
            msgs.insert(0, Message { role: "system".into(), content: tp.trim_start().to_string() });
        }
    }
    let text = if chat {
        build_chat_prompt(sh, msgs, think_of(body, &sh.defaults))
    } else {
        body.get("prompt").and_then(|v| v.str()).unwrap_or("").to_string()
    };
    let object = if chat { "chat.completion" } else { "text_completion" };
    let finish = |r: &str| if r == "length" { "length" } else { "stop" };
    // generar (siempre se acumula para poder limpiar <think> y parsear tool calls)
    let mut out = String::new();
    let (st, _) = run_gen(sh, &text, sampler, stop, max, &mut |t| {
        out += t;
        true
    });
    let cleaned = strip_think(&out);
    let (tool_calls, content) = parse_tool_calls(&cleaned);
    let has_tools = !tool_calls.is_empty();
    let finish_reason = if has_tools { "tool_calls" } else { finish(st.stop_reason) };
    if stream {
        let mut ch = Chunked::start(s, "text/event-stream")?;
        // contenido limpio
        if !content.trim().is_empty() {
            let choice = if chat {
                obj(vec![("index", 0usize.into()), ("delta", obj(vec![("role", "assistant".into()), ("content", content.clone().into())])), ("finish_reason", Json::Null)])
            } else {
                obj(vec![("index", 0usize.into()), ("text", content.clone().into()), ("finish_reason", Json::Null)])
            };
            let j = obj(vec![
                ("id", id.clone().into()),
                ("object", format!("{object}.chunk").into()),
                ("created", created.into()),
                ("model", model.clone().into()),
                ("choices", Json::Arr(vec![choice])),
            ]);
            ch.send(&format!("data: {}\n\n", j.dump()));
        }
        // tool calls
        if has_tools {
            let tc_json = Json::Arr(tool_calls.clone());
            let choice = if chat {
                obj(vec![("index", 0usize.into()), ("delta", obj(vec![("tool_calls", tc_json)])), ("finish_reason", Json::Null)])
            } else {
                obj(vec![("index", 0usize.into()), ("text", "".into()), ("finish_reason", Json::Null)])
            };
            let j = obj(vec![
                ("id", id.clone().into()),
                ("object", format!("{object}.chunk").into()),
                ("created", created.into()),
                ("model", model.clone().into()),
                ("choices", Json::Arr(vec![choice])),
            ]);
            ch.send(&format!("data: {}\n\n", j.dump()));
        }
        let choice = if chat {
            obj(vec![("index", 0usize.into()), ("delta", obj(vec![])), ("finish_reason", finish_reason.into())])
        } else {
            obj(vec![("index", 0usize.into()), ("text", "".into()), ("finish_reason", finish_reason.into())])
        };
        let j = obj(vec![
            ("id", id.clone().into()),
            ("object", format!("{object}.chunk").into()),
            ("created", created.into()),
            ("model", model.clone().into()),
            ("choices", Json::Arr(vec![choice])),
        ]);
        ch.send(&format!("data: {}\n\ndata: [DONE]\n\n", j.dump()));
        ch.end();
        Ok(())
    } else {
        let choice = if chat {
            let mut m = vec![("role", "assistant".into()), ("content", content.into())];
            if has_tools {
                m.push(("tool_calls", Json::Arr(tool_calls)));
            }
            obj(vec![("index", 0usize.into()), ("message", obj(m)), ("finish_reason", finish_reason.into())])
        } else {
            obj(vec![("index", 0usize.into()), ("text", content.into()), ("finish_reason", finish_reason.into())])
        };
        json_resp(
            s,
            200,
            &obj(vec![
                ("id", id.into()),
                ("object", object.into()),
                ("created", created.into()),
                ("model", model.into()),
                ("choices", Json::Arr(vec![choice])),
                (
                    "usage",
                    obj(vec![
                        ("prompt_tokens", st.prompt_tokens.into()),
                        ("completion_tokens", st.gen_tokens.into()),
                        ("total_tokens", (st.prompt_tokens + st.gen_tokens).into()),
                    ]),
                ),
            ]),
        )
    }
}
