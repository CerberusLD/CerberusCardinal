//! Barra de estado fija en la ultima fila de la terminal: tokens/s en vivo, contexto
//! usado, fase (prompt / generando / herramienta) y modelo. Usa una region de
//! desplazamiento (DECSTBM) para que el texto del chat corra por encima de la barra.
//! Un hilo la redibuja cada 150 ms leyendo los contadores atomicos del motor.
//! Ctrl+C durante la generacion la interrumpe; dos veces seguidas, sale.

use crate::engine::Live;
use crate::sys;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Ctrl+C pulsado (se consume al cancelar la generacion).
pub static INTERRUPT: AtomicBool = AtomicBool::new(false);
/// 1 mientras el agente esta generando o ejecutando una herramienta.
pub static BUSY: AtomicU8 = AtomicU8::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);

extern "C" fn sigint(_: i32) {
    if BUSY.load(Relaxed) == 1 && !INTERRUPT.load(Relaxed) {
        INTERRUPT.store(true, Relaxed);
        return;
    }
    if ACTIVE.load(Relaxed) {
        sys::raw_write(1, b"\x1b[r\x1b[999;1H\x1b[2K\x1b[0m\n");
    } else {
        sys::raw_write(1, b"\x1b[0m\n");
    }
    sys::raw_exit(130);
}

pub fn install_sigint() {
    sys::on_sigint(sigint);
}

/// Datos que no estan en el motor: lo fija el agente.
#[derive(Default, Clone)]
pub struct Info {
    pub model: String,
    pub ctx: usize,
    pub device: String,
    /// herramienta en ejecucion ("" = ninguna)
    pub tool: String,
    pub tool_start: Option<std::time::Instant>,
    /// resumen del ultimo turno, mostrado en reposo
    pub last: String,
    pub auto: bool,
    /// hay un objetivo persistente (/goal)
    pub goal: bool,
}

pub struct StatusBar {
    pub info: Arc<Mutex<Info>>,
    /// Se cambia al cambiar de modelo: el hilo de la barra lee siempre la actual.
    live: Arc<Mutex<Arc<Live>>>,
    stop: Arc<AtomicBool>,
    rows: Arc<Mutex<u16>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

fn fmt_k(n: usize) -> String {
    if n >= 10_000 { format!("{:.1}k", n as f64 / 1000.0) } else { n.to_string() }
}

fn bar(frac: f64, w: usize) -> String {
    let f = (frac.clamp(0.0, 1.0) * w as f64).round() as usize;
    format!("{}{}", "█".repeat(f), "░".repeat(w - f))
}

fn render(live: &Live, info: &Info, cols: usize) -> String {
    let ph = live.phase.load(Relaxed);
    let now = live.now_us();
    let el = now.saturating_sub(live.phase_start_us.load(Relaxed)) as f64 / 1e6;
    let ctx_used = live.ctx_used.load(Relaxed);
    let ctx = info.ctx.max(1);
    let frac = ctx_used as f64 / ctx as f64;
    let ctx_col = if frac > 0.9 { "31" } else if frac > 0.7 { "33" } else { "32" };
    let state = if !info.tool.is_empty() {
        let t = info.tool_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        format!("\x1b[1;35m⚙ {}\x1b[0;7m {:.1}s", info.tool, t)
    } else {
        match ph {
            1 => {
                let p = live.prompt_tokens.load(Relaxed);
                let c = live.cached_tokens.load(Relaxed);
                format!("\x1b[1;33m◐ leyendo prompt\x1b[0;7m {} tok ({} en cache) {:.1}s", fmt_k(p - c.min(p)), fmt_k(c), el)
            }
            2 => {
                let g = live.gen_tokens.load(Relaxed);
                let tps = if el > 0.05 { g as f64 / el } else { 0.0 };
                let p = live.prompt_tokens.load(Relaxed);
                let c = live.cached_tokens.load(Relaxed);
                let pus = live.prompt_us.load(Relaxed) as f64 / 1e6;
                let ptps = if pus > 0.0 { (p - c.min(p)) as f64 / pus } else { 0.0 };
                format!("\x1b[1;32m● generando\x1b[0;7m {tps:5.1} tok/s │ {g} tok │ prompt {ptps:.0} tok/s")
            }
            _ => {
                if info.last.is_empty() {
                    "\x1b[1;36m○ listo\x1b[0;7m".to_string()
                } else {
                    format!("\x1b[1;36m○ listo\x1b[0;7m {}", info.last)
                }
            }
        }
    };
    let right = format!(
        "ctx \x1b[{ctx_col}m{}\x1b[0;7m {}/{} │ {} │ {}{}{}",
        bar(frac, 10),
        fmt_k(ctx_used),
        fmt_k(ctx),
        info.model,
        info.device,
        if info.auto { " │ auto" } else { "" },
        if info.goal { " │ goal" } else { "" }
    );
    // longitud visible (sin secuencias ANSI)
    let vis = |s: &str| {
        let mut n = 0;
        let mut esc = false;
        for c in s.chars() {
            if esc {
                if c.is_ascii_alphabetic() {
                    esc = false;
                }
            } else if c == '\x1b' {
                esc = true;
            } else {
                n += 1;
            }
        }
        n
    };
    let (lv, rv) = (vis(&state) + 1, vis(&right) + 1);
    let line = if lv + rv + 1 <= cols {
        format!(" {state}{}{right} ", " ".repeat(cols - lv - rv))
    } else if lv + 1 <= cols {
        format!(" {state}{}", " ".repeat(cols - lv))
    } else {
        // recortar por caracteres visibles (aprox.)
        " ".to_string() + &state.chars().take(cols.saturating_sub(2)).collect::<String>()
    };
    format!("\x1b[7m{line}\x1b[0m")
}

impl StatusBar {
    /// Crea la barra si stdout y stderr son terminales.
    pub fn new(live: Arc<Live>, info: Info) -> Option<StatusBar> {
        if !sys::is_tty(1) || !sys::is_tty(2) || std::env::var("CARDINAL_NO_BAR").is_ok() {
            return None;
        }
        let (rows, _) = sys::term_size()?;
        if rows < 6 {
            return None;
        }
        let mut sb = StatusBar {
            info: Arc::new(Mutex::new(info)),
            live: Arc::new(Mutex::new(live)),
            stop: Arc::new(AtomicBool::new(false)),
            rows: Arc::new(Mutex::new(0)),
            handle: None,
        };
        {
            // hueco para la barra y region de desplazamiento sobre ella
            let mut o = std::io::stdout().lock();
            let _ = write!(o, "\n\x1b[1A\x1b7\x1b[1;{}r\x1b8", rows - 1);
            let _ = o.flush();
            *sb.rows.lock().unwrap() = rows;
        }
        ACTIVE.store(true, Relaxed);
        let (live, info, stop, rws) = (sb.live.clone(), sb.info.clone(), sb.stop.clone(), sb.rows.clone());
        sb.handle = Some(std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                if let Some((r, c)) = sys::term_size() {
                    let txt = {
                        let l = live.lock().unwrap();
                        render(&l, &info.lock().unwrap(), c as usize)
                    };
                    let mut o = std::io::stdout().lock();
                    let mut prev = rws.lock().unwrap();
                    let mut s = String::new();
                    if *prev != r {
                        // la terminal cambio de tamano: rehacer la region
                        s += &format!("\x1b7\x1b[1;{}r\x1b8", r - 1);
                        *prev = r;
                    }
                    s += &format!("\x1b7\x1b[{r};1H\x1b[2K{txt}\x1b8");
                    let _ = o.write_all(s.as_bytes());
                    let _ = o.flush();
                }
                std::thread::sleep(Duration::from_millis(150));
            }
        }));
        Some(sb)
    }

    /// Apunta la barra al progreso del motor actual (al cambiar de modelo).
    pub fn set_live(&self, live: Arc<Live>) {
        *self.live.lock().unwrap() = live;
    }
}

impl Drop for StatusBar {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        ACTIVE.store(false, Relaxed);
        let r = sys::term_size().map(|x| x.0).unwrap_or(24);
        let mut o = std::io::stdout().lock();
        let _ = write!(o, "\x1b7\x1b[r\x1b[{r};1H\x1b[2K\x1b8");
        let _ = o.flush();
    }
}
