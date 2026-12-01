//! Llamadas al sistema (Linux) sin depender de crates externos:
//! mmap/madvise/mlock para cargar pesos sin copias y afinidad de CPU para los hilos.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    fn mlock(addr: *const u8, len: usize) -> i32;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn sysconf(name: i32) -> i64;
    fn isatty(fd: i32) -> i32;
    fn ioctl(fd: i32, req: u64, ...) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
    fn write(fd: i32, buf: *const u8, n: usize) -> isize;
    fn _exit(code: i32) -> !;
}

/// ¿El descriptor es una terminal?
pub fn is_tty(fd: i32) -> bool {
    unsafe { isatty(fd) == 1 }
}

/// Tamano de la terminal (filas, columnas).
pub fn term_size() -> Option<(u16, u16)> {
    let mut ws = [0u16; 4];
    let r = unsafe { ioctl(1, 0x5413, ws.as_mut_ptr()) }; // TIOCGWINSZ
    (r == 0 && ws[0] > 0 && ws[1] > 0).then_some((ws[0], ws[1]))
}

/// Envia una senal a un proceso (15 = SIGTERM). Devuelve true si se entrego.
pub fn send_signal(pid: i32, sig: i32) -> bool {
    unsafe { kill(pid, sig) == 0 }
}

/// Instala un manejador para SIGINT (Ctrl+C).
pub fn on_sigint(h: extern "C" fn(i32)) {
    unsafe {
        signal(2, h as usize);
    }
}

/// Escritura y salida seguras dentro de un manejador de senales.
pub fn raw_write(fd: i32, b: &[u8]) {
    unsafe {
        write(fd, b.as_ptr(), b.len());
    }
}
pub fn raw_exit(code: i32) -> ! {
    unsafe { _exit(code) }
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_SEQUENTIAL: i32 = 2;
const MADV_WILLNEED: i32 = 3;
const MADV_RANDOM: i32 = 1;
const MADV_HUGEPAGE: i32 = 14;

/// Archivo mapeado en memoria, solo lectura. Los pesos del modelo se usan
/// directamente desde aqui: carga instantanea y el kernel comparte las paginas.
pub struct Mmap {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> io::Result<Mmap> {
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "archivo vacio"));
        }
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Mmap { ptr: p, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Lectura anticipada secuencial (ideal para discos HDD).
    pub fn advise_load(&self) {
        unsafe {
            madvise(self.ptr, self.len, MADV_SEQUENTIAL);
            madvise(self.ptr, self.len, MADV_WILLNEED);
            madvise(self.ptr, self.len, MADV_HUGEPAGE);
        }
    }

    /// Tras la carga, el patron de acceso es por capas: evita read-ahead agresivo.
    pub fn advise_random(&self) {
        unsafe {
            madvise(self.ptr, self.len, MADV_RANDOM);
        }
    }

    /// Fija las paginas en RAM (evita que el sistema las mande a swap).
    pub fn lock(&self) -> bool {
        unsafe { mlock(self.ptr, self.len) == 0 }
    }

    /// Toca cada pagina para que ya esten en RAM antes del primer token.
    /// Devuelve una suma para que el compilador no elimine las lecturas.
    pub fn prefault(&self) -> u64 {
        let s = self.as_slice();
        let mut acc = 0u64;
        let mut i = 0;
        while i < s.len() {
            acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(s.as_ptr().add(i)) } as u64);
            i += 4096;
        }
        acc
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr, self.len);
        }
    }
}

/// Fija el hilo actual a una CPU logica concreta.
pub fn pin_current_thread(cpu: usize) -> bool {
    let mut mask = [0u64; 16];
    if cpu >= 1024 {
        return false;
    }
    mask[cpu / 64] |= 1u64 << (cpu % 64);
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) == 0 }
}

/// Lista de CPUs logicas, una por nucleo fisico (evita compartir nucleo por HyperThreading).
pub fn physical_core_cpus() -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    for cpu in 0..n {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let core = std::fs::read_to_string(format!("{base}/core_id")).ok();
        let pkg = std::fs::read_to_string(format!("{base}/physical_package_id")).ok();
        match (core, pkg) {
            (Some(c), Some(p)) => {
                if seen.insert((p.trim().to_string(), c.trim().to_string())) {
                    out.push(cpu);
                }
            }
            _ => out.push(cpu),
        }
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

/// CPUs logicas en linea (sin depender de la mascara de afinidad del hilo que pregunta).
pub fn logical_cpus() -> usize {
    const SC_NPROCESSORS_ONLN: i32 = 84;
    let n = unsafe { sysconf(SC_NPROCESSORS_ONLN) };
    if n > 0 { n as usize } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) }
}

/// Memoria disponible (MemAvailable) en bytes.
#[allow(dead_code)]
pub fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

pub fn cpu_features() -> String {
    let mut f = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("sse3") { f.push("SSE3"); }
        if is_x86_feature_detected!("ssse3") { f.push("SSSE3"); }
        if is_x86_feature_detected!("avx") { f.push("AVX"); }
        if is_x86_feature_detected!("f16c") { f.push("F16C"); }
        if is_x86_feature_detected!("fma") { f.push("FMA"); }
        if is_x86_feature_detected!("avx2") { f.push("AVX2"); }
        if is_x86_feature_detected!("avx512f") { f.push("AVX512F"); }
    }
    f.join(" ")
}
