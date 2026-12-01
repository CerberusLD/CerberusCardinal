//! Pool de hilos persistente de baja latencia.
//!
//! Cada token ejecuta ~10 operaciones paralelas por capa; crear hilos o usar
//! canales costaria mas que el calculo. Aqui los hilos quedan fijados a un nucleo
//! fisico, esperan girando (spin) unos microsegundos y luego duermen en una
//! Condvar para no quemar CPU cuando el motor esta inactivo.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Job<'a> = &'a (dyn Fn(usize, usize) + Sync);

struct Shared {
    gen: AtomicUsize,
    pending: AtomicUsize,
    sleepers: AtomicUsize,
    quit: AtomicBool,
    job: UnsafeCell<Option<Job<'static>>>,
    lock: Mutex<()>,
    cv: Condvar,
}

unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    n: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

const SPIN: u32 = 1 << 16;

impl Pool {
    /// `cpus`: CPU logica a la que fijar cada hilo (incluido el hilo llamador = indice 0).
    pub fn new(n: usize, cpus: Option<Vec<usize>>) -> Pool {
        let n = n.max(1);
        let shared = Arc::new(Shared {
            gen: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        });
        if let Some(c) = cpus.as_ref().and_then(|c| c.first()) {
            crate::sys::pin_current_thread(*c);
        }
        let mut handles = Vec::new();
        for idx in 1..n {
            let sh = shared.clone();
            let cpu = cpus.as_ref().and_then(|c| c.get(idx).copied());
            handles.push(
                std::thread::Builder::new()
                    .name(format!("cerberus-w{idx}"))
                    .stack_size(1 << 20)
                    .spawn(move || {
                        if let Some(c) = cpu {
                            crate::sys::pin_current_thread(c);
                        }
                        worker(sh, idx, n)
                    })
                    .expect("no se pudo crear hilo"),
            );
        }
        Pool { n, shared, handles }
    }

    pub fn threads(&self) -> usize {
        self.n
    }

    /// Ejecuta `f(idx, n)` en todos los hilos y espera a que terminen.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        if self.n == 1 {
            f(0, 1);
            return;
        }
        let job: Job = &f;
        // Safety: esperamos a que todos los trabajadores terminen antes de salir,
        // por lo que la referencia nunca sobrevive a `f`.
        let job: Job<'static> = unsafe { std::mem::transmute(job) };
        let sh = &*self.shared;
        unsafe {
            *sh.job.get() = Some(job);
        }
        sh.pending.store(self.n - 1, Release);
        sh.gen.fetch_add(1, SeqCst);
        if sh.sleepers.load(SeqCst) > 0 {
            let _g = sh.lock.lock().unwrap();
            sh.cv.notify_all();
        }
        f(0, self.n);
        let mut spins = 0u32;
        while sh.pending.load(Acquire) != 0 {
            spins += 1;
            if spins < SPIN {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        unsafe {
            *sh.job.get() = None;
        }
    }
}

fn worker(sh: Arc<Shared>, idx: usize, n: usize) {
    let mut seen = 0usize;
    loop {
        let mut spins = 0u32;
        loop {
            let g = sh.gen.load(Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if sh.quit.load(Relaxed) {
                return;
            }
            spins += 1;
            if spins < SPIN {
                std::hint::spin_loop();
            } else if spins < SPIN + 2000 {
                std::thread::yield_now();
            } else {
                let mut guard = sh.lock.lock().unwrap();
                sh.sleepers.fetch_add(1, SeqCst);
                while sh.gen.load(SeqCst) == seen && !sh.quit.load(SeqCst) {
                    guard = sh.cv.wait(guard).unwrap();
                }
                sh.sleepers.fetch_sub(1, SeqCst);
                drop(guard);
                spins = 0;
            }
        }
        if sh.quit.load(Acquire) {
            return;
        }
        let job = unsafe { (*sh.job.get()).expect("trabajo nulo") };
        job(idx, n);
        sh.pending.fetch_sub(1, Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, SeqCst);
        {
            let _g = self.shared.lock.lock().unwrap();
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Puntero mutable compartible entre hilos (cada hilo escribe zonas disjuntas).
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline(always)]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
    #[inline(always)]
    pub unsafe fn write(&self, i: usize, v: T) {
        *self.0.add(i) = v;
    }
}
