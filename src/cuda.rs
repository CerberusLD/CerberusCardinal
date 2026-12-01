//! Acceso directo a la API del driver de CUDA (`libcuda.so.1`) cargada en tiempo
//! de ejecucion con dlopen: no hace falta el toolkit de CUDA ni enlazar nada.
//! Si no hay GPU NVIDIA, `Cuda::load()` devuelve error y el motor usa la CPU.

#![allow(non_snake_case, clippy::too_many_arguments)]

use std::ffi::{c_void, CStr, CString};
use std::ptr::null_mut;

#[link(name = "dl")]
extern "C" {
    fn dlopen(file: *const i8, mode: i32) -> *mut c_void;
    fn dlsym(h: *mut c_void, name: *const i8) -> *mut c_void;
}

pub type CuResult = i32;
pub type DevPtr = u64;
type Ctx = *mut c_void;
pub type Module = *mut c_void;
pub type Function = *mut c_void;
pub type Stream = *mut c_void;
pub type Event = *mut c_void;

macro_rules! api {
    ($($name:ident : fn($($a:ty),*) ;)*) => {
        #[allow(dead_code)]
        struct Api { $($name: unsafe extern "C" fn($($a),*) -> CuResult,)* }
        impl Api {
            unsafe fn load(h: *mut c_void) -> Result<Api, String> {
                Ok(Api { $($name: {
                    let full = api!(@sym $name);
                    let c = CString::new(full).unwrap();
                    let p = dlsym(h, c.as_ptr());
                    if p.is_null() { return Err(format!("libcuda sin simbolo {full}")); }
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($a),*) -> CuResult>(p)
                },)* })
            }
        }
    };
    (@sym cuCtxCreate) => { "cuCtxCreate_v2" };
    (@sym cuMemGetInfo) => { "cuMemGetInfo_v2" };
    (@sym cuMemAlloc) => { "cuMemAlloc_v2" };
    (@sym cuMemFree) => { "cuMemFree_v2" };
    (@sym cuMemcpyHtoD) => { "cuMemcpyHtoD_v2" };
    (@sym cuMemcpyDtoH) => { "cuMemcpyDtoH_v2" };
    (@sym cuMemcpyHtoDAsync) => { "cuMemcpyHtoDAsync_v2" };
    (@sym cuMemcpyDtoHAsync) => { "cuMemcpyDtoHAsync_v2" };
    (@sym cuMemsetD8) => { "cuMemsetD8_v2" };
    (@sym cuMemHostGetDevicePointer) => { "cuMemHostGetDevicePointer_v2" };
    (@sym cuStreamBeginCapture) => { "cuStreamBeginCapture_v2" };
    (@sym cuStreamDestroy) => { "cuStreamDestroy_v2" };
    (@sym cuLinkCreate) => { "cuLinkCreate_v2" };
    (@sym cuLinkAddData) => { "cuLinkAddData_v2" };
    (@sym cuDevicePrimaryCtxRelease) => { "cuDevicePrimaryCtxRelease_v2" };
    (@sym $n:ident) => { stringify!($n) };
}

api! {
    cuInit: fn(u32);
    cuDeviceGet: fn(*mut i32, i32);
    cuDeviceGetName: fn(*mut i8, i32, i32);
    cuDeviceGetAttribute: fn(*mut i32, i32, i32);
    cuDevicePrimaryCtxRetain: fn(*mut Ctx, i32);
    cuCtxSetCurrent: fn(Ctx);
    cuCtxSynchronize: fn();
    cuMemGetInfo: fn(*mut usize, *mut usize);
    cuMemAlloc: fn(*mut DevPtr, usize);
    cuMemFree: fn(DevPtr);
    cuMemcpyHtoD: fn(DevPtr, *const c_void, usize);
    cuMemcpyDtoH: fn(*mut c_void, DevPtr, usize);
    cuMemcpyHtoDAsync: fn(DevPtr, *const c_void, usize, Stream);
    cuMemcpyDtoHAsync: fn(*mut c_void, DevPtr, usize, Stream);
    cuMemsetD8: fn(DevPtr, u8, usize);
    cuMemHostAlloc: fn(*mut *mut c_void, usize, u32);
    cuMemHostGetDevicePointer: fn(*mut DevPtr, *mut c_void, u32);
    cuMemFreeHost: fn(*mut c_void);
    cuModuleLoadDataEx: fn(*mut Module, *const c_void, u32, *mut i32, *mut *mut c_void);
    cuModuleGetFunction: fn(*mut Function, Module, *const i8);
    cuLaunchKernel: fn(Function, u32, u32, u32, u32, u32, u32, u32, Stream, *mut *mut c_void, *mut *mut c_void);
    cuStreamCreate: fn(*mut Stream, u32);
    cuStreamSynchronize: fn(Stream);
    cuStreamQuery: fn(Stream);
    cuEventCreate: fn(*mut Event, u32);
    cuEventRecord: fn(Event, Stream);
    cuEventSynchronize: fn(Event);
    cuEventElapsedTime: fn(*mut f32, Event, Event);
    cuGetErrorString: fn(i32, *mut *const i8);
    cuFuncGetAttribute: fn(*mut i32, i32, Function);
    cuStreamDestroy: fn(Stream);
    cuModuleUnload: fn(Module);
    cuDevicePrimaryCtxRelease: fn(i32);
    cuStreamWaitEvent: fn(Stream, Event, u32);
    cuLinkCreate: fn(u32, *mut i32, *mut *mut c_void, *mut *mut c_void);
    cuLinkAddData: fn(*mut c_void, i32, *mut c_void, usize, *const i8, u32, *mut i32, *mut *mut c_void);
    cuLinkComplete: fn(*mut c_void, *mut *mut c_void, *mut usize);
    cuLinkDestroy: fn(*mut c_void);
    cuModuleLoadData: fn(*mut Module, *const c_void);
    cuEventQuery: fn(Event);
}

pub struct Cuda {
    api: Api,
    _ctx: Ctx,
    dev: i32,
    allocs: std::sync::Mutex<Vec<DevPtr>>,
    hosts: std::sync::Mutex<Vec<usize>>,
    modules: std::sync::Mutex<Vec<usize>>,
    pub stream: Stream,
    pub stream2: Stream,
    pub name: String,
    pub sm_count: i32,
    pub cc: (i32, i32),
}

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

/// Argumento de kernel: se pasa por puntero, como exige cuLaunchKernel.
pub enum Arg {
    U64(u64),
    U32(u32),
    F32(f32),
}

impl Cuda {
    pub fn load() -> Result<Cuda, String> {
        unsafe {
            let lib = CString::new("libcuda.so.1").unwrap();
            let h = dlopen(lib.as_ptr(), 2 /* RTLD_NOW */);
            if h.is_null() {
                return Err("no se encontro libcuda.so.1 (driver NVIDIA)".into());
            }
            let api = Api::load(h)?;
            let mut c = Cuda { api, _ctx: null_mut(), dev: 0, allocs: Default::default(), hosts: Default::default(), modules: Default::default(), stream: null_mut(), stream2: null_mut(), name: String::new(), sm_count: 0, cc: (0, 0) };
            c.ck((c.api.cuInit)(0), "cuInit")?;
            let mut dev = 0;
            c.ck((c.api.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;
            c.dev = dev;
            let mut name = [0i8; 128];
            (c.api.cuDeviceGetName)(name.as_mut_ptr(), 128, dev);
            c.name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            (c.api.cuDeviceGetAttribute)(&mut c.sm_count, 16, dev); // MULTIPROCESSOR_COUNT
            (c.api.cuDeviceGetAttribute)(&mut c.cc.0, 75, dev);
            (c.api.cuDeviceGetAttribute)(&mut c.cc.1, 76, dev);
            let mut ctx = null_mut();
            c.ck((c.api.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            c.ck((c.api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            c._ctx = ctx;
            let mut s = null_mut();
            c.ck((c.api.cuStreamCreate)(&mut s, 1 /* NON_BLOCKING */), "cuStreamCreate")?;
            c.stream = s;
            let mut s2 = null_mut();
            c.ck((c.api.cuStreamCreate)(&mut s2, 1), "cuStreamCreate")?;
            c.stream2 = s2;
            Ok(c)
        }
    }

    fn ck(&self, r: CuResult, what: &str) -> Result<(), String> {
        if r == 0 {
            return Ok(());
        }
        let mut s: *const i8 = std::ptr::null();
        unsafe { (self.api.cuGetErrorString)(r, &mut s) };
        let msg = if s.is_null() { "?".to_string() } else { unsafe { CStr::from_ptr(s).to_string_lossy().into_owned() } };
        Err(format!("CUDA {what}: error {r} ({msg})"))
    }

    /// El hilo actual debe tener el contexto activo antes de usar la API.
    pub fn bind_thread(&self) {
        unsafe { (self.api.cuCtxSetCurrent)(self._ctx) };
    }

    pub fn mem_info(&self) -> (usize, usize) {
        let (mut f, mut t) = (0, 0);
        unsafe { (self.api.cuMemGetInfo)(&mut f, &mut t) };
        (f, t)
    }

    pub fn alloc(&self, bytes: usize) -> Result<DevPtr, String> {
        let mut p = 0;
        self.ck(unsafe { (self.api.cuMemAlloc)(&mut p, bytes.max(256)) }, "cuMemAlloc")?;
        self.allocs.lock().unwrap().push(p);
        Ok(p)
    }


    pub fn htod(&self, dst: DevPtr, src: &[u8]) -> Result<(), String> {
        self.ck(unsafe { (self.api.cuMemcpyHtoD)(dst, src.as_ptr() as *const c_void, src.len()) }, "cuMemcpyHtoD")
    }

    pub fn htod_async(&self, dst: DevPtr, src: *const u8, n: usize) -> Result<(), String> {
        self.ck(unsafe { (self.api.cuMemcpyHtoDAsync)(dst, src as *const c_void, n, self.stream) }, "cuMemcpyHtoDAsync")
    }

    /// Copia asincrona en la cola secundaria (transferencias que se solapan con el calculo).
    pub fn htod_async2(&self, dst: DevPtr, src: *const u8, n: usize) -> Result<(), String> {
        self.ck(unsafe { (self.api.cuMemcpyHtoDAsync)(dst, src as *const c_void, n, self.stream2) }, "cuMemcpyHtoDAsync")
    }

    pub fn record2(&self, e: Event) {
        unsafe { (self.api.cuEventRecord)(e, self.stream2) };
    }

    /// `on2`: la cola secundaria espera el evento; si no, la principal.
    pub fn wait_event(&self, e: Event, on2: bool) {
        unsafe { (self.api.cuStreamWaitEvent)(if on2 { self.stream2 } else { self.stream }, e, 0) };
    }

    pub fn dtoh_async(&self, dst: *mut u8, src: DevPtr, n: usize) -> Result<(), String> {
        self.ck(unsafe { (self.api.cuMemcpyDtoHAsync)(dst as *mut c_void, src, n, self.stream) }, "cuMemcpyDtoHAsync")
    }

    pub fn dtoh(&self, dst: &mut [u8], src: DevPtr) -> Result<(), String> {
        self.ck(unsafe { (self.api.cuMemcpyDtoH)(dst.as_mut_ptr() as *mut c_void, src, dst.len()) }, "cuMemcpyDtoH")
    }

    pub fn memset(&self, p: DevPtr, v: u8, n: usize) -> Result<(), String> {
        self.ck(unsafe { (self.api.cuMemsetD8)(p, v, n) }, "cuMemsetD8")
    }

    /// Memoria del host fijada y mapeada en el espacio de la GPU (cero copias):
    /// la GPU la lee/escribe directamente por PCIe. Devuelve (puntero host, puntero GPU).
    pub fn host_alloc(&self, bytes: usize) -> Result<(*mut u8, DevPtr), String> {
        let mut p = null_mut();
        self.ck(unsafe { (self.api.cuMemHostAlloc)(&mut p, bytes, 1 | 2 /* PORTABLE|DEVICEMAP */) }, "cuMemHostAlloc")?;
        self.hosts.lock().unwrap().push(p as usize);
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
        let mut d = 0;
        self.ck(unsafe { (self.api.cuMemHostGetDevicePointer)(&mut d, p, 0) }, "cuMemHostGetDevicePointer")?;
        Ok((p as *mut u8, d))
    }

    pub fn load_ptx(&self, ptx: &str) -> Result<Module, String> {
        let src = CString::new(ptx).unwrap();
        let mut log = vec![0u8; 16384];
        let mut opts = [5i32 /* ERROR_LOG_BUFFER */, 6 /* ERROR_LOG_BUFFER_SIZE_BYTES */];
        let mut vals = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        let mut m = null_mut();
        let r = unsafe { (self.api.cuModuleLoadDataEx)(&mut m, src.as_ptr() as *const c_void, 2, opts.as_mut_ptr(), vals.as_mut_ptr()) };
        if r != 0 {
            let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
            let msg = String::from_utf8_lossy(&log[..end]).into_owned();
            if std::env::var("CERBERUS_DUMP_PTX").is_ok() {
                let _ = std::fs::write("/tmp/cerberus.ptx", ptx);
            }
            return Err(format!("JIT de PTX fallo (error {r}): {msg}"));
        }
        self.modules.lock().unwrap().push(m as usize);
        Ok(m)
    }

    /// Compila PTX a codigo maquina con cache en disco (~/.cache/cerberus/<hash>.cubin):
    /// la segunda vez el kernel se carga en milisegundos.
    pub fn load_ptx_cached(&self, ptx: &str) -> Result<Module, String> {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in ptx.bytes().chain(self.name.bytes()) {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        let dir = std::env::var("HOME").map(|h| std::path::PathBuf::from(h).join(".cache/cerberus")).unwrap_or_else(|_| "/tmp/cerberus-cache".into());
        let path = dir.join(format!("{h:016x}-sm{}{}.cubin", self.cc.0, self.cc.1));
        if let Ok(bin) = std::fs::read(&path) {
            let mut m = null_mut();
            if unsafe { (self.api.cuModuleLoadData)(&mut m, bin.as_ptr() as *const c_void) } == 0 {
                self.modules.lock().unwrap().push(m as usize);
                return Ok(m);
            }
        }
        unsafe {
            let mut log = vec![0u8; 16384];
            let mut opts = [5i32, 6];
            let mut vals = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
            let mut st = null_mut();
            self.ck((self.api.cuLinkCreate)(2, opts.as_mut_ptr(), vals.as_mut_ptr(), &mut st), "cuLinkCreate")?;
            let src = CString::new(ptx).unwrap();
            let nm = CString::new("k.ptx").unwrap();
            let r = (self.api.cuLinkAddData)(st, 1 /* PTX */, src.as_ptr() as *mut c_void, ptx.len() + 1, nm.as_ptr(), 0, null_mut(), null_mut());
            if r != 0 {
                let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
                (self.api.cuLinkDestroy)(st);
                return Err(format!("JIT de PTX fallo (error {r}): {}", String::from_utf8_lossy(&log[..end])));
            }
            let (mut cub, mut sz) = (null_mut(), 0usize);
            self.ck((self.api.cuLinkComplete)(st, &mut cub, &mut sz), "cuLinkComplete")?;
            let bin = std::slice::from_raw_parts(cub as *const u8, sz).to_vec();
            (self.api.cuLinkDestroy)(st);
            let _ = std::fs::create_dir_all(&dir);
            let tmp = path.with_extension("tmp");
            if std::fs::write(&tmp, &bin).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
            let mut m = null_mut();
            self.ck((self.api.cuModuleLoadData)(&mut m, bin.as_ptr() as *const c_void), "cuModuleLoadData")?;
            self.modules.lock().unwrap().push(m as usize);
            Ok(m)
        }
    }

    pub fn function(&self, m: Module, name: &str) -> Result<Function, String> {
        let c = CString::new(name).unwrap();
        let mut f = null_mut();
        self.ck(unsafe { (self.api.cuModuleGetFunction)(&mut f, m, c.as_ptr()) }, name)?;
        Ok(f)
    }

    pub fn launch(&self, f: Function, grid: (u32, u32), block: u32, args: &[Arg]) -> Result<(), String> {
        let mut store: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::U64(v) => v,
                Arg::U32(v) => v as u64,
                Arg::F32(v) => v.to_bits() as u64,
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = store.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        self.ck(
            unsafe { (self.api.cuLaunchKernel)(f, grid.0, grid.1, 1, block, 1, 1, 0, self.stream, ptrs.as_mut_ptr(), null_mut()) },
            "cuLaunchKernel",
        )
    }

    /// (registros por hilo, bytes de memoria local/spill)
    pub fn func_info(&self, f: Function) -> (i32, i32) {
        let (mut r, mut l) = (0, 0);
        unsafe {
            (self.api.cuFuncGetAttribute)(&mut r, 4, f);
            (self.api.cuFuncGetAttribute)(&mut l, 3, f);
        }
        (r, l)
    }

    pub fn sync(&self) -> Result<(), String> {
        self.ck(unsafe { (self.api.cuStreamSynchronize)(self.stream) }, "cuStreamSynchronize")
    }

    pub fn event(&self) -> Event {
        let mut e = null_mut();
        unsafe { (self.api.cuEventCreate)(&mut e, 0) };
        e
    }

    pub fn record(&self, e: Event) {
        unsafe { (self.api.cuEventRecord)(e, self.stream) };
    }

    /// La CPU espera (sondeando, con limite de 5 s) a que la GPU llegue al evento.
    pub fn event_wait(&self, e: Event) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        loop {
            match unsafe { (self.api.cuEventQuery)(e) } {
                0 => return Ok(()),
                600 => {
                    if t0.elapsed().as_secs() > 5 {
                        return Err("la GPU no respondio (tiempo agotado)".into());
                    }
                    std::hint::spin_loop();
                }
                r => return self.ck(r, "cuEventQuery"),
            }
        }
    }

    pub fn elapsed_ms(&self, a: Event, b: Event) -> f32 {
        let mut ms = 0f32;
        unsafe {
            (self.api.cuEventSynchronize)(b);
            (self.api.cuEventElapsedTime)(&mut ms, a, b);
        }
        ms
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        unsafe {
            (self.api.cuCtxSetCurrent)(self._ctx);
            (self.api.cuStreamSynchronize)(self.stream);
            (self.api.cuStreamSynchronize)(self.stream2);
            for p in self.allocs.lock().unwrap().drain(..) {
                (self.api.cuMemFree)(p);
            }
            for h in self.hosts.lock().unwrap().drain(..) {
                (self.api.cuMemFreeHost)(h as *mut c_void);
            }
            for m in self.modules.lock().unwrap().drain(..) {
                (self.api.cuModuleUnload)(m as Module);
            }
            (self.api.cuStreamSynchronize)(self.stream2);
            (self.api.cuStreamDestroy)(self.stream2);
            (self.api.cuStreamDestroy)(self.stream);
            (self.api.cuDevicePrimaryCtxRelease)(self.dev);
        }
    }
}
