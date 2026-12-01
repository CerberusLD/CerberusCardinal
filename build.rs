// Incrusta el commit de git con el que se compila (para la auto-actualizacion).
fn main() {
    println!("cargo:rerun-if-env-changed=CARDINAL_GIT_SHA");
    let sha = std::env::var("CARDINAL_GIT_SHA").ok().filter(|s| !s.is_empty()).or_else(|| {
        let dir = std::env::var("CARGO_MANIFEST_DIR").ok()?;
        println!("cargo:rerun-if-changed={dir}/.git/HEAD");
        println!("cargo:rerun-if-changed={dir}/.git/refs/heads");
        let o = std::process::Command::new("git").args(["-C", &dir, "rev-parse", "HEAD"]).output().ok()?;
        o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
    });
    println!("cargo:rustc-env=CARDINAL_GIT_SHA={}", sha.unwrap_or_else(|| "unknown".into()));
}
