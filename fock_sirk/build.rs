fn main() {
    println!("cargo:rerun-if-env-changed=LD_LIBRARY_PATH");

    // Phase 11.1: Auto-detection of CUDA library paths to prevent CUBLAS mismatch.
    //
    // `cfg!(target_os = ...)` in a build script describes the *host*, so a
    // cross build used to be handed `/lib/x86_64-linux-gnu` unconditionally:
    // harmless on a native x86_64 link, a stream of `skipping incompatible ...`
    // warnings from the linker when linking aarch64, and simply wrong on a
    // native aarch64 host, whose driver libraries live in
    // `/lib/aarch64-linux-gnu`. Take both facts from the target instead.
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os != "linux" {
        return;
    }
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let host_arch = std::env::var("HOST")
        .ok()
        .and_then(|h| h.split('-').next().map(str::to_string))
        .unwrap_or_default();

    // Debian/Ubuntu multiarch triplet for the target. The directory only
    // exists when the target's runtime is actually installed on this machine,
    // which is the honest condition for searching it: a cross build to
    // aarch64 on an x86_64 host has no `aarch64-linux-gnu` lib dir to offer.
    let multiarch = match target_arch.as_str() {
        "x86_64" => Some("x86_64-linux-gnu"),
        "aarch64" => Some("aarch64-linux-gnu"),
        "riscv64" => Some("riscv64-linux-gnu"),
        "powerpc64le" => Some("powerpc64le-linux-gnu"),
        "s390x" => Some("s390x-linux-gnu"),
        _ => None,
    };
    if let Some(triplet) = multiarch {
        let dir = format!("/lib/{triplet}");
        if std::path::Path::new(&dir).is_dir() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }

    // The CUDA toolkit ships native libraries only, so its directory is useful
    // exactly when the target is this machine's architecture. A cross build
    // gets no search path here rather than a wrong-architecture one.
    if target_arch == host_arch {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }
}
