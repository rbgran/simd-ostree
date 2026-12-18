use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let include_dir = manifest_dir.parent().unwrap().join("include");
    let ffi_c = manifest_dir.join("src").join("ffi.c");
    let obj_path = out_dir.join("simd_ostree_ffi.o");
    let lib_path = out_dir.join("libsimd_ostree_ffi.a");

    println!("cargo:rerun-if-changed={}", ffi_c.display());
    println!("cargo:rerun-if-changed={}", include_dir.display());

    let status = Command::new("gcc")
        .args([
            "-O3",
            "-march=native",
            "-funroll-loops",
            "-fPIC",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-I",
            include_dir.to_str().unwrap(),
            "-c",
            ffi_c.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke gcc");
    assert!(status.success(), "gcc compilation of ffi.c failed");

    let status = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=simd_ostree_ffi");
    println!("cargo:rustc-link-lib=pthread");
}
