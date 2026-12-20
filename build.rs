use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_object(compiler: &str, src: &Path, out_obj: &Path, extra_flags: &[&str]) {
    let mut cmd = Command::new(compiler);
    cmd.arg("-std=c++17")
        .arg("-O3")
        .arg("-fPIC")
        .arg("-Icpp");

    for flag in extra_flags {
        cmd.arg(flag);
    }

    let status = cmd
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(out_obj)
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke C++ compiler '{compiler}': {err}"));

    if !status.success() {
        panic!("C++ compilation failed for {}", src.display());
    }
}

fn main() {
    println!("cargo:rerun-if-changed=cpp/nn_engine.hpp");
    println!("cargo:rerun-if-changed=cpp/nn_engine.cpp");
    println!("cargo:rerun-if-changed=cpp/apple_gpu.mm");

    let out_dir = PathBuf::from(
        env::var("OUT_DIR").unwrap_or_else(|err| panic!("OUT_DIR not set: {err}")),
    );
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let compiler = env::var("CXX").unwrap_or_else(|_| {
        if target_os == "macos" {
            "clang++".to_string()
        } else {
            "c++".to_string()
        }
    });

    let mut objects: Vec<PathBuf> = Vec::new();

    let nn_obj = out_dir.join("nn_engine.o");
    if target_os == "macos" {
        compile_object(
            &compiler,
            Path::new("cpp/nn_engine.cpp"),
            &nn_obj,
            &["-DACCELERATE_NEW_LAPACK"],
        );
    } else {
        compile_object(&compiler, Path::new("cpp/nn_engine.cpp"), &nn_obj, &[]);
    }
    objects.push(nn_obj);

    if target_os == "macos" {
        let metal_obj = out_dir.join("apple_gpu.o");
        compile_object(
            &compiler,
            Path::new("cpp/apple_gpu.mm"),
            &metal_obj,
            &["-x", "objective-c++", "-fobjc-arc"],
        );
        objects.push(metal_obj);
    }

    let lib_path = out_dir.join("libnn_engine.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &objects {
        ar.arg(obj);
    }
    let ar_status = ar
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke archiver 'ar': {err}"));
    if !ar_status.success() {
        panic!("archiving libnn_engine.a failed");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nn_engine");

    if target_os == "macos" {
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
