fn main() {
    tauri_build::build();
    // Desktop examples link the same Win32 dialogs as the Tauri binary.
    if std::env::var("TARGET").is_ok_and(|target| target.ends_with("windows-msvc")) {
        println!("cargo:rustc-link-arg-examples=/MANIFEST:EMBED");
        // Tauri only links resource.lib into binary targets. Make it available
        // to the library's unit-test harness, which is not a Cargo test target.
        if let Ok(out_dir) = std::env::var("OUT_DIR") {
            println!("cargo:rustc-link-search=native={out_dir}");
        }
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/prefill_replay.manifest");
        println!("cargo:rerun-if-changed={}", manifest.display());
        println!(
            "cargo:rustc-link-arg-examples=/MANIFESTINPUT:{}",
            manifest.display()
        );
    }
}
