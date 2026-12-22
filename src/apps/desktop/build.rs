fn main() {
    tauri_build::build();
    if std::env::var("TARGET").is_ok_and(|target| target.ends_with("windows-msvc")) {
        // Tauri only links resource.lib into binary targets. Make it available
        // to the library's unit-test harness, which is not a Cargo test target.
        if let Ok(out_dir) = std::env::var("OUT_DIR") {
            println!("cargo:rustc-link-search=native={out_dir}");
        }
    }
}
