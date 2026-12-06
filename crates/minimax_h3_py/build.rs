//! Configures macOS `dynamic_lookup` linker flags when building `_minimax_h3` as a Python
//! `cdylib` extension module via `cargo build` or `maturin`.

fn main() {
    if std::env::var_os("CARGO_FEATURE_EXTENSION_MODULE").is_some() {
        pyo3_build_config::add_extension_module_link_args();
    }
}
