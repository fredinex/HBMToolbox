//! Inject the project version into the crate at build time so the module's
//! `version()` always reports the SAME number as the repo-root VERSION file
//! (the single source of truth: VERSION -> pyproject / __init__.__version__).
//!
//! Done in build.rs rather than `include_str!` so a bumped VERSION reliably
//! forces a rebuild: `rerun-if-changed` reruns this script when VERSION changes,
//! which updates the emitted `DYNAPARSER_VERSION` and recompiles the crate.
use std::path::Path;

fn main() {
    // CARGO_MANIFEST_DIR is the crate root (HBMToolbox/DynaParser/_rust/), set by
    // cargo for build scripts (CWD is not guaranteed under every builder, e.g.
    // maturin). VERSION sits at the repo root -- three levels up -- and ships in
    // the sdist (pyproject [tool.maturin].include), so source builds resolve it.
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let version_file = Path::new(&manifest).join("../../..").join("VERSION");
    let version = std::fs::read_to_string(&version_file)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", version_file.display()));
    println!("cargo:rustc-env=DYNAPARSER_VERSION={}", version.trim());
    println!("cargo:rerun-if-changed={}", version_file.display());
}
