fn main() {
    #[cfg(feature = "ui")]
    slint_build::compile("ui/studio.slint").expect("failed to compile ui/studio.slint");
}