use anyhow::Context;
use std::ffi::OsString;

fn main() -> anyhow::Result<()> {
    // CLI: `folio [file.pdf]`
    let path: Option<OsString> = std::env::args_os().nth(1);

    let app = folio::app::FolioApp::bootstrap(path.as_deref())
        .context("failed to initialize Folio")?;

    let options = eframe::NativeOptions::default();
    eframe::run_native(
        "Folio",
        options,
        Box::new(
            move |_cc| -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>> {
                Ok(Box::new(app))
            },
        ),
    )
    .context("failed to run native app")
}