use anyhow::{bail, Context};
use std::path::PathBuf;

use tinta::app::{CliOpts, TintaApp};
use tinta::theme::Theme;

// Mission phase 1: mimalloc as the global allocator (arena workloads hammer
// the allocator with millions of small object-stream/xref allocations).
// Gated off for debug/test profiles: mupdf-sys compiles its C library with the
// release CRT (/MD) regardless of profile, while mimalloc-sys follows cargo's
// profile — mixing debug/release CRTs fails the MSVC link (LNK2038). Release
// builds (the shipped binary and `tinta --arena`) keep mimalloc.
#[cfg(all(not(debug_assertions), not(test)))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> anyhow::Result<()> {
    // Arena bench mode (pdf-arena): tinta --arena FICHERO LADO_PX PREFIJO PAGINA...
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(String::as_str) == Some("--arena") {
        std::process::exit(tinta::arena::run(&argv[2..]));
    }
    // CLI: tinta [file.pdf] [--page N] [--zoom N] [--theme light|dark|sepia]
    let mut opts = CliOpts::default();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy().into_owned();
        match text.as_str() {
            "-V" | "--version" => {
                println!("tinta {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "-h" | "--help" => {
                println!(
                    "usage: tinta [file.pdf] [--page N] [--zoom N] [--theme light|dark|sepia]"
                );
                return Ok(());
            }
            "--page" => {
                opts.page = args
                    .next()
                    .and_then(|a| a.into_string().ok())
                    .and_then(|s| s.parse().ok())
            }
            "--zoom" => {
                opts.zoom = args
                    .next()
                    .and_then(|a| a.into_string().ok())
                    .and_then(|s| s.parse().ok())
            }
            "--theme" => opts.theme = args.next().and_then(|a| parse_theme(&a.to_string_lossy())),
            s if s.starts_with("--page=") => opts.page = s[7..].parse().ok(),
            s if s.starts_with("--zoom=") => opts.zoom = s[7..].parse().ok(),
            s if s.starts_with("--theme=") => opts.theme = parse_theme(&s[8..]),
            s if s.starts_with('-') => bail!("unknown option: {s}"),
            _ => {
                if opts.path.is_none() {
                    opts.path = Some(PathBuf::from(arg));
                }
            }
        }
    }

    let app = TintaApp::bootstrap(opts).context("failed to initialize Tinta")?;

    let mut viewport = egui::ViewportBuilder::default();
    // Initial window: DIN A4 portrait in pixels (210×297 mm at 96 DPI).
    viewport = viewport.with_inner_size([794.0, 1123.0]);
    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../icon.png")) {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Tinta",
        options,
        Box::new(
            move |_cc| -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>> {
                Ok(Box::new(app))
            },
        ),
    )
    .context("failed to run native app")
}

fn parse_theme(s: &str) -> Option<Theme> {
    match s {
        "light" => Some(Theme::Light),
        "dark" => Some(Theme::Dark),
        "sepia" => Some(Theme::Sepia),
        _ => None,
    }
}
