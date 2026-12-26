//! Starboard (`starboard-nx/.github`) terminal theme.
//!
//! Zero-dependency ANSI formatting aligned with the Starboard brand palette:
//! - Port / Joy-Con Red:      `#FF3B4E` (left horizon segment, errors)
//! - Starboard / Joy-Con Cyan:`#00C3E3` (right horizon segment, step badges)
//! - Sail White:              `#F8FAFC` (centre horizon segment, headings)
//! - Lantern / Star Gold:     `#FACC15` (`✦` star mark, warnings, timings)
//! - Ocean Blue:              `#38BDF8` (title/product accent)
//! - Slate:                   `#64748B` (borders, muted hints)
//!
//! Automatically disables ANSI escapes when stdout/stderr is not a TTY, when
//! `NO_COLOR` is set, or when `TERM=dumb`, while honoring `FORCE_COLOR` /
//! `CLICOLOR_FORCE`.

use std::env;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(windows)]
static WINDOWS_VT_ENABLED: AtomicBool = AtomicBool::new(false);
static LIVE_PROGRESS_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Enables ANSI truecolor escape sequences and UTF-8 output on classic Windows
/// console windows (`conhost.exe`) when launched by double-click or drag-and-drop.
pub fn init_terminal() {
    #[cfg(windows)]
    {
        const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
        const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
        const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
        const CP_UTF8: u32 = 65001;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(nStdHandle: u32) -> isize;
            fn GetConsoleMode(hConsoleHandle: isize, lpMode: *mut u32) -> i32;
            fn SetConsoleMode(hConsoleHandle: isize, dwMode: u32) -> i32;
            fn SetConsoleOutputCP(wCodePageID: u32) -> i32;
        }
        unsafe {
            let mut ok = false;
            for handle_id in [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
                let h = GetStdHandle(handle_id);
                if h != 0 && h != -1 {
                    let mut mode: u32 = 0;
                    if GetConsoleMode(h, &mut mode) != 0 {
                        if SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 {
                            ok = true;
                        }
                    }
                }
            }
            if ok {
                let _ = SetConsoleOutputCP(CP_UTF8);
                WINDOWS_VT_ENABLED.store(true, Ordering::Relaxed);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Plain,
    Ansi256,
    TrueColor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    pub color: ColorMode,
    pub unicode: bool,
}

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";

fn env_is_truthy(key: &str) -> bool {
    match env::var(key) {
        Ok(v) => {
            let t = v.trim();
            !t.is_empty() && t != "0" && !t.eq_ignore_ascii_case("false")
        }
        Err(_) => false,
    }
}

fn detect_color_capability() -> ColorMode {
    if let Ok(ct) = env::var("COLORTERM") {
        let lower = ct.to_ascii_lowercase();
        if lower.contains("truecolor") || lower.contains("24bit") {
            return ColorMode::TrueColor;
        }
    }
    if let Ok(tp) = env::var("TERM_PROGRAM") {
        if matches!(
            tp.as_str(),
            "iTerm.app"
                | "vscode"
                | "WezTerm"
                | "ghostty"
                | "Ghostty"
                | "Hyper"
                | "Alacritty"
                | "WarpTerminal"
        ) {
            return ColorMode::TrueColor;
        }
    }
    if env::var_os("WT_SESSION").is_some() {
        return ColorMode::TrueColor;
    }
    ColorMode::Ansi256
}

fn detect_color_for_tty(is_tty: bool) -> ColorMode {
    if env::var("NO_COLOR")
        .map(|v| !v.is_empty())
        .unwrap_or(false)
    {
        return ColorMode::Plain;
    }
    if env_is_truthy("FORCE_COLOR") || env_is_truthy("CLICOLOR_FORCE") {
        return detect_color_capability();
    }
    if !is_tty {
        return ColorMode::Plain;
    }
    // The classic Windows console shows escape codes as text unless the
    // program turns on its terminal mode; Windows Terminal (WT_SESSION),
    // ConEmu (ConEmuANSI=ON) and Unix-like shells (TERM) render them.
    #[cfg(windows)]
    {
        let con_emu = env::var("ConEmuANSI").map(|v| v == "ON").unwrap_or(false);
        let vt_ready = WINDOWS_VT_ENABLED.load(Ordering::Relaxed);
        if !vt_ready && env::var_os("WT_SESSION").is_none() && env::var_os("TERM").is_none() && !con_emu {
            return ColorMode::Plain;
        }
    }
    if let Ok(term) = env::var("TERM") {
        if term.is_empty() || term == "dumb" {
            return ColorMode::Plain;
        }
    }
    detect_color_capability()
}

fn detect_unicode() -> bool {
    #[cfg(windows)]
    {
        WINDOWS_VT_ENABLED.load(Ordering::Relaxed)
            || env::var_os("WT_SESSION").is_some()
            || env::var_os("TERM_PROGRAM").is_some()
            || env::var("TERM")
                .map(|t| t.contains("xterm"))
                .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        for key in ["LC_ALL", "LC_CTYPE", "LANG"] {
            if let Ok(val) = env::var(key) {
                let v = val.trim();
                if !v.is_empty() {
                    let lower = v.to_ascii_lowercase();
                    return lower.contains("utf-8") || lower.contains("utf8");
                }
            }
        }
        cfg!(target_os = "macos")
    }
}

impl Theme {
    /// Auto-detect colour & Unicode capability for stdout.
    pub fn for_stdout() -> Self {
        let color = detect_color_for_tty(io::stdout().is_terminal());
        let unicode = color != ColorMode::Plain && detect_unicode();
        Self { color, unicode }
    }

    /// Auto-detect colour & Unicode capability for stderr.
    pub fn for_stderr() -> Self {
        let color = detect_color_for_tty(io::stderr().is_terminal());
        let unicode = color != ColorMode::Plain && detect_unicode();
        Self { color, unicode }
    }

    /// Plain ASCII theme with zero ANSI escapes (ideal for logs & tests).
    pub const fn plain() -> Self {
        Self {
            color: ColorMode::Plain,
            unicode: false,
        }
    }

    /// Truecolor + Unicode theme (ideal for previews & tests).
    pub const fn truecolor() -> Self {
        Self {
            color: ColorMode::TrueColor,
            unicode: true,
        }
    }

    #[inline]
    fn fg(&self, rgb: &'static str, c256: &'static str) -> &'static str {
        match self.color {
            ColorMode::Plain => "",
            ColorMode::Ansi256 => c256,
            ColorMode::TrueColor => rgb,
        }
    }

    #[inline]
    fn reset(&self) -> &str {
        if self.color == ColorMode::Plain {
            ""
        } else {
            RESET
        }
    }

    #[inline]
    fn bold(&self) -> &str {
        if self.color == ColorMode::Plain {
            ""
        } else {
            BOLD
        }
    }

    // Palette tokens matching starboard-nx/.github SVGs
    fn red(&self) -> &str {
        self.fg("\x1b[38;2;255;59;78m", "\x1b[38;5;203m")
    }
    fn cyan(&self) -> &str {
        self.fg("\x1b[38;2;0;195;227m", "\x1b[38;5;44m")
    }
    fn white(&self) -> &str {
        self.fg("\x1b[38;2;248;250;252m", "\x1b[38;5;255m")
    }
    fn gold(&self) -> &str {
        self.fg("\x1b[38;2;250;204;21m", "\x1b[38;5;220m")
    }
    fn ocean(&self) -> &str {
        self.fg("\x1b[38;2;56;189;248m", "\x1b[38;5;39m")
    }
    fn slate(&self) -> &str {
        self.fg("\x1b[38;2;100;116;139m", "\x1b[38;5;244m")
    }
    fn mint(&self) -> &str {
        self.fg("\x1b[38;2;52;211;153m", "\x1b[38;5;79m")
    }

    /// 3-segment Starboard horizon bar: Port Red / Sail White / Starboard Cyan.
    pub fn format_rule(&self) -> String {
        if self.unicode {
            format!(
                "  {r}━━━━━━━━━━━━━━━━━━{w}━━━━━━━━━━━━━━{c}━━━━━━━━━━━━━━━━━━{z}",
                r = self.red(),
                w = self.white(),
                c = self.cyan(),
                z = self.reset(),
            )
        } else {
            format!(
                "  {r}------------------{w}--------------{c}------------------{z}",
                r = self.red(),
                w = self.white(),
                c = self.cyan(),
                z = self.reset(),
            )
        }
    }

    /// Header banner: `✦  STARBOARD  ·  <product>` + 3-segment horizon bar.
    pub fn format_banner(&self, product: &str, subtitle: &str) -> String {
        let star = if self.unicode { "✦" } else { "*" };
        let sep = if self.unicode { "·" } else { "-" };
        let mut out = format!(
            "\n  {g}{star}{z}  {b}STARBOARD{z}  {s}{sep}{z}  {o}{product}{z}\n{}\n",
            self.format_rule(),
            g = self.gold(),
            b = self.bold(),
            s = self.slate(),
            o = self.ocean(),
            z = self.reset(),
        );
        if !subtitle.is_empty() {
            out.push_str(&format!(
                "  {s}{subtitle}{z}\n",
                s = self.slate(),
                z = self.reset(),
            ));
        }
        out
    }

    /// Numbered step header, e.g. `  [1/4] Verifying and extracting game dump...`.
    pub fn format_step(&self, step: usize, total: usize, text: &str) -> String {
        format!(
            "  {s}[{z}{b}{c}{step}/{total}{z}{s}]{z} {b}{text}{z}",
            s = self.slate(),
            b = self.bold(),
            c = self.cyan(),
            z = self.reset(),
        )
    }

    /// Tricolor Starboard horizon progress bar (Port Red -> Sail White -> Starboard Cyan).
    pub fn format_progress_bar(&self, pct: u8, width: usize) -> String {
        let clamped = pct.min(100) as usize;
        let width = width.max(6);
        let filled = (width * clamped + 50) / 100;
        let fill_ch = if self.unicode { '█' } else { '#' };
        let empty_ch = if self.unicode { '░' } else { '-' };
        let third = width / 3;
        let two_thirds = (width * 2) / 3;

        let mut bar = String::with_capacity(width * 16 + 32);
        let mut active_color: Option<&str> = None;
        for i in 0..width {
            let (col, ch) = if i < filled {
                let c = if i < third {
                    self.red()
                } else if i < two_thirds {
                    self.white()
                } else {
                    self.cyan()
                };
                (c, fill_ch)
            } else {
                (self.slate(), empty_ch)
            };
            if active_color != Some(col) {
                bar.push_str(col);
                active_color = Some(col);
            }
            bar.push(ch);
        }
        bar.push_str(self.reset());
        format!(
            "{bar} {b}{w}{clamped:>3}%{z}",
            b = self.bold(),
            w = self.white(),
            z = self.reset(),
        )
    }

    /// In-progress step line with Starboard progress bar (for interactive TTY redraw).
    pub fn format_step_progress(&self, step: usize, total: usize, text: &str, pct: u8) -> String {
        let mark = if self.unicode { "✦" } else { "*" };
        format!(
            "  {g}{mark}{z} {s}[{z}{b}{c}{step}/{total}{z}{s}]{z} {b}{text:<34}{z} {}",
            self.format_progress_bar(pct, 24),
            g = self.gold(),
            s = self.slate(),
            b = self.bold(),
            c = self.cyan(),
            z = self.reset(),
        )
    }

    /// Completed step line with mint checkmark and step elapsed duration.
    pub fn format_step_done(
        &self,
        step: usize,
        total: usize,
        text: &str,
        elapsed_secs: f64,
    ) -> String {
        let check = if self.unicode { "✓" } else { "+" };
        format!(
            "  {m}{check}{z} {s}[{z}{c}{step}/{total}{z}{s}]{z} {text:<48} {s}{elapsed_secs:>5.2}s{z}",
            m = self.mint(),
            s = self.slate(),
            c = self.cyan(),
            z = self.reset(),
        )
    }

    /// True when stdout is a colored interactive terminal that supports `\r` line redraw.
    pub fn supports_live_progress(&self) -> bool {
        self.color != ColorMode::Plain && io::stdout().is_terminal()
    }

    /// Draws an in-place progress line on interactive terminals, or prints a normal step line otherwise.
    pub fn print_step_progress(&self, step: usize, total: usize, text: &str, pct: u8) {
        if self.supports_live_progress() {
            LIVE_PROGRESS_ACTIVE.store(true, Ordering::Relaxed);
            print!("\r\x1b[2K{}", self.format_step_progress(step, total, text, pct));
            let _ = io::stdout().flush();
        } else {
            self.print_step(step, total, text);
        }
    }

    /// Replaces the current progress line with a completed checkmark + timing on interactive TTYs.
    pub fn print_step_done(&self, step: usize, total: usize, text: &str, elapsed_secs: f64) {
        LIVE_PROGRESS_ACTIVE.store(false, Ordering::Relaxed);
        if self.supports_live_progress() {
            println!("\r\x1b[2K{}", self.format_step_done(step, total, text, elapsed_secs));
        } else {
            println!("{}", self.format_step_done(step, total, text, elapsed_secs));
        }
    }

    /// Indented muted detail line under a step.
    pub fn format_detail(&self, text: &str) -> String {
        format!("        {s}{text}{z}", s = self.slate(), z = self.reset())
    }

    /// Completion headline (`✦  Ready in 0.70s`) followed by the 3-segment horizon bar.
    pub fn format_ready(&self, headline: &str) -> String {
        let star = if self.unicode { "✦" } else { "*" };
        format!(
            "\n  {g}{star}{z}  {b}{m}{headline}{z}\n{}",
            self.format_rule(),
            g = self.gold(),
            b = self.bold(),
            m = self.mint(),
            z = self.reset(),
        )
    }

    /// Aligned key-value summary row.
    pub fn format_kv(&self, key: &str, value: &str) -> String {
        format!(
            "     {s}{key:<11}{z} {value}",
            s = self.slate(),
            z = self.reset(),
        )
    }

    /// Aligned key-value summary row with Starboard Cyan accent on the value.
    pub fn format_kv_accent(&self, key: &str, value: &str) -> String {
        format!(
            "     {s}{key:<11}{z} {b}{c}{value}{z}",
            s = self.slate(),
            b = self.bold(),
            c = self.cyan(),
            z = self.reset(),
        )
    }

    /// Warning message (Lantern Gold prefix when colored).
    pub fn format_warn(&self, text: &str) -> String {
        format!(
            "  {b}{g}Note:{z} {text}",
            b = self.bold(),
            g = self.gold(),
            z = self.reset(),
        )
    }

    /// Error message (Port Red prefix when colored).
    pub fn format_err(&self, prefix: &str, text: &str) -> String {
        format!(
            "{b}{r}{prefix}:{z} {text}",
            b = self.bold(),
            r = self.red(),
            z = self.reset(),
        )
    }

    pub fn print_banner(&self, product: &str, subtitle: &str) {
        print!("{}", self.format_banner(product, subtitle));
    }

    pub fn print_step(&self, step: usize, total: usize, text: &str) {
        println!("{}", self.format_step(step, total, text));
    }

    pub fn print_detail(&self, text: &str) {
        println!("{}", self.format_detail(text));
    }

    pub fn print_ready(&self, headline: &str) {
        println!("{}", self.format_ready(headline));
    }

    pub fn print_kv(&self, key: &str, value: &str) {
        println!("{}", self.format_kv(key, value));
    }

    pub fn print_kv_accent(&self, key: &str, value: &str) {
        println!("{}", self.format_kv_accent(key, value));
    }

    pub fn print_warn(&self, text: &str) {
        println!("{}", self.format_warn(text));
    }

    pub fn eprint_err(&self, prefix: &str, text: &str) {
        if LIVE_PROGRESS_ACTIVE.swap(false, Ordering::Relaxed) {
            println!();
            let _ = io::stdout().flush();
        }
        eprintln!("{}", self.format_err(prefix, text));
    }
}

/// Format an integer with comma thousands separators (`11482` -> `"11,482"`).
pub fn format_count(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_theme_emits_zero_ansi_and_ascii_only() {
        let t = Theme::plain();
        let banner = t.format_banner("Super Mario 3D Land", "Zero-dependency setup");
        assert!(!banner.contains('\x1b'));
        assert!(banner.is_ascii());
        assert!(banner.contains("STARBOARD  -  Super Mario 3D Land"));
        assert!(!banner.contains("NX"));
        assert!(banner.contains("Super Mario 3D Land"));

        let step = t.format_step(1, 4, "Verifying dump");
        assert!(!step.contains('\x1b'));
        assert!(step.contains("[1/4] Verifying dump"));

        let ready = t.format_ready("Ready in 0.70s");
        assert!(!ready.contains('\x1b'));
        assert!(ready.contains("Ready in 0.70s"));

        let err = t.format_err("sm3dl-switch-setup error", "missing dump");
        assert_eq!(err, "sm3dl-switch-setup error: missing dump");

        let bar = t.format_progress_bar(50, 24);
        assert!(!bar.contains('\x1b'));
        assert!(bar.is_ascii());
        assert!(bar.contains("############------------"));
        assert!(bar.contains("50%"));

        let done = t.format_step_done(2, 4, "Compiled Switch AOT plugin", 0.42);
        assert!(!done.contains('\x1b'));
        assert!(done.is_ascii());
        assert!(done.contains("[2/4]"));
        assert!(done.contains("0.42s"));
    }

    #[test]
    fn truecolor_theme_uses_starboard_palette() {
        let t = Theme::truecolor();
        let banner = t.format_banner("Super Mario 3D Land", "Setup");
        // Port Red (#FF3B4E), Starboard Cyan (#00C3E3), Lantern Gold (#FACC15), Ocean Blue (#38BDF8)
        assert!(banner.contains("\x1b[38;2;255;59;78m"));
        assert!(banner.contains("\x1b[38;2;0;195;227m"));
        assert!(banner.contains("\x1b[38;2;250;204;21m"));
        assert!(banner.contains("\x1b[38;2;56;189;248m"));
        assert!(banner.contains('✦'));
        assert!(banner.contains('━'));

        let bar = t.format_progress_bar(100, 24);
        assert!(bar.contains("\x1b[38;2;255;59;78m"));
        assert!(bar.contains("\x1b[38;2;248;250;252m"));
        assert!(bar.contains("\x1b[38;2;0;195;227m"));
        assert!(bar.contains('█'));
        assert!(bar.contains("100%"));
    }

    #[test]
    fn format_count_adds_thousands_commas() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1000), "1,000");
        assert_eq!(format_count(11482), "11,482");
        assert_eq!(format_count(1_234_567), "1,234,567");
    }
}
