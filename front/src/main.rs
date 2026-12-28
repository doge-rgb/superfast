//! `superfast-serve` — Zero-Dependency Rust OpenAI / Responses / Anthropic HTTP+SSE Server
//! driving `libsuperfast.dylib` (`include/sf_abi.h` v1) on Apple M3 Ultra.

mod api;
mod engine_loop;
mod ffi;
mod http;
mod json;
mod mock_test;
mod tools;
mod web_search;

use crate::api::{handle_connection, ServerContext};
use crate::engine_loop::RunningEngine;
use crate::ffi::{EngineInitOptions, LoadedEngine, SF_SPEC_DFLASH2_TREE};
use crate::http::{posix, serve_listener, SHUTDOWN_REQUESTED};
use std::env;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

struct CliArgs {
    opts: EngineInitOptions,
    host: String,
    port: u16,
    model_name: Option<String>,
    default_temperature: f32,
    mock_test: bool,
}

fn print_usage(prog: &str) {
    eprintln!(
        "Usage: {prog} --model <PATH> [OPTIONS]\n\
         \n\
         Options:\n\
           --lib <PATH>                  Override the matching build's libsuperfast.dylib\n\
           --backend auto|direct|metal   Select execution backend (default: SF_BACKEND or auto)\n\
           --model, --pack <PATH>        Path to Qwen4 .sfpack file or safetensors directory\n\
           --draft-model, --draft <PATH> Optional path to DFlash2 .sfpack or safetensors directory\n\
           --tokenizer <PATH>            Optional path to tokenizer.json / tiktoken.model\n\
           --binary-archive <PATH>       Optional path to on-disk MTLBinaryArchive cache\n\
           --model-name <ALIAS>          Override primary served model ID\n\
           --host <ADDR>                 Bind address (default: 127.0.0.1)\n\
           --port <PORT>                 Bind TCP port (default: 18080)\n\
           --max-slots <1..64>           Max concurrent continuous-batch slots (default: 64)\n\
           --max-model-len <TOKENS>      Max context window per slot (default: 1048576)\n\
           --kv-pool-tokens <TOKENS>     Total paged QSA KV pool tokens (default: auto, 1048576 at >=256 GiB)\n\
           --max-radix-checkpoints <N>   Max cached Radix GDN+conv snapshots (default: 128)\n\
           --prefill-chunk-size <TOKENS> Prefill chunk (auto: 16384 at 512 GiB or more, else 4096)\n\
           --spec-mode <MODE>            dflash2-tree | dflash2 | mtp | none (default: dflash2-tree)\n\
           --max-verify-rows <N>         Max speculative/copy verify rows at C=1 (default: 64 direct, 32 metal)\n\
           --default-temperature <FLOAT> Default sampling temperature when omitted (default: 1.0)\n\
           --no-sam-copy                 Disable O(1) Baker Skeleton SAM & Copy drafters\n\
           --no-radix-cache              Disable Radix prefix cache (QSA + GDN S checkpoints)\n\
           --no-drafter-q4               Keep native draft head and DFlash2 precision\n\
           --no-bf16-ckpt                Keep parked Radix GDN state checkpoints in FP32\n\
           --mock-test                   Compile C11 mock dylib & run self-test suite (incl. C=64)\n\
           -h, --help                    Print this help message"
    );
}

fn matching_lib_path(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    let build = if dir.ends_with("metal-ref") {
        dir.parent()?.parent()?.join("build/metal-ref")
    } else {
        dir.parent()?.join("build")
    };
    Some(build.join("libsuperfast.dylib"))
}

fn resolve_default_lib_path() -> String {
    env::current_exe()
        .ok()
        .and_then(|exe| matching_lib_path(&exe))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("./build/libsuperfast.dylib"))
        .to_string_lossy()
        .into_owned()
}

fn parse_backend(value: &str, source: &str) -> Result<u8, String> {
    match value.to_ascii_lowercase().as_str() {
        "auto" => Ok(ffi::SF_BACKEND_AUTO),
        "direct" => Ok(ffi::SF_BACKEND_DIRECT),
        "metal" => Ok(ffi::SF_BACKEND_METAL),
        _ => Err(format!(
            "invalid {source} '{value}' (expected auto|direct|metal)"
        )),
    }
}

fn parse_cli() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().collect();
    let prog = args.first().map_or("superfast-serve", |s| s.as_str());

    let mut lib_path: Option<String> = None;
    let mut backend_mode = None;
    let mut model_path: Option<String> = None;
    let mut draft_model_path: Option<String> = None;
    let mut tokenizer_path: Option<String> = None;
    let mut binary_archive_path: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 18080;
    let mut max_slots: u32 = 64;
    let mut max_model_len: u32 = 1_048_576;
    let mut kv_pool_tokens: u32 = 0;
    let mut max_radix_checkpoints: u32 = 128;
    let mut prefill_chunk_size: u32 = 0;
    let mut spec_mode: u32 = SF_SPEC_DFLASH2_TREE;
    let mut max_verify_rows_c1: u32 = 0; // runtime chooses by GPU and scalar-order mode
    let mut enable_radix_cache = true;
    let mut enable_sam_and_copy = true;
    let mut quantize_drafter_q4 = true;
    let mut gdn_state_bf16_ckpt = true;
    let mut default_temperature: f32 = 1.0;
    let mut mock_test = false;

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let mut next_val = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing argument for '{flag}'"))
        };

        match flag {
            "-h" | "--help" => {
                print_usage(prog);
                std::process::exit(0);
            }
            "--mock-test" => mock_test = true,
            "--lib" => lib_path = Some(next_val()?),
            "--backend" => backend_mode = Some(parse_backend(&next_val()?, "--backend")?),
            "--model" | "--pack" | "-m" => model_path = Some(next_val()?),
            "--draft-model" | "--draft" | "--drafter" => draft_model_path = Some(next_val()?),
            "--tokenizer" => tokenizer_path = Some(next_val()?),
            "--binary-archive" => binary_archive_path = Some(next_val()?),
            "--model-name" | "--alias" => model_name = Some(next_val()?),
            "--host" => host = next_val()?,
            "--port" | "-p" => {
                port = next_val()?
                    .parse::<u16>()
                    .map_err(|_| "invalid --port (expected 1..65535)".to_string())?;
            }
            "--max-slots" => {
                max_slots = next_val()?
                    .parse::<u32>()
                    .map_err(|_| "invalid --max-slots".to_string())?;
                if !(1..=64).contains(&max_slots) {
                    return Err("--max-slots must be between 1 and 64".to_string());
                }
            }
            "--max-model-len" => {
                max_model_len = next_val()?
                    .parse::<u32>()
                    .map_err(|_| "invalid --max-model-len".to_string())?;
            }
            "--kv-pool-tokens" => {
                kv_pool_tokens = next_val()?
                    .parse::<u32>()
                    .map_err(|_| "invalid --kv-pool-tokens".to_string())?;
            }
            "--max-radix-checkpoints" => {
                max_radix_checkpoints = next_val()?
                    .parse::<u32>()
                    .map_err(|_| "invalid --max-radix-checkpoints".to_string())?;
            }
            "--prefill-chunk-size" => {
                prefill_chunk_size = next_val()?
                    .parse::<u32>()
                    .map_err(|_| "invalid --prefill-chunk-size".to_string())?;
            }
            "--spec-mode" => {
                spec_mode = ffi::parse_spec_mode(&next_val()?)?;
            }
            "--max-verify-rows" => {
                max_verify_rows_c1 = next_val()?
                    .parse::<u32>()
                    .map_err(|_| "invalid --max-verify-rows".to_string())?;
            }
            "--default-temperature" => {
                default_temperature = next_val()?
                    .parse::<f32>()
                    .map_err(|_| "invalid --default-temperature".to_string())?;
                if default_temperature < 0.0 || !default_temperature.is_finite() {
                    return Err("--default-temperature must be >= 0.0".to_string());
                }
            }
            "--no-sam-copy" => enable_sam_and_copy = false,
            "--no-radix-cache" => enable_radix_cache = false,
            "--no-drafter-q4" => quantize_drafter_q4 = false,
            "--no-bf16-ckpt" => gdn_state_bf16_ckpt = false,
            other => {
                return Err(format!(
                    "unknown argument '{other}' (pass --help for usage)"
                ));
            }
        }
        i += 1;
    }

    let backend_mode = match backend_mode {
        Some(mode) => mode,
        None => match env::var_os("SF_BACKEND") {
            Some(s) if !s.is_empty() => parse_backend(&s.to_string_lossy(), "SF_BACKEND")?,
            _ => ffi::SF_BACKEND_AUTO,
        },
    };

    if !mock_test && model_path.is_none() {
        return Err("missing required --model <PATH> (or pass --mock-test)".to_string());
    }

    Ok(CliArgs {
        opts: EngineInitOptions {
            lib_path: lib_path.unwrap_or_else(resolve_default_lib_path),
            backend_mode,
            model_path: model_path.unwrap_or_default(),
            draft_model_path,
            tokenizer_path,
            binary_archive_path,
            max_slots,
            max_model_len,
            kv_pool_tokens,
            max_radix_checkpoints,
            spec_mode,
            max_verify_rows_c1,
            prefill_chunk_size,
            enable_radix_cache,
            enable_sam_and_copy,
            quantize_drafter_q4,
            gdn_state_bf16_ckpt,
        },
        host,
        port,
        model_name,
        default_temperature,
        mock_test,
    })
}

fn main() {
    posix::install_signal_handlers();

    let cli = match parse_cli() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("[superfast-serve] error: {msg}");
            std::process::exit(2);
        }
    };

    if cli.mock_test {
        if let Err(e) = mock_test::run_mock_self_test() {
            eprintln!("[superfast-serve] mock-test FAILED: {e}");
            std::process::exit(1);
        }
        return;
    }

    let t0 = Instant::now();
    eprintln!(
        "[superfast-serve] Loading '{}' (model='{}', draft={:?}, spec={}, slots={}, verify_rows={})...",
        cli.opts.lib_path,
        cli.opts.model_path,
        cli.opts.draft_model_path,
        ffi::spec_mode_name(cli.opts.spec_mode),
        cli.opts.max_slots,
        cli.opts.max_verify_rows_c1,
    );

    let loaded = match LoadedEngine::load(&cli.opts) {
        Ok(e) => Arc::new(e),
        Err(err) => {
            eprintln!("[superfast-serve] Engine initialization failed: {err}");
            std::process::exit(1);
        }
    };

    let info = *loaded.info();
    let bind_addr = format!("{}:{}", cli.host, cli.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("[superfast-serve] Failed to bind {bind_addr}: {err}");
            std::process::exit(1);
        }
    };

    let mut running = RunningEngine::start(loaded);
    let ctx = Arc::new(ServerContext::new(
        Arc::clone(&running.handle),
        cli.model_name,
        &cli.opts.model_path,
        cli.default_temperature,
    ));

    eprintln!(
        "[superfast-serve] Ready in {:.2}s on http://{bind_addr}\n\
         [superfast-serve]   engine      : {} (ABI v{}) | backend: {}\n\
         [superfast-serve]   model_id    : {} (aliases: {:?})\n\
         [superfast-serve]   mapped      : {:.2} GiB target + {:.2} GiB draft\n\
         [superfast-serve]   spec_mode   : {} | caps: {:?}\n\
         [superfast-serve]   capacity    : {} slots | {} ctx | {} KV pool tokens",
        t0.elapsed().as_secs_f64(),
        info.engine_name_str(),
        info.abi_version,
        ffi::active_backend_name(info.capabilities),
        ctx.primary_model_id,
        ctx.model_aliases,
        info.model_bytes_mapped as f64 / (1024.0 * 1024.0 * 1024.0),
        info.draft_bytes_mapped as f64 / (1024.0 * 1024.0 * 1024.0),
        ffi::spec_mode_name(info.active_spec_mode),
        ffi::capability_names(info.capabilities),
        info.max_slots,
        info.max_model_len,
        info.kv_pool_tokens,
    );

    let ctx_loop = Arc::clone(&ctx);
    if let Err(err) = serve_listener(listener, &SHUTDOWN_REQUESTED, move |sock| {
        handle_connection(&ctx_loop, sock);
    }) {
        eprintln!("[superfast-serve] HTTP listener error: {err}");
    }

    eprintln!("[superfast-serve] Shutting down engine...");
    running.shutdown();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_names() {
        assert_eq!(parse_backend("AuTo", "--backend"), Ok(ffi::SF_BACKEND_AUTO));
        assert_eq!(
            parse_backend("DIRECT", "SF_BACKEND"),
            Ok(ffi::SF_BACKEND_DIRECT)
        );
        assert_eq!(
            parse_backend("metal", "--backend"),
            Ok(ffi::SF_BACKEND_METAL)
        );
        assert!(parse_backend("unknown", "SF_BACKEND").is_err());
    }

    #[test]
    fn matching_libraries() {
        for subdir in ["", "metal-ref"] {
            let exe = Path::new("/repo/bin").join(subdir).join("superfast-serve");
            let lib = Path::new("/repo/build")
                .join(subdir)
                .join("libsuperfast.dylib");
            assert_eq!(matching_lib_path(&exe), Some(lib));
        }
    }
}
