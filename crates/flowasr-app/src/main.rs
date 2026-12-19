#![cfg_attr(windows, windows_subsystem = "windows")]

use flowasr_core::config::AppConfig;
use std::path::PathBuf;
use std::process::ExitCode;

struct CliOptions {
    config_path: Option<PathBuf>,
    check_config: bool,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut args = std::env::args().skip(1);
    let mut config_path = None;
    let mut check_config = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --config".to_string())?;
                config_path = Some(PathBuf::from(value));
            }
            "--check-config" => {
                check_config = true;
            }
            other => {
                return Err(format!("unrecognized argument: {other}"));
            }
        }
    }

    Ok(CliOptions {
        config_path,
        check_config,
    })
}

fn main() -> ExitCode {
    let cli = match parse_cli_args() {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("FlowASR: {err}");
            return ExitCode::FAILURE;
        }
    };

    let config_path = cli
        .config_path
        .unwrap_or_else(AppConfig::default_config_path);

    let config = match AppConfig::load_or_create(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("FlowASR: {err}");
            return ExitCode::FAILURE;
        }
    };

    if cli.check_config {
        let zipformer =
            flowasr_app::pipeline::resolve_model_path(&config.models.streaming_zipformer_dir, Some(&config_path));
        let asr =
            flowasr_app::pipeline::resolve_model_path(&config.models.second_pass_asr_model, Some(&config_path));
        let asr_1_7b = flowasr_app::pipeline::resolve_model_path(
            &config.models.second_pass_asr_1_7b_model,
            Some(&config_path),
        );
        let rev =
            flowasr_app::pipeline::resolve_model_path(&config.models.revision_model, Some(&config_path));
        println!(
            "FlowASR config OK: trigger_hotkey=\"{}\" trigger_mode={:?} streaming_mode={:?} enable_revision={} qwen3_chunk_size_ms={} typing_pace_ms={} shift_enter_newlines={} memory_mode={:?} gpu_idle_unload_secs={} models=(zipformer:{}, asr_0_6b:{}, asr_1_7b:{}, revision:{}) path={}",
            config.trigger_hotkey,
            config.trigger_mode,
            config.streaming_mode,
            config.enable_revision,
            config.qwen3_chunk_size_ms,
            config.typing_pace_ms,
            config.shift_enter_newlines,
            config.memory_mode,
            config.gpu_idle_unload_secs,
            if zipformer.is_dir() { "found" } else { "missing" },
            if asr.is_file() { "found" } else { "missing" },
            if asr_1_7b.is_file() { "found" } else { "missing" },
            if rev.is_file() { "found" } else { "missing" },
            config_path.display()
        );
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        if let Err(err) = run_windows_app(config, config_path) {
            eprintln!("FlowASR runtime error: {err}");
            return ExitCode::FAILURE;
        }
        ExitCode::SUCCESS
    }

    #[cfg(not(windows))]
    {
        let _ = (config, config_path);
        eprintln!("FlowASR v1 targets native Windows 11. Run with --check-config to validate config.toml on non-Windows hosts.");
        ExitCode::SUCCESS
    }
}

#[cfg(windows)]
fn run_windows_app(config: AppConfig, config_path: PathBuf) -> Result<(), String> {
    use flowasr_app::LocalPipelineBackend;
    use flowasr_core::domain::SessionPhase;
    use flowasr_core::session::DictationController;
    use flowasr_core::traits::DesktopHost;
    use flowasr_win32::{
        notify_existing_instance_to_open_settings, InstanceAcquisition, SingleInstanceGuard,
        Win32DesktopHost,
    };
    use std::sync::mpsc::RecvTimeoutError;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    // Single-instance check: a second launch (e.g. from a pinned taskbar icon) opens the running
    // instance's Settings window instead of creating a duplicate tray icon.
    let _instance_guard = match SingleInstanceGuard::acquire().map_err(|e| e.to_string())? {
        InstanceAcquisition::Primary(guard) => guard,
        InstanceAcquisition::AlreadyRunning => {
            notify_existing_instance_to_open_settings();
            return Ok(());
        }
    };

    let initial_hotkey = config.trigger_hotkey.clone();
    let (host, event_rx, tray) =
        Win32DesktopHost::start(initial_hotkey).map_err(|e| e.to_string())?;
    let backend = Arc::new(LocalPipelineBackend::from_config(&config, Some(&config_path)));

    let host_for_worker = Arc::clone(&host);
    let worker = thread::Builder::new()
        .name("flowasr-controller".to_string())
        .spawn(move || {
            let mut controller = match DictationController::with_config_path(
                config,
                config_path,
                host_for_worker.clone(),
                backend,
            ) {
                Ok(c) => c,
                Err(err) => {
                    host_for_worker.notify_tray("FlowASR Error", &err.to_string());
                    host_for_worker.request_tray_shutdown();
                    return;
                }
            };

            let notify_if_unreported =
                |controller: &mut DictationController, err: &dyn std::fmt::Display| {
                    if !controller.take_last_error_notified() {
                        host_for_worker.notify_tray("FlowASR Error", &err.to_string());
                    }
                };

            while !controller.is_quit_requested() {
                // Use a tighter 5 ms poll timeout during active Dictation Sessions so Live Stream
                // frames are pumped promptly without adding 20–31 ms event-loop jitter.
                let poll_timeout = if controller.phase() == SessionPhase::Listening {
                    Duration::from_millis(5)
                } else {
                    Duration::from_millis(20)
                };

                match event_rx.recv_timeout(poll_timeout) {
                    Ok(ev) => {
                        if let Err(err) = controller.handle_event(ev) {
                            notify_if_unreported(&mut controller, &err);
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }

                while let Ok(ev) = event_rx.try_recv() {
                    if let Err(err) = controller.handle_event(ev) {
                        notify_if_unreported(&mut controller, &err);
                    }
                }

                if controller.phase() == SessionPhase::Listening {
                    if let Err(err) = controller.pump_audio() {
                        notify_if_unreported(&mut controller, &err);
                    }
                } else if let Err(err) = controller.tick_idle_lifecycle() {
                    host_for_worker.notify_tray("FlowASR Memory", &err.to_string());
                }
            }

            host_for_worker.request_tray_shutdown();
        })
        .map_err(|e| format!("failed to spawn controller thread: {e}"))?;

    // Run Win32 System Tray message loop on the main thread until Quit is selected.
    tray.run_message_loop();

    // Ensure worker exits cleanly before dropping Win32DesktopHost (which unhooks WH_KEYBOARD_LL).
    drop(host);
    let _ = worker.join();
    Ok(())
}
