use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{mpsc, Mutex};
use std::time::Duration;

use tauri::{Manager, RunEvent, State, WindowEvent};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

#[cfg(windows)]
mod process_job;

struct BackendProcess {
    #[cfg(windows)]
    _job: Option<std::os::windows::io::OwnedHandle>,
    url: String,
    token: String,
    port: u16,
    child: Option<CommandChild>,
    exited: mpsc::Receiver<()>,
}

#[derive(Clone, serde::Serialize)]
struct BackendConnection {
    url: String,
    token: String,
}

struct BackendState(Mutex<Option<BackendProcess>>);

#[tauri::command]
fn get_backend_url(state: State<'_, BackendState>) -> String {
    let guard = state.0.lock().expect("backend state poisoned");
    guard
        .as_ref()
        .map(|b| b.url.clone())
        .unwrap_or_else(|| "http://127.0.0.1:8765".to_string())
}

#[tauri::command]
fn get_backend_connection(state: State<'_, BackendState>) -> BackendConnection {
    let guard = state.0.lock().expect("backend state poisoned");
    guard
        .as_ref()
        .map(|b| BackendConnection {
            url: b.url.clone(),
            token: b.token.clone(),
        })
        .unwrap_or_else(|| BackendConnection {
            url: "http://127.0.0.1:8765".to_string(),
            token: String::new(),
        })
}

#[cfg(windows)]
#[link(name = "bcrypt")]
extern "system" {
    fn BCryptGenRandom(
        h_algorithm: *mut std::ffi::c_void,
        pb_buffer: *mut u8,
        cb_buffer: u32,
        dw_flags: u32,
    ) -> i32;
}

fn generate_session_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    #[cfg(windows)]
    {
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                bytes.as_mut_ptr(),
                bytes.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(format!("Could not generate session token (BCryptGenRandom {status:#x})"));
        }
    }
    #[cfg(not(windows))]
    {
        use std::io::Read;
        let mut urandom = std::fs::File::open("/dev/urandom")
            .map_err(|err| format!("Could not open /dev/urandom: {err}"))?;
        urandom
            .read_exact(&mut bytes)
            .map_err(|err| format!("Could not read random bytes: {err}"))?;
    }
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn find_free_port() -> std::io::Result<u16> {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
}

fn locate_dev_workspace() -> Option<(PathBuf, PathBuf)> {
    let mut seeds = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        seeds.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            seeds.push(parent.to_path_buf());
        }
    }

    for seed in seeds {
        let mut cur: Option<&std::path::Path> = Some(seed.as_path());
        while let Some(dir) = cur {
            let main_py = dir.join("backend").join("main.py");
            let win_py = dir
                .join("backend")
                .join(".venv")
                .join("Scripts")
                .join("python.exe");
            let unix_py = dir.join("backend").join(".venv").join("bin").join("python");
            if main_py.exists() {
                if win_py.exists() {
                    return Some((dir.to_path_buf(), win_py));
                }
                if unix_py.exists() {
                    return Some((dir.to_path_buf(), unix_py));
                }
            }
            cur = dir.parent();
        }
    }
    None
}

fn spawn_backend(app: &tauri::AppHandle) -> Result<BackendProcess, String> {
    if let Ok(override_url) = std::env::var("GALLERY_DEV_BACKEND_URL") {
        let trimmed = override_url.trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            let port = trimmed
                .rsplit(':')
                .next()
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(8765);
            let token = std::env::var("LUMINA_SESSION_TOKEN").unwrap_or_default();
            return Ok(BackendProcess {
                url: trimmed,
                token,
                port,
                #[cfg(windows)]
                _job: None,
                child: None,
                exited: mpsc::channel().1,
            });
        }
    }

    let port = find_free_port().map_err(|err| format!("Could not reserve a local port: {err}"))?;
    let token = generate_session_token()?;
    let url = format!("http://127.0.0.1:{port}");
    let parent_pid = std::process::id().to_string();
    let port_str = port.to_string();

    let workspace = if cfg!(feature = "workspace-gallery") {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let root = exe.parent().ok_or("Cannot locate Lumina's folder")?.to_owned();
        let python = root.join("backend/.venv/Scripts/python.exe");
        if !python.is_file() || !root.join("backend/main.py").is_file() {
            return Err("Extract the full Lumina folder and run Setup.cmd first.".to_owned());
        }
        Some((root, python))
    } else {
        cfg!(debug_assertions).then(locate_dev_workspace).flatten()
    };
    let (mut rx, child) = if let Some((repo_root, venv_python)) = workspace {
        let data_dir = std::env::var_os("GALLERY_DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| repo_root.join(if cfg!(feature = "workspace-gallery") {
                "data/desktop"
            } else {
                "data"
            }));
        let mut command = app.shell()
            .command(venv_python.to_string_lossy().as_ref())
            .current_dir(&repo_root);
        if cfg!(feature = "workspace-gallery") {
            command = command
                .env("GALLERY_MODELS_DIR", repo_root.join("data/models"))
                .env("GALLERY_GROUPING_WEIGHTS", repo_root.join("data/grouping/weights"));
        }
        command
            .env("HF_HUB_OFFLINE", "1")
            .env("NO_ALBUMENTATIONS_UPDATE", "1")
            .env("LUMINA_SESSION_TOKEN", &token)
            .args([
                "-m",
                "backend.main",
                "--host",
                "127.0.0.1",
                "--port",
                &port_str,
                "--data-dir",
                data_dir.to_string_lossy().as_ref(),
                "--parent-pid",
                &parent_pid,
            ])
            .spawn()
            .map_err(|e| format!("Failed to spawn Python backend from .venv: {e}"))?
    } else {
        let models = app.path().resource_dir().map_err(|e| e.to_string())?.join("models");
        app.shell()
            .sidecar("gallery-backend")
            .map_err(|e| format!("Failed to prepare gallery-backend sidecar: {e}"))?
            .env("GALLERY_MODELS_DIR", &models)
            .env("GALLERY_GROUPING_WEIGHTS", models.join("grouping/weights"))
            .env("LUMINA_SESSION_TOKEN", &token)
            .env("HF_HUB_OFFLINE", "1")
            .env("NO_ALBUMENTATIONS_UPDATE", "1")
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port_str,
                "--parent-pid",
                &parent_pid,
            ])
            .spawn()
            .map_err(|e| format!("Failed to spawn gallery-backend sidecar: {e}"))?
    };

    #[cfg(windows)]
    let job = process_job::attach(child.pid())
        .map_err(|error| format!("Could not supervise the backend process tree: {error}"));
    #[cfg(windows)]
    let job = match job {
        Ok(job) => job,
        Err(error) => {
            let _ = child.kill();
            return Err(error);
        }
    };
    let (terminated, exited) = mpsc::channel();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(line) => {
                    let text = String::from_utf8_lossy(&line);
                    if !text.trim().is_empty() {
                        println!("[backend] {}", text.trim_end());
                        let _ = std::io::stdout().flush();
                    }
                }
                CommandEvent::Stderr(line) => {
                    let text = String::from_utf8_lossy(&line);
                    if !text.trim().is_empty() {
                        eprintln!("[backend] {}", text.trim_end());
                    }
                }
                CommandEvent::Terminated(payload) => {
                    let _ = terminated.send(());
                    println!(
                        "[backend] exited (code={:?}, signal={:?})",
                        payload.code, payload.signal
                    );
                    let _ = std::io::stdout().flush();
                    break;
                }
                _ => {}
            }
        }
    });

    Ok(BackendProcess {
        url,
        token,
        port,
        #[cfg(windows)]
        _job: Some(job),
        child: Some(child),
        exited,
    })
}

fn send_http_shutdown(port: u16, token: &str) -> std::io::Result<()> {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(350))?;
    stream.set_write_timeout(Some(Duration::from_millis(350)))?;
    let auth_header = if token.is_empty() {
        String::new()
    } else {
        format!("X-Lumina-Token: {token}\r\n")
    };
    write!(
        stream,
        "POST /api/shutdown HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth_header}Content-Length: 0\r\nConnection: close\r\n\r\n"
    )
}

fn shutdown_backend(app: &tauri::AppHandle) {
    let maybe_proc = {
        let state = app.state::<BackendState>();
        let mut guard = state.0.lock().expect("backend state poisoned");
        guard.take()
    };

    if let Some(mut proc) = maybe_proc {
        if let Some(child) = proc.child.take() {
            if !matches!(proc.exited.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                return;
            }
            if send_http_shutdown(proc.port, &proc.token).is_ok()
                && proc.exited.recv_timeout(Duration::from_secs(8)).is_ok()
            {
                return;
            }
            // End the complete tree before the shell plugin waits on the launcher.
            #[cfg(windows)]
            drop(proc._job.take());
            let _ = child.kill();
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .manage(BackendState(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![get_backend_url, get_backend_connection])
        .setup(|app| {
            let proc = spawn_backend(app.handle())?;
            let state = app.state::<BackendState>();
            let mut guard = state.0.lock().expect("backend state poisoned");
            *guard = Some(proc);
            Ok(())
        })
        .on_window_event(|window, event| {
            if matches!(
                event,
                WindowEvent::CloseRequested { .. } | WindowEvent::Destroyed
            ) {
                shutdown_backend(window.app_handle());
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            shutdown_backend(app_handle);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::generate_session_token;

    #[test]
    fn generates_unique_256_bit_hex_tokens() {
        let t1 = generate_session_token().expect("token 1");
        let t2 = generate_session_token().expect("token 2");
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1, t2);
    }
}
