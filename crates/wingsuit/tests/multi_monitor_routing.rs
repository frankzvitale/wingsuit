//! Black-box Track 1 end-to-end integration tests:
//! Hyprland + Niri UNIX IPC -> `CompositorSnapshot` -> `OutputPool` -> `SpeculativeScreenCapture`
//! -> `DaemonServer` routing, `GeminiDecisionMonitor` fallback, `DryRun`/`Guide` isolation,
//! `restore_token` permissions/validation, and `bind_output_ids` stream correlation.

use std::fs;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::os::unix::fs::{PermissionsExt as _, symlink};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, watch};
use wingsuit::cli::route_output_pool_turn;
use wingsuit::daemon::{ControlRequest, DaemonServer, DryRunNoopActuator, send_control_request};
use wingsuit::desktop::compositor_ipc::route_instruction_to_monitor;
use wingsuit::desktop::hyprland_ipc::{
    parse_hyprland_active_workspace, parse_hyprland_clients, parse_hyprland_monitors,
};
use wingsuit::desktop::restore_token::{load_restore_token, save_restore_token};
use wingsuit::desktop::{
    CompositorSnapshot, OutputBinding, OutputCaptureOverlay, OutputPool, bind_output_ids,
    query_hyprland_snapshot, query_niri_snapshot,
};
use wingsuit::inference::{DecisionConfig, GeminiDecisionMonitor, SecretKey};
use wingsuit::voice::{DEFAULT_SPECULATIVE_FRAME_TTL, SpeculativeScreenCapture, SpeechSignal};
use wingsuit_core::{
    Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend, InputActuator, MonitorGeometry,
    OutputId, OutputTransform, OverlaySurface, PortError, ProposedStep, ProviderSafetyHint,
    SafetyGate, ScreenCapture, Session, TurnRequest, TurnResponse, ViewportPoint,
};

type RenderedLog = Arc<Mutex<Vec<(&'static str, Vec<Annotation>)>>>;

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(label: &str) -> Result<Self, std::io::Error> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "wingsuit-m3-t1-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn child(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct TaggedCapture {
    tag: &'static str,
    width: u32,
    height: u32,
    calls: Arc<Mutex<Vec<&'static str>>>,
}

impl ScreenCapture for TaggedCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        self.calls
            .lock()
            .map_err(|_| PortError::new("fake", "capture calls lock poisoned"))?
            .push(self.tag);
        Ok(Frame {
            width: self.width,
            height: self.height,
            timestamp_ms: 100,
            encoded_bytes: self.tag.as_bytes().to_vec(),
            mime_type: "image/jpeg".into(),
            cursor: None,
            damage: vec![],
        })
    }
}

#[derive(Default)]
struct TaggedActuator {
    tag: &'static str,
    actions: Arc<Mutex<Vec<(&'static str, DesktopAction)>>>,
}

impl InputActuator for TaggedActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        self.actions
            .lock()
            .map_err(|_| PortError::new("fake", "actuator lock poisoned"))?
            .push((self.tag, action.clone()));
        Ok(())
    }
}

#[derive(Default)]
struct RecordingOverlay {
    tag: &'static str,
    events: Arc<Mutex<Vec<(&'static str, &'static str)>>>,
    last_rendered: RenderedLog,
}

impl OverlaySurface for RecordingOverlay {
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        self.events
            .lock()
            .map_err(|_| PortError::new("fake", "overlay events lock poisoned"))?
            .push((self.tag, "render"));
        self.last_rendered
            .lock()
            .map_err(|_| PortError::new("fake", "overlay rendered lock poisoned"))?
            .push((self.tag, annotations.to_vec()));
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        self.events
            .lock()
            .map_err(|_| PortError::new("fake", "overlay events lock poisoned"))?
            .push((self.tag, "clear"));
        Ok(())
    }
}

struct RecordingInference {
    seen_frames: Arc<Mutex<Vec<Vec<u8>>>>,
    banner: &'static str,
}

impl InferenceBackend for RecordingInference {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        self.seen_frames
            .lock()
            .map_err(|_| PortError::new("fake", "seen frames lock poisoned"))?
            .push(request.frame.encoded_bytes.clone());
        Ok(TurnResponse {
            steps: vec![ProposedStep {
                call_id: Some("call_route_1".into()),
                tool_name: Some("click_at".into()),
                action: DesktopAction::Click {
                    at: ViewportPoint::CENTER,
                    button: wingsuit_core::MouseButton::Left,
                },
                intent: "Click target".into(),
                provider_safety: ProviderSafetyHint::Regular,
            }],
            annotations: vec![Annotation::TextBanner {
                text: self.banner.into(),
            }],
            message: None,
        })
    }
}

#[derive(Default)]
struct PoolLog {
    captures: Arc<Mutex<Vec<&'static str>>>,
    acts: Arc<Mutex<Vec<(&'static str, DesktopAction)>>>,
    overlays: Arc<Mutex<Vec<(&'static str, &'static str)>>>,
    rendered: RenderedLog,
    seen_frames: Arc<Mutex<Vec<Vec<u8>>>>,
}

fn make_output_id(name: &str) -> Result<OutputId, PortError> {
    OutputId::new(name).ok_or_else(|| PortError::new("test", format!("invalid output id: {name}")))
}

fn three_monitor_geometries() -> Result<[MonitorGeometry; 3], PortError> {
    Ok([
        MonitorGeometry {
            id: make_output_id("DP-1")?,
            logical_x: 0,
            logical_y: 0,
            logical_width: 1920,
            logical_height: 1080,
            physical_width: 1920,
            physical_height: 1080,
            scale_milli: 1000,
            transform: OutputTransform::Normal,
        },
        MonitorGeometry {
            id: make_output_id("DP-2")?,
            logical_x: 1920,
            logical_y: 0,
            logical_width: 3072,
            logical_height: 1728,
            physical_width: 3840,
            physical_height: 2160,
            scale_milli: 1250,
            transform: OutputTransform::Normal,
        },
        MonitorGeometry {
            id: make_output_id("HDMI-A-1")?,
            logical_x: 4992,
            logical_y: 0,
            logical_width: 1080,
            logical_height: 1920,
            physical_width: 1920,
            physical_height: 1080,
            scale_milli: 1000,
            transform: OutputTransform::Rotate90,
        },
    ])
}

fn make_binding(
    geom: MonitorGeometry,
    tag: &'static str,
    log: &PoolLog,
) -> OutputBinding<TaggedCapture, TaggedActuator, RecordingOverlay> {
    OutputBinding {
        id: geom.id.clone(),
        capture: TaggedCapture {
            tag,
            width: geom.logical_width,
            height: geom.logical_height,
            calls: Arc::clone(&log.captures),
        },
        actuator: TaggedActuator {
            tag,
            actions: Arc::clone(&log.acts),
        },
        overlay: RecordingOverlay {
            tag,
            events: Arc::clone(&log.overlays),
            last_rendered: Arc::clone(&log.rendered),
        },
        geometry: Some(geom),
    }
}

fn make_three_monitor_pool(
    log: &PoolLog,
) -> Result<OutputPool<TaggedCapture, TaggedActuator, RecordingOverlay>, PortError> {
    let [dp1, dp2, hdmi] = three_monitor_geometries()?;
    Ok(OutputPool::new(vec![
        make_binding(dp1, "DP-1", log),
        make_binding(dp2, "DP-2", log),
        make_binding(hdmi, "HDMI-A-1", log),
    ]))
}

fn make_shared_dry_run_pool(
    log: &PoolLog,
    switches: Arc<Mutex<Vec<Option<String>>>>,
) -> Result<OutputPool<TaggedCapture, DryRunNoopActuator, RecordingOverlay>, PortError> {
    let [dp1, dp2, hdmi] = three_monitor_geometries()?;
    let entries = [(dp1, "DP-1"), (dp2, "DP-2"), (hdmi, "HDMI-A-1")]
        .into_iter()
        .map(|(geom, tag)| OutputCaptureOverlay {
            id: geom.id.clone(),
            capture: TaggedCapture {
                tag,
                width: geom.logical_width,
                height: geom.logical_height,
                calls: Arc::clone(&log.captures),
            },
            overlay: RecordingOverlay {
                tag,
                events: Arc::clone(&log.overlays),
                last_rendered: Arc::clone(&log.rendered),
            },
            geometry: Some(geom),
        })
        .collect();

    Ok(
        OutputPool::with_shared_actuator(entries, DryRunNoopActuator).with_actuator_switch_hook(
            move |_actuator, geom| {
                if let Ok(mut guard) = switches.lock() {
                    guard.push(geom.map(|g| g.id.as_str().to_owned()));
                }
            },
        ),
    )
}

const HYPR_MONITORS_JSON: &str = r#"[
    {"id": 0, "name": "DP-1", "width": 1920, "height": 1080, "x": 0, "y": 0, "activeWorkspace": {"id": 1}, "scale": 1.0, "transform": 0, "focused": false},
    {"id": 1, "name": "DP-2", "width": 3840, "height": 2160, "x": 1920, "y": 0, "activeWorkspace": {"id": 2}, "scale": 1.25, "transform": 0, "focused": true},
    {"id": 2, "name": "HDMI-A-1", "width": 1920, "height": 1080, "x": 4992, "y": 0, "activeWorkspace": {"id": 3}, "scale": 1.0, "transform": 1, "focused": false}
]"#;

const HYPR_WORKSPACES_JSON: &str = r#"[
    {"id": 1, "monitor": "DP-1", "monitorID": 0},
    {"id": 2, "monitor": "DP-2", "monitorID": 1},
    {"id": 3, "monitor": "HDMI-A-1", "monitorID": 2}
]"#;

const HYPR_CLIENTS_JSON: &str = r#"[
    {"address": "0x101", "mapped": true, "workspace": {"id": 1}, "class": "firefox", "title": "Docs", "focusHistoryID": 2},
    {"address": "0x102", "mapped": true, "workspace": {"id": 2}, "class": "Alacritty", "title": "Shell", "focusHistoryID": 0},
    {"address": "0x103", "mapped": true, "workspace": {"id": 3}, "class": "Slack", "title": "Slack - Team", "focusHistoryID": 1}
]"#;

const HYPR_ACTIVE_WS_JSON: &str = r#"{"id": 2, "monitor": "DP-2", "monitorID": 1}"#;

fn spawn_mock_hyprland_ipc(
    sock_path: &Path,
    queries: usize,
) -> Result<thread::JoinHandle<Result<(), String>>, std::io::Error> {
    let listener = UnixListener::bind(sock_path)?;
    Ok(thread::spawn(move || {
        for _ in 0..(queries * 4) {
            let (mut stream, _) = listener.accept().map_err(|e| e.to_string())?;
            let mut req = String::new();
            stream.read_to_string(&mut req).map_err(|e| e.to_string())?;
            let reply = match req.trim() {
                "j/monitors" => HYPR_MONITORS_JSON,
                "j/workspaces" => HYPR_WORKSPACES_JSON,
                "j/clients" => HYPR_CLIENTS_JSON,
                "j/activeworkspace" => HYPR_ACTIVE_WS_JSON,
                other => return Err(format!("unexpected hyprland IPC query: {other}")),
            };
            stream
                .write_all(reply.as_bytes())
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }))
}

const NIRI_OUTPUTS_JSON: &str = r#"{"Ok":{"Outputs":{"DP-1":{"name":"DP-1","modes":[{"width":1920,"height":1080}],"current_mode":0,"logical":{"x":0,"y":0,"width":1920,"height":1080,"scale":1.0,"transform":"Normal"}},"DP-2":{"name":"DP-2","modes":[{"width":3840,"height":2160}],"current_mode":0,"logical":{"x":1920,"y":0,"width":3072,"height":1728,"scale":1.25,"transform":"Normal"}},"HDMI-A-1":{"name":"HDMI-A-1","modes":[{"width":1920,"height":1080}],"current_mode":0,"logical":{"x":4992,"y":0,"width":1080,"height":1920,"scale":1.0,"transform":"90"}}}}}"#;

const NIRI_WORKSPACES_JSON: &str = r#"{"Ok":{"Workspaces":[{"id":1,"output":"DP-1","is_active":true,"is_focused":false},{"id":2,"output":"DP-2","is_active":true,"is_focused":true},{"id":3,"output":"HDMI-A-1","is_active":true,"is_focused":false}]}}"#;

const NIRI_WINDOWS_JSON: &str = r#"{"Ok":{"Windows":[{"id":11,"title":"Firefox","app_id":"org.mozilla.firefox","workspace_id":1,"is_focused":false},{"id":12,"title":"Editor","app_id":"Alacritty","workspace_id":2,"is_focused":true}]}}"#;

const NIRI_FOCUSED_OUTPUT_JSON: &str = r#"{"Ok":{"FocusedOutput":{"name":"DP-2"}}}"#;

fn spawn_mock_niri_ipc(
    sock_path: &Path,
    queries: usize,
) -> Result<thread::JoinHandle<Result<(), String>>, std::io::Error> {
    let listener = UnixListener::bind(sock_path)?;
    Ok(thread::spawn(move || {
        for _ in 0..(queries * 4) {
            let (mut stream, _) = listener.accept().map_err(|e| e.to_string())?;
            let mut req = String::new();
            BufReader::new(&stream)
                .read_line(&mut req)
                .map_err(|e| e.to_string())?;
            let reply = match req.trim() {
                "\"Outputs\"" => NIRI_OUTPUTS_JSON,
                "\"Workspaces\"" => NIRI_WORKSPACES_JSON,
                "\"Windows\"" => NIRI_WINDOWS_JSON,
                "\"FocusedOutput\"" => NIRI_FOCUSED_OUTPUT_JSON,
                other => return Err(format!("unexpected niri IPC query: {other}")),
            };
            writeln!(stream, "{reply}").map_err(|e| e.to_string())?;
        }
        Ok(())
    }))
}

async fn read_http_request(stream: &mut TcpStream) -> String {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0_u8; 2048];
    let mut expected_total: Option<usize> = None;
    loop {
        let n = stream.read(&mut buf).await.unwrap_or(0);
        if n == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..n) {
            raw.extend_from_slice(chunk);
        }
        if expected_total.is_none() {
            expected_total = parse_http_total_len(&raw);
        }
        if expected_total.is_some_and(|total| raw.len() >= total) {
            break;
        }
    }
    String::from_utf8_lossy(&raw).into_owned()
}

fn parse_http_total_len(raw: &[u8]) -> Option<usize> {
    let text = String::from_utf8_lossy(raw);
    let header_end = text.find("\r\n\r\n")?;
    let header_slice = text.get(..header_end)?;
    let content_len = header_slice
        .lines()
        .find_map(|line| {
            let (name, val) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| val.trim().parse::<usize>().ok())?
        })
        .unwrap_or(0);
    Some(header_end + 4 + content_len)
}

struct MockDecisionServer {
    base_url: String,
    hits: Arc<AtomicUsize>,
    requests: Arc<Mutex<Vec<String>>>,
    handle: tokio::task::JoinHandle<()>,
}

async fn spawn_mock_decision_server(
    replies: Vec<(&'static str, &'static str)>,
) -> Result<MockDecisionServer, std::io::Error> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let hits = Arc::new(AtomicUsize::new(0));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let hits_srv = Arc::clone(&hits);
    let reqs_srv = Arc::clone(&requests);

    let handle = tokio::spawn(async move {
        for (status, body) in replies {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let req = read_http_request(&mut stream).await;
            if let Ok(mut guard) = reqs_srv.lock() {
                guard.push(req);
            }
            let resp = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });

    Ok(MockDecisionServer {
        base_url: format!("http://{addr}/v1beta"),
        hits,
        requests,
        handle,
    })
}

fn build_decision_monitor(
    base_url: &str,
    runtime: tokio::runtime::Handle,
) -> Result<GeminiDecisionMonitor, PortError> {
    let config = DecisionConfig {
        base_url: base_url.to_owned(),
        ..DecisionConfig::default()
    };
    let key = SecretKey::new("test-key")?;
    GeminiDecisionMonitor::new(config, key, runtime)
}

async fn send_instruct(sock: &Path, instruction: &str) -> Result<(), PortError> {
    let reply = send_control_request(
        sock,
        &ControlRequest::Instruct {
            instruction: instruction.into(),
        },
    )
    .await?;
    if !reply.ok {
        return Err(PortError::new("test", reply.message));
    }
    Ok(())
}

#[tokio::test]
async fn hyprland_unix_socket_routes_slack_explicit_and_directional_under_1ms_without_http() {
    let dir = TempTestDir::new("hyprland-routing").expect("temp dir");
    let hypr_sock = dir.child("hypr.sock");
    let daemon_sock = dir.child("daemon.sock");
    let hypr_srv = spawn_mock_hyprland_ipc(&hypr_sock, 3).expect("spawn hyprland");
    let decision_srv = spawn_mock_decision_server(Vec::new())
        .await
        .expect("spawn decision");
    let monitor = build_decision_monitor(&decision_srv.base_url, tokio::runtime::Handle::current())
        .expect("monitor");

    let log = PoolLog::default();
    let pool = make_three_monitor_pool(&log).expect("pool");
    let (pooled_capture, pooled_actuator, pooled_overlay, pool_ctrl) = pool.split();
    let speech = SpeechSignal::new();
    let mut capture = SpeculativeScreenCapture::new(
        pooled_capture,
        Arc::clone(&speech),
        pool_ctrl.damage_epoch(),
        DEFAULT_SPECULATIVE_FRAME_TTL,
    );
    // Speculatively prefetch DP-1 on speech onset; routing to HDMI-A-1 must invalidate it.
    speech.mark_speech_started();
    assert!(capture.maybe_prefetch_on_speech_onset().expect("prefetch"));

    let route_latencies = Arc::new(Mutex::new(Vec::new()));
    let hook_latencies = Arc::clone(&route_latencies);
    let hook_pool = pool_ctrl.clone();
    let hook_sock = hypr_sock.clone();
    let hook_rt = tokio::runtime::Handle::current();

    let mut daemon = DaemonServer::bind(
        daemon_sock.clone(),
        Session::new(ArmingMode::Armed, SafetyGate::standard()),
        capture,
        RecordingInference {
            seen_frames: Arc::clone(&log.seen_frames),
            banner: "hypr-routed",
        },
        pooled_actuator,
        pooled_overlay,
    )
    .expect("bind daemon")
    .with_before_instruction_hook(move |instr| {
        let snap = query_hyprland_snapshot(&hook_sock)?;
        let started = Instant::now();
        let _ = route_output_pool_turn(&hook_pool, Some(&snap), Some(&monitor), &hook_rt, instr)?;
        hook_latencies
            .lock()
            .map_err(|_| PortError::new("test", "latencies lock poisoned"))?
            .push(started.elapsed());
        Ok(())
    });

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    send_instruct(&daemon_sock, "reply to thread in Slack")
        .await
        .expect("slack turn");
    send_instruct(&daemon_sock, "highlight DP-2")
        .await
        .expect("explicit dp2 turn");
    send_instruct(&daemon_sock, "click left monitor")
        .await
        .expect("directional left turn");

    let _ = shutdown_tx.send(());
    daemon_task.await.expect("join daemon").expect("serve");
    hypr_srv.join().expect("join hyprland").expect("hyprland");
    decision_srv.handle.abort();

    assert_eq!(decision_srv.hits.load(Ordering::SeqCst), 0);
    for elapsed in route_latencies.lock().expect("latencies").iter() {
        assert!(
            *elapsed < Duration::from_millis(1),
            "expected local routing < 1 ms, got {elapsed:?}"
        );
    }
    assert_eq!(
        log.seen_frames.lock().expect("frames").as_slice(),
        &[b"HDMI-A-1".to_vec(), b"DP-2".to_vec(), b"DP-1".to_vec()]
    );
    let act_tags: Vec<_> = log
        .acts
        .lock()
        .expect("acts")
        .iter()
        .map(|(tag, _)| *tag)
        .collect();
    assert_eq!(act_tags, vec!["HDMI-A-1", "DP-2", "DP-1"]);
    let overlays = log.overlays.lock().expect("overlays");
    assert!(overlays.contains(&("DP-1", "clear")));
    assert!(overlays.contains(&("HDMI-A-1", "clear")));
    assert!(overlays.contains(&("DP-2", "clear")));
}

#[tokio::test]
async fn niri_unix_socket_routes_ambiguous_via_decision_monitor_and_falls_back_on_503() {
    let dir = TempTestDir::new("niri-decision").expect("temp dir");
    let niri_sock = dir.child("niri.sock");
    let daemon_sock = dir.child("daemon.sock");
    let niri_srv = spawn_mock_niri_ipc(&niri_sock, 2).expect("spawn niri");
    let decision_srv = spawn_mock_decision_server(vec![
        (
            "200 OK",
            r#"{"answers":{"target_monitor":{"type":"choice","choice":"HDMI-A-1"}}}"#,
        ),
        (
            "503 Service Unavailable",
            r#"{"error":{"message":"backend overloaded"}}"#,
        ),
    ])
    .await
    .expect("spawn decision");
    let monitor = build_decision_monitor(&decision_srv.base_url, tokio::runtime::Handle::current())
        .expect("monitor");

    let log = PoolLog::default();
    let pool = make_three_monitor_pool(&log).expect("pool");
    let (pooled_capture, pooled_actuator, pooled_overlay, pool_ctrl) = pool.split();
    let speech = SpeechSignal::new();
    let mut capture = SpeculativeScreenCapture::new(
        pooled_capture,
        Arc::clone(&speech),
        pool_ctrl.damage_epoch(),
        DEFAULT_SPECULATIVE_FRAME_TTL,
    );
    // Prefetch DP-1 before speech ends; visual selection switches to HDMI-A-1 and invalidates DP-1.
    speech.mark_speech_started();
    assert!(capture.maybe_prefetch_on_speech_onset().expect("prefetch"));

    let hook_pool = pool_ctrl.clone();
    let hook_sock = niri_sock.clone();
    let hook_rt = tokio::runtime::Handle::current();

    let mut daemon = DaemonServer::bind(
        daemon_sock.clone(),
        Session::new(ArmingMode::Armed, SafetyGate::standard()),
        capture,
        RecordingInference {
            seen_frames: Arc::clone(&log.seen_frames),
            banner: "niri-routed",
        },
        pooled_actuator,
        pooled_overlay,
    )
    .expect("bind daemon")
    .with_before_instruction_hook(move |instr| {
        let snap: CompositorSnapshot = query_niri_snapshot(&hook_sock)?.into();
        let _ = route_output_pool_turn(&hook_pool, Some(&snap), Some(&monitor), &hook_rt, instr)?;
        Ok(())
    });

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    // Turn 1: ambiguous instruction -> Decision API chooses HDMI-A-1 and updates overlay on HDMI-A-1.
    send_instruct(&daemon_sock, "click the submit button")
        .await
        .expect("decision turn");
    // Turn 2: ambiguous instruction + HTTP 503 -> falls back cleanly to Niri focused_output (DP-2).
    send_instruct(&daemon_sock, "open the preferences pane")
        .await
        .expect("503 fallback turn");

    let _ = shutdown_tx.send(());
    daemon_task.await.expect("join daemon").expect("serve");
    niri_srv.join().expect("join niri").expect("niri");
    let _ = decision_srv.handle.await;

    assert_eq!(decision_srv.hits.load(Ordering::SeqCst), 2);
    let reqs = decision_srv.requests.lock().expect("reqs");
    let first_http_req = reqs.first().expect("first HTTP request");
    assert!(first_http_req.contains("DP-1"));
    assert!(first_http_req.contains("DP-2"));
    assert!(first_http_req.contains("HDMI-A-1"));
    assert!(first_http_req.contains("choice"));

    assert_eq!(
        log.seen_frames.lock().expect("frames").as_slice(),
        &[b"HDMI-A-1".to_vec(), b"DP-2".to_vec()]
    );
    let act_tags: Vec<_> = log
        .acts
        .lock()
        .expect("acts")
        .iter()
        .map(|(tag, _)| *tag)
        .collect();
    assert_eq!(act_tags, vec!["HDMI-A-1", "DP-2"]);
    let overlays = log.overlays.lock().expect("overlays");
    assert!(overlays.contains(&("DP-1", "clear")));
    assert!(overlays.contains(&("HDMI-A-1", "render")));
    assert!(overlays.contains(&("HDMI-A-1", "clear")));
    assert!(overlays.contains(&("DP-2", "render")));
}

async fn run_isolated_mode_check(
    arming: ArmingMode,
    expected_mode: &str,
    label: &str,
) -> Result<(), PortError> {
    let dir = TempTestDir::new(label).map_err(|e| PortError::new("test", e.to_string()))?;
    let daemon_sock = dir.child("daemon.sock");
    let log = PoolLog::default();
    let switches = Arc::new(Mutex::new(Vec::new()));
    let pool = make_shared_dry_run_pool(&log, Arc::clone(&switches))?;
    let (pooled_capture, pooled_actuator, pooled_overlay, pool_ctrl) = pool.split();
    let snap = CompositorSnapshot {
        outputs: three_monitor_geometries()?.into(),
        workspaces: vec![],
        windows: vec![],
        focused_output: OutputId::new("DP-1"),
    };
    let rt = tokio::runtime::Handle::current();
    let mut daemon = DaemonServer::bind(
        daemon_sock.clone(),
        Session::new(arming, SafetyGate::standard()),
        pooled_capture,
        RecordingInference {
            seen_frames: Arc::clone(&log.seen_frames),
            banner: "isolated",
        },
        pooled_actuator,
        pooled_overlay,
    )?
    .with_before_instruction_hook(move |instr| {
        let _ = route_output_pool_turn(&pool_ctrl, Some(&snap), None, &rt, instr)?;
        Ok(())
    });

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let reply = send_control_request(
        &daemon_sock,
        &ControlRequest::Instruct {
            instruction: "click on HDMI-A-1".into(),
        },
    )
    .await?;
    assert!(reply.ok);
    assert_eq!(reply.arming_mode, expected_mode);

    let _ = shutdown_tx.send(());
    daemon_task
        .await
        .map_err(|e| PortError::new("test", e.to_string()))??;

    let recorded_switches = switches
        .lock()
        .map_err(|_| PortError::new("test", "switches lock poisoned"))?;
    assert_eq!(
        recorded_switches.as_slice(),
        &[Some("DP-1".into()), Some("HDMI-A-1".into())]
    );
    assert_eq!(
        log.seen_frames
            .lock()
            .map_err(|_| PortError::new("test", "frames lock poisoned"))?
            .as_slice(),
        &[b"HDMI-A-1".to_vec()]
    );
    assert!(
        log.overlays
            .lock()
            .map_err(|_| PortError::new("test", "overlays lock poisoned"))?
            .contains(&("HDMI-A-1", "render"))
    );
    Ok(())
}

#[tokio::test]
async fn dry_run_and_guide_modes_isolate_shared_noop_actuator_across_monitor_switches() {
    run_isolated_mode_check(ArmingMode::DryRun, "DryRun", "dry-run-pool")
        .await
        .expect("dry-run isolation");
    run_isolated_mode_check(ArmingMode::Guide, "Guide", "guide-pool")
        .await
        .expect("guide isolation");
}

#[expect(
    clippy::disallowed_methods,
    reason = "test fixture writes synthetic malformed token bytes into temp dir"
)]
fn write_malformed_token_fixture(path: &Path, raw: &str) -> Result<(), std::io::Error> {
    fs::write(path, raw)
}

#[test]
fn restore_token_roundtrip_enforces_0600_permissions() {
    let dir = TempTestDir::new("restore-token").expect("temp dir");
    let token_path = dir
        .child("state")
        .join("wingsuit")
        .join("screencast_restore_token");
    assert_eq!(load_restore_token(&token_path), None);

    let token = "00000000-0000-0000-0000-000000000002";
    save_restore_token(&token_path, token).expect("save token");
    assert_eq!(load_restore_token(&token_path).as_deref(), Some(token));

    let file_mode = fs::metadata(&token_path)
        .expect("file meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(file_mode, 0o600);

    let dir_mode = fs::metadata(token_path.parent().expect("parent"))
        .expect("dir meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(dir_mode, 0o700);
}

#[test]
fn restore_token_rejects_malformed_and_oversized_tokens_without_leaking() {
    let dir = TempTestDir::new("restore-token-malformed").expect("temp dir");
    let token_path = dir.child("screencast_restore_token");
    let valid_token = "00000000-0000-0000-0000-000000000002";
    save_restore_token(&token_path, valid_token).expect("save valid");

    let secret_bad = "secret-token-part1\nsecret-token-part2";
    let err = save_restore_token(&token_path, secret_bad).expect_err("reject multiline token");
    assert!(!err.to_string().contains("secret-token"));
    assert_eq!(
        load_restore_token(&token_path).as_deref(),
        Some(valid_token)
    );

    let oversized = "z".repeat(257);
    for malformed in ["", "bad\nline", "bad\rcr", "bad\ttab", "\x00", &oversized] {
        write_malformed_token_fixture(&token_path, malformed).expect("write malformed fixture");
        assert_eq!(load_restore_token(&token_path), None);
    }
}

#[test]
fn bind_output_ids_correlates_rotated_and_scaled_monitors_with_synthetic_fallback() {
    let monitors = three_monitor_geometries().expect("monitors");
    let streams = vec![
        // Rotated 90° monitor: portal reports logical 1080x1920 at x=4992.
        (Some((4992, 0)), Some((1080, 1920))),
        // Fractional 1.25x scaled 4K monitor: portal reports logical 3072x1728 with no position.
        (None, Some((3072, 1728))),
        // Duplicate 1080x1920 size-only stream cannot re-bind HDMI-A-1 -> synthetic fallback.
        (None, Some((1080, 1920))),
        // Exact DP-1 match by position + size.
        (Some((0, 0)), Some((1920, 1080))),
    ];
    let bound = bind_output_ids(&monitors, &streams);
    let names: Vec<_> = bound.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(names, vec!["HDMI-A-1", "DP-2", "output-2", "DP-1"]);
    assert_eq!(
        bound
            .first()
            .and_then(|(_, g)| g.as_ref())
            .map(|g| g.transform),
        Some(OutputTransform::Rotate90)
    );
    assert_eq!(
        bound
            .get(1)
            .and_then(|(_, g)| g.as_ref())
            .map(|g| g.scale_milli),
        Some(1250)
    );
    assert!(bound.get(2).is_some_and(|(_, g)| g.is_none()));

    let fallback_only = bind_output_ids(&[], &[(None, None), (Some((0, 0)), Some((1920, 1080)))]);
    let fallback_names: Vec<_> = fallback_only.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(fallback_names, vec!["output-0", "output-1"]);
}

struct FailingCapture;

impl ScreenCapture for FailingCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        Err(PortError::new("capture", "stream stalled or closed"))
    }
}

enum ProbeCapture {
    Ok(TaggedCapture),
    Fail(FailingCapture),
}

impl ScreenCapture for ProbeCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        match self {
            Self::Ok(c) => c.next_frame(),
            Self::Fail(f) => f.next_frame(),
        }
    }
}

#[test]
fn hyprland_transforms_and_scales_edge_cases() {
    let monitors_json = r#"[
        {"id": 0, "name": "DP-1", "width": 2560, "height": 1440, "x": -2560, "y": 0, "scale": 1.333, "transform": -1, "focused": false},
        {"id": 1, "name": "DP-2", "width": 1920, "height": 1080, "x": 0, "y": 0, "scale": 0.0, "transform": 99, "focused": false}
    ]"#;
    let monitors = parse_hyprland_monitors(monitors_json).expect("edge monitors");
    assert_eq!(monitors[0].transform, OutputTransform::Normal);
    assert_eq!(monitors[0].scale_milli, 1333);
    assert_eq!(
        (monitors[0].logical_width, monitors[0].logical_height),
        (1920, 1080)
    );
    assert_eq!(monitors[1].transform, OutputTransform::Normal);
    assert_eq!(monitors[1].scale_milli, 1000);
    assert_eq!(
        (monitors[1].logical_width, monitors[1].logical_height),
        (1920, 1080)
    );
}

#[test]
fn hyprland_scratchpad_and_unlisted_activeworkspace() {
    assert_eq!(
        parse_hyprland_active_workspace(
            r#"{"id": -99, "name": "special:scratchpad", "monitor": "DP-1"}"#
        )
        .expect("special ws"),
        None
    );
    let unlisted = parse_hyprland_active_workspace(r#"{"id": 4, "monitor": "DP-99"}"#)
        .expect("unlisted ws")
        .expect("some");
    assert_eq!(
        unlisted.output.as_ref().map(OutputId::as_str),
        Some("DP-99")
    );
}

#[test]
fn hyprland_clients_initial_class_title_redaction_and_partial_eof() {
    let clients = parse_hyprland_clients(
        r#"[
            {"address": "0x1", "mapped": true, "workspace": {"id": 1}, "class": "", "initialClass": "zen", "title": "Secret Doc"},
            {"address": "0x2", "mapped": true, "workspace": {"id": 2}, "class": "kitty", "initialClass": "xterm", "title": "Bank"}
        ]"#,
    )
    .expect("clients");
    assert_eq!(clients[0].app_id.as_deref(), Some("zen"));
    assert_eq!(clients[1].app_id.as_deref(), Some("kitty"));
    assert!(!format!("{:?}", clients[0]).contains("Secret Doc"));
    assert!(format!("{:?}", clients[0]).contains("<redacted>"));

    let dir = TempTestDir::new("hypr-eof").expect("dir");
    let eof_sock = dir.child("eof.sock");
    let eof_listener = UnixListener::bind(&eof_sock).expect("bind eof");
    let eof_srv = thread::spawn(move || {
        let (mut s, _) = eof_listener.accept().expect("accept");
        let mut req = String::new();
        let _ = s.read_to_string(&mut req);
        let _ = s.write_all(b"[{\"id\":0");
    });
    assert!(query_hyprland_snapshot(&eof_sock).is_err());
    eof_srv.join().expect("join eof");
}

#[test]
fn hyprland_slow_socket_times_out_cleanly() {
    let dir = TempTestDir::new("hypr-slow").expect("dir");
    let slow_sock = dir.child("slow.sock");
    let slow_listener = UnixListener::bind(&slow_sock).expect("bind slow");
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let srv = thread::spawn(move || {
        let (_s, _) = slow_listener.accept().expect("accept");
        let _ = done_rx.recv();
    });
    let started = Instant::now();
    let res = query_hyprland_snapshot(&slow_sock);
    let elapsed = started.elapsed();
    let _ = done_tx.send(());
    srv.join().expect("join slow");
    assert!(res.is_err());
    assert!(
        elapsed < Duration::from_secs(2),
        "timeout took too long: {elapsed:?}"
    );
}

#[test]
fn route_instruction_distinguishes_prefix_output_names_dp1_vs_dp10() {
    let mut dp1 = three_monitor_geometries().expect("geoms")[0].clone();
    dp1.id = make_output_id("DP-1").expect("dp1");
    let mut dp10 = dp1.clone();
    dp10.id = make_output_id("DP-10").expect("dp10");
    dp10.logical_x = 1920;

    let snap = CompositorSnapshot {
        outputs: vec![dp1, dp10],
        workspaces: vec![],
        windows: vec![],
        focused_output: Some(make_output_id("DP-1").expect("dp1")),
    };

    let target_10 = route_instruction_to_monitor(&snap, "click on DP-10").expect("dp10");
    assert_eq!(target_10.output.as_str(), "DP-10");
    let target_1 = route_instruction_to_monitor(&snap, "click on DP-1.").expect("dp1");
    assert_eq!(target_1.output.as_str(), "DP-1");
    let target_both =
        route_instruction_to_monitor(&snap, "move window from DP-1 to DP-10").expect("dp10");
    assert_eq!(target_both.output.as_str(), "DP-10");
}

#[test]
fn output_pool_concurrent_switches_and_empty_pool_edge_cases() {
    let empty: OutputPool<TaggedCapture, TaggedActuator, RecordingOverlay> =
        OutputPool::new(vec![]);
    assert!(empty.is_empty());
    assert_eq!(empty.active_output(), None);
    assert!(
        empty
            .select_active(&make_output_id("DP-1").expect("dp1"))
            .is_err()
    );
    assert!(empty.capture_thumbnails().is_err());

    let log = PoolLog::default();
    let pool = make_three_monitor_pool(&log).expect("pool");
    let (mut pooled_capture, _, _, ctrl) = pool.split();
    let speech = SpeechSignal::new();
    let mut spec = SpeculativeScreenCapture::new(
        pooled_capture.clone(),
        Arc::clone(&speech),
        ctrl.damage_epoch(),
        DEFAULT_SPECULATIVE_FRAME_TTL,
    );
    let dp1 = make_output_id("DP-1").expect("dp1");
    let dp2 = make_output_id("DP-2").expect("dp2");

    let ctrl_a = ctrl.clone();
    let dp1_a = dp1.clone();
    let dp2_a = dp2.clone();
    let switcher = thread::spawn(move || {
        for idx in 0..100 {
            let target = if idx % 2 == 0 { &dp2_a } else { &dp1_a };
            ctrl_a.select_active(target).expect("switch");
        }
    });

    for _ in 0..100 {
        speech.mark_speech_started();
        let _ = spec.maybe_prefetch_on_speech_onset().expect("prefetch");
        let frame = pooled_capture.next_frame().expect("frame");
        assert!(frame.encoded_bytes == b"DP-1" || frame.encoded_bytes == b"DP-2");
    }
    switcher.join().expect("join switcher");
    assert!(ctrl.damage_epoch().load(Ordering::Acquire) > 0);
}

#[test]
fn output_pool_capture_thumbnails_tolerates_partial_stream_failure() {
    let log = PoolLog::default();
    let [dp1, dp2, hdmi] = three_monitor_geometries().expect("geoms");
    let entries = vec![
        OutputCaptureOverlay {
            id: dp1.id.clone(),
            geometry: Some(dp1),
            capture: ProbeCapture::Ok(TaggedCapture {
                tag: "DP-1",
                width: 1920,
                height: 1080,
                calls: Arc::clone(&log.captures),
            }),
            overlay: RecordingOverlay {
                tag: "DP-1",
                events: Arc::clone(&log.overlays),
                last_rendered: Arc::clone(&log.rendered),
            },
        },
        OutputCaptureOverlay {
            id: dp2.id.clone(),
            geometry: Some(dp2),
            capture: ProbeCapture::Fail(FailingCapture),
            overlay: RecordingOverlay {
                tag: "DP-2",
                events: Arc::clone(&log.overlays),
                last_rendered: Arc::clone(&log.rendered),
            },
        },
        OutputCaptureOverlay {
            id: hdmi.id.clone(),
            geometry: Some(hdmi),
            capture: ProbeCapture::Ok(TaggedCapture {
                tag: "HDMI-A-1",
                width: 1080,
                height: 1920,
                calls: Arc::clone(&log.captures),
            }),
            overlay: RecordingOverlay {
                tag: "HDMI-A-1",
                events: Arc::clone(&log.overlays),
                last_rendered: Arc::clone(&log.rendered),
            },
        },
    ];
    let pool = OutputPool::with_shared_actuator(entries, DryRunNoopActuator);
    let thumbs = pool
        .capture_thumbnails()
        .expect("partial stream failure should still return healthy monitor thumbnails");
    assert_eq!(thumbs.len(), 2);
}

#[test]
fn restore_token_rejects_directories_binary_and_oversized_files() {
    let dir = TempTestDir::new("restore-token-sec").expect("temp dir");
    let dir_as_token = dir.child("dir_token");
    fs::create_dir(&dir_as_token).expect("mkdir");
    assert_eq!(load_restore_token(&dir_as_token), None);
    assert!(save_restore_token(&dir_as_token, "valid-token").is_err());

    let binary_path = dir.child("binary_token");
    #[expect(clippy::disallowed_methods, reason = "test fixture writes raw bytes")]
    fs::write(&binary_path, [0xff_u8, 0xfe, 0x00, 0x01]).expect("write binary");
    assert_eq!(load_restore_token(&binary_path), None);

    let big_path = dir.child("oversized_file");
    write_malformed_token_fixture(&big_path, &"a".repeat(2048)).expect("write big");
    assert_eq!(load_restore_token(&big_path), None);
}

#[test]
fn restore_token_rejects_symlinks_on_load_and_save() {
    let dir = TempTestDir::new("restore-token-symlink").expect("temp dir");
    let victim = dir.child("victim_secret");
    write_malformed_token_fixture(&victim, "original-victim-content").expect("write victim");
    fs::set_permissions(&victim, fs::Permissions::from_mode(0o644)).expect("chmod 644");
    let link_path = dir.child("screencast_restore_token");
    symlink(&victim, &link_path).expect("create symlink");

    let loaded = load_restore_token(&link_path);
    let save_res = save_restore_token(&link_path, "new-portal-token");
    let victim_after = fs::read_to_string(&victim).expect("read victim");
    let mode_after = fs::metadata(&victim).expect("meta").permissions().mode() & 0o777;

    assert_eq!(
        (loaded, save_res.is_err(), victim_after.as_str(), mode_after),
        (None, true, "original-victim-content", 0o644),
        "load_restore_token and save_restore_token must reject symlinks without reading, overwriting, or chmodding target"
    );
}

#[tokio::test]
async fn paused_by_takeover_skips_before_instruction_hook_and_preserves_overlay() {
    let dir = TempTestDir::new("paused-hook").expect("temp dir");
    let daemon_sock = dir.child("daemon.sock");
    let log = PoolLog::default();
    let pool = make_three_monitor_pool(&log).expect("pool");
    let (pooled_capture, pooled_actuator, pooled_overlay, pool_ctrl) = pool.split();
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_calls_ref = Arc::clone(&hook_calls);
    let snap = CompositorSnapshot {
        outputs: three_monitor_geometries().expect("geoms").into(),
        workspaces: vec![],
        windows: vec![],
        focused_output: Some(make_output_id("DP-1").expect("dp1")),
    };
    let rt = tokio::runtime::Handle::current();

    let mut daemon = DaemonServer::bind(
        daemon_sock.clone(),
        Session::new(ArmingMode::Armed, SafetyGate::standard()),
        pooled_capture,
        RecordingInference {
            seen_frames: Arc::clone(&log.seen_frames),
            banner: "should-not-run",
        },
        pooled_actuator,
        pooled_overlay,
    )
    .expect("bind")
    .with_before_instruction_hook(move |instr| {
        hook_calls_ref.fetch_add(1, Ordering::SeqCst);
        let _ = route_output_pool_turn(&pool_ctrl, Some(&snap), None, &rt, instr)?;
        Ok(())
    });

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let abort_reply = send_control_request(
        &daemon_sock,
        &ControlRequest::Abort {
            reason: Some("kill switch".into()),
        },
    )
    .await
    .expect("abort");
    assert!(abort_reply.ok);
    assert_eq!(abort_reply.state, "paused_by_takeover");

    let instruct_reply = send_control_request(
        &daemon_sock,
        &ControlRequest::Instruct {
            instruction: "click on DP-2".into(),
        },
    )
    .await
    .expect("instruct while paused");
    assert_eq!(instruct_reply.state, "paused_by_takeover");
    assert!(
        !log.overlays
            .lock()
            .expect("overlays")
            .contains(&("DP-1", "clear")),
        "DP-1 takeover banner must not be cleared by routing while paused"
    );

    let _ = shutdown_tx.send(());
    daemon_task.await.expect("join").expect("serve");

    assert_eq!(
        hook_calls.load(Ordering::SeqCst),
        0,
        "before_instruction_hook must not run while session is PausedByTakeover"
    );
}

#[tokio::test]
async fn cancelled_decision_routing_during_takeover_does_not_switch_monitors() {
    let dir = TempTestDir::new("cancel-route-race").expect("temp dir");
    let daemon_sock = dir.child("daemon.sock");
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind tcp");
    let addr = listener.local_addr().expect("addr");
    let (entered_tx, mut entered_rx) = oneshot::channel::<()>();
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept");
        let _ = entered_tx.send(());
        let _ = release_rx.await;
        drop(stream);
    });

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let monitor = build_decision_monitor(
        &format!("http://{addr}/v1beta"),
        tokio::runtime::Handle::current(),
    )
    .expect("monitor")
    .with_cancel(cancel_rx);

    let log = PoolLog::default();
    let pool = make_three_monitor_pool(&log).expect("pool");
    let (pooled_capture, pooled_actuator, pooled_overlay, pool_ctrl) = pool.split();
    let snap = CompositorSnapshot {
        outputs: three_monitor_geometries().expect("geoms").into(),
        workspaces: vec![],
        windows: vec![],
        focused_output: Some(make_output_id("DP-2").expect("dp2")),
    };
    let rt = tokio::runtime::Handle::current();
    let hook_pool = pool_ctrl.clone();

    let mut daemon = DaemonServer::bind_with_cancel(
        daemon_sock.clone(),
        Session::new(ArmingMode::Armed, SafetyGate::standard()),
        pooled_capture,
        RecordingInference {
            seen_frames: Arc::clone(&log.seen_frames),
            banner: "aborted",
        },
        pooled_actuator,
        pooled_overlay,
        cancel_tx,
    )
    .expect("bind")
    .with_before_instruction_hook(move |instr| {
        let _ = route_output_pool_turn(&hook_pool, Some(&snap), Some(&monitor), &rt, instr)?;
        Ok(())
    });

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let sock_for_instruct = daemon_sock.clone();
    let instruct_fut = tokio::spawn(async move {
        send_control_request(
            &sock_for_instruct,
            &ControlRequest::Instruct {
                instruction: "click the submit button".into(),
            },
        )
        .await
    });

    (&mut entered_rx).await.expect("decision http entered");
    let abort_reply = send_control_request(
        &daemon_sock,
        &ControlRequest::Abort {
            reason: Some("hotkey".into()),
        },
    )
    .await
    .expect("abort");
    assert!(abort_reply.ok);
    let instruct_reply = instruct_fut.await.expect("join instruct").expect("reply");
    assert_eq!(instruct_reply.state, "paused_by_takeover");

    let _ = release_tx.send(());
    let _ = shutdown_tx.send(());
    daemon_task.await.expect("join").expect("serve");
    srv.abort();

    assert_eq!(
        pool_ctrl.active_output(),
        Some(make_output_id("DP-1").expect("dp1")),
        "cancelled decision routing must not switch away from DP-1 on Abort"
    );
}
