use rust_control_plane::{
    admission::{Admission, Reservation},
    control_protocol::{Snapshot, WorkerSnapshot, MAX_FRAME},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    io,
    os::{
        fd::AsRawFd,
        unix::fs::{FileTypeExt, MetadataExt, PermissionsExt},
    },
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
    sync::{mpsc, oneshot, watch, Mutex, RwLock},
    task::JoinHandle,
};

const OUTBOUND_FRAMES: usize = 256;
const OUTBOUND_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ControlFailure {
    pub code: String,
    pub fatal: bool,
}
type Pending = HashMap<String, (String, oneshot::Sender<Result<Value, ControlFailure>>)>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Welcome {
    #[serde(rename = "type")]
    kind: String,
    version: u8,
    instance: String,
    config_sha256: String,
    session: String,
    epoch: String,
    fence: String,
    snapshot: Snapshot,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    #[serde(rename = "type")]
    kind: String,
    session: String,
    epoch: String,
    fence: String,
    op: String,
    name: String,
    result: Option<Value>,
    error: Option<RemoteError>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoteError {
    code: String,
    message: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Event {
    #[serde(rename = "type")]
    kind: String,
    session: String,
    epoch: String,
    fence: String,
    sequence: String,
    worker: WorkerSnapshot,
}
struct Outbound {
    bytes: Vec<u8>,
}

#[derive(Clone)]
pub struct ControlSession {
    inner: Arc<Inner>,
}
struct Inner {
    session: String,
    epoch: String,
    fence: String,
    op: Mutex<u64>,
    writer: mpsc::Sender<Outbound>,
    pending: Arc<Mutex<Pending>>,
    queued_bytes: Arc<AtomicUsize>,
    healthy: AtomicBool,
    admission: Admission,
    lifecycle: Arc<RwLock<HashMap<String, WorkerSnapshot>>>,
    reader_task: Mutex<Option<JoinHandle<()>>>,
    writer_task: Mutex<Option<JoinHandle<()>>>,
    cancel: watch::Sender<bool>,
    uncertain: Arc<Mutex<HashMap<String, Reservation>>>,
}

impl ControlSession {
    pub async fn connect(
        path: &Path,
        digest: &str,
        admission: Admission,
        uncertain: Arc<Mutex<HashMap<String, Reservation>>>,
    ) -> Result<Self, String> {
        validate_socket_path(path).map_err(|_| "control socket path or permissions are invalid")?;
        let mut stream = tokio::time::timeout(Duration::from_secs(5), UnixStream::connect(path))
            .await
            .map_err(|_| "control socket connect timed out")?
            .map_err(|_| "control socket is unavailable")?;
        verify_peer_uid(&stream).map_err(|_| "control peer UID mismatch")?;
        let instance = hex::encode(rand::random::<[u8; 16]>());
        send_frame(
            &mut stream,
            &json!({"type":"hello","version":1,"instance":instance,"config_sha256":digest}),
        )
        .await?;
        let bytes = read_frame(&mut stream).await?;
        let value = strict_value(&bytes)?;
        let welcome: Welcome =
            serde_json::from_value(value).map_err(|_| "control welcome is invalid")?;
        if welcome.kind != "welcome"
            || welcome.version != 1
            || welcome.instance != instance
            || welcome.config_sha256 != digest
            || !hex_exact(&welcome.session, 32)
            || !hex_exact(&welcome.epoch, 32)
            || !counter(&welcome.fence, false)
        {
            return Err("control welcome identity is invalid".into());
        }
        admission
            .synchronize(&welcome.snapshot)
            .map_err(|_| "control snapshot does not match configured workers")?;
        let session = welcome.session.clone();
        let epoch = welcome.epoch.clone();
        let fence = welcome.fence.clone();
        let sequence = welcome.snapshot.sequence.clone();
        let lifecycle = Arc::new(RwLock::new(
            welcome
                .snapshot
                .workers
                .iter()
                .map(|(id, row)| (id.clone(), row.clone()))
                .collect(),
        ));
        send_frame(
            &mut stream,
            &command_frame(
                &session,
                &epoch,
                &fence,
                "1",
                "synchronized",
                json!({"sequence":sequence}),
            ),
        )
        .await?;
        let mut last_sequence = sequence
            .parse::<u64>()
            .map_err(|_| "control snapshot sequence invalid")?;
        loop {
            let value = strict_value(&read_frame(&mut stream).await?)?;
            if value.get("type").and_then(Value::as_str) == Some("event") {
                let event: Event =
                    serde_json::from_value(value).map_err(|_| "control lifecycle event invalid")?;
                verify_event(&event, &session, &epoch, &fence)?;
                let seq = event
                    .sequence
                    .parse::<u64>()
                    .map_err(|_| "control lifecycle sequence invalid")?;
                admission
                    .apply_worker_event(seq, last_sequence, &event.worker.id, &event.worker)
                    .map_err(|_| "control lifecycle event cannot be applied")?;
                last_sequence = seq;
                continue;
            }
            let reply: Reply = serde_json::from_value(value)
                .map_err(|_| "control synchronization reply invalid")?;
            verify_reply(&reply, &session, &epoch, &fence, "1", "synchronized")?;
            if reply.error.is_some()
                || reply
                    .result
                    .as_ref()
                    .and_then(|v| v.get("status"))
                    .and_then(Value::as_str)
                    != Some("synchronized")
            {
                return Err("control snapshot synchronization was rejected".into());
            }
            break;
        }
        let (read_half, write_half) = stream.into_split();
        let (tx, rx) = mpsc::channel(OUTBOUND_FRAMES);
        let pending = Arc::new(Mutex::new(HashMap::new()));
        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let healthy = AtomicBool::new(true);
        let (cancel, _) = watch::channel(false);
        let inner = Arc::new(Inner {
            session,
            epoch,
            fence,
            op: Mutex::new(2),
            writer: tx,
            pending: pending.clone(),
            queued_bytes: queued_bytes.clone(),
            healthy,
            admission: admission.clone(),
            lifecycle: lifecycle.clone(),
            reader_task: Mutex::new(None),
            writer_task: Mutex::new(None),
            cancel,
            uncertain,
        });
        let writer_inner = inner.clone();
        let writer_cancel = inner.cancel.subscribe();
        *inner.writer_task.lock().await = Some(tokio::spawn(async move {
            writer_loop(write_half, rx, writer_inner, writer_cancel).await;
        }));
        let reader_inner = inner.clone();
        let reader_cancel = inner.cancel.subscribe();
        *inner.reader_task.lock().await = Some(tokio::spawn(async move {
            reader_loop(read_half, reader_inner, last_sequence, reader_cancel).await;
        }));
        let result = Self { inner };
        result.start_heartbeats();
        Ok(result)
    }
    pub fn healthy(&self) -> bool {
        self.inner.healthy.load(Ordering::Acquire)
    }
    pub async fn lifecycle_snapshot(&self) -> HashMap<String, WorkerSnapshot> {
        self.inner.lifecycle.read().await.clone()
    }
    pub async fn command(&self, name: &str, args: Value) -> Result<Value, ControlFailure> {
        let limit = match name {
            "prepare" => 30,
            "retire" => 60,
            _ => 5,
        };
        let deadline = tokio::time::Instant::now() + Duration::from_secs(limit);
        if !self.healthy() {
            return Err(failure("not_ready", true));
        }
        let mut op_guard = self.inner.op.lock().await;
        if *op_guard > u64::MAX - 1 {
            self.fence().await;
            return Err(failure("session_invalid", true));
        }
        let op = op_guard.to_string();
        *op_guard += 1;
        let frame = command_frame(
            &self.inner.session,
            &self.inner.epoch,
            &self.inner.fence,
            &op,
            name,
            args,
        );
        let bytes = encode(&frame).map_err(|_| failure("session_invalid", true))?;
        let frame_len = bytes.len();
        let prior = self
            .inner
            .queued_bytes
            .fetch_add(frame_len, Ordering::AcqRel);
        if prior.saturating_add(bytes.len()) > OUTBOUND_BYTES {
            self.inner
                .queued_bytes
                .fetch_sub(frame_len, Ordering::AcqRel);
            drop(op_guard);
            self.fence().await;
            return Err(failure("session_invalid", true));
        }
        let (tx, rx) = oneshot::channel();
        let mut pending = self.inner.pending.lock().await;
        if pending.len() >= OUTBOUND_FRAMES {
            drop(pending);
            self.inner
                .queued_bytes
                .fetch_sub(frame_len, Ordering::AcqRel);
            drop(op_guard);
            self.fence().await;
            return Err(failure("session_invalid", true));
        }
        pending.insert(op.clone(), (name.into(), tx));
        drop(pending);
        if self.inner.writer.try_send(Outbound { bytes }).is_err() {
            self.inner.pending.lock().await.remove(&op);
            self.inner
                .queued_bytes
                .fetch_sub(frame_len, Ordering::AcqRel);
            drop(op_guard);
            self.fence().await;
            return Err(failure("session_invalid", true));
        }
        drop(op_guard);
        match tokio::time::timeout_at(deadline, rx).await {
            Ok(Ok(result)) => result,
            _ => {
                self.fence().await;
                Err(failure("not_ready", true))
            }
        }
    }
    pub async fn fence(&self) {
        if self.inner.healthy.swap(false, Ordering::AcqRel) {
            self.inner.admission.stop_accepting();
            self.inner.cancel.send_replace(true);
            let mut pending = self.inner.pending.lock().await;
            for (_, (_, tx)) in pending.drain() {
                let _ = tx.send(Err(failure("not_ready", true)));
            }
        }
    }
    fn start_heartbeats(&self) {
        let this = self.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(4));
            interval.tick().await;
            loop {
                interval.tick().await;
                if !this.healthy() {
                    break;
                }
                if this.command("ping", json!({})).await.is_err() {
                    this.fence().await;
                    break;
                }
            }
        });
    }
}
impl Inner {
    async fn fence(&self) {
        if self.healthy.swap(false, Ordering::AcqRel) {
            self.admission.stop_accepting();
            self.cancel.send_replace(true);
            let mut p = self.pending.lock().await;
            for (_, (_, tx)) in p.drain() {
                let _ = tx.send(Err(failure("not_ready", true)));
            }
        }
    }
}

fn command_frame(
    session: &str,
    epoch: &str,
    fence: &str,
    op: &str,
    name: &str,
    args: Value,
) -> Value {
    json!({"type":"command","session":session,"epoch":epoch,"fence":fence,"op":op,"name":name,"args":args})
}
fn failure(code: &str, fatal: bool) -> ControlFailure {
    ControlFailure {
        code: code.into(),
        fatal,
    }
}
fn verify_event(e: &Event, s: &str, ep: &str, f: &str) -> Result<(), String> {
    if e.kind != "event"
        || e.session != s
        || e.epoch != ep
        || e.fence != f
        || !counter(&e.sequence, false)
    {
        return Err("control event correlation failed".into());
    }
    Ok(())
}
fn verify_reply(r: &Reply, s: &str, ep: &str, f: &str, op: &str, name: &str) -> Result<(), String> {
    if r.kind != "reply"
        || r.session != s
        || r.epoch != ep
        || r.fence != f
        || r.op != op
        || r.name != name
        || r.result.is_some() == r.error.is_some()
    {
        return Err("control reply correlation failed".into());
    }
    Ok(())
}
fn strict_value(bytes: &[u8]) -> Result<Value, String> {
    rust_control_plane::control_protocol::parse_strict_json(bytes)
        .map_err(|_| "control frame JSON is invalid".into())
}
fn encode(value: &Value) -> Result<Vec<u8>, String> {
    let body = serde_json::to_vec(value).map_err(|_| "control frame encoding failed")?;
    if body.is_empty() || body.len() > MAX_FRAME {
        return Err("control frame size invalid".into());
    }
    let mut out = Vec::with_capacity(body.len() + 4);
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}
async fn send_frame(stream: &mut UnixStream, value: &Value) -> Result<(), String> {
    let bytes = encode(value)?;
    tokio::time::timeout(Duration::from_secs(5), stream.write_all(&bytes))
        .await
        .map_err(|_| "control frame write timed out")?
        .map_err(|_| "control frame write failed")?;
    Ok(())
}
async fn read_frame(stream: &mut UnixStream) -> Result<Vec<u8>, String> {
    let mut header = [0; 4];
    tokio::time::timeout(Duration::from_secs(5), stream.read_exact(&mut header))
        .await
        .map_err(|_| "control frame read timed out")?
        .map_err(|_| "control frame read failed")?;
    let size = u32::from_be_bytes(header) as usize;
    if size == 0 || size > MAX_FRAME {
        return Err("control frame length invalid".into());
    }
    let mut body = vec![0; size];
    tokio::time::timeout(Duration::from_secs(5), stream.read_exact(&mut body))
        .await
        .map_err(|_| "control frame read timed out")?
        .map_err(|_| "control frame read failed")?;
    Ok(body)
}
async fn writer_loop(
    mut stream: tokio::net::unix::OwnedWriteHalf,
    mut rx: mpsc::Receiver<Outbound>,
    inner: Arc<Inner>,
    mut cancel: watch::Receiver<bool>,
) {
    loop {
        let frame = tokio::select! {
            _ = cancel.changed() => break,
            frame = rx.recv() => match frame { Some(frame) => frame, None => break },
        };
        let len = frame.bytes.len();
        let result = tokio::select! {
            _ = cancel.changed() => break,
            result = tokio::time::timeout(Duration::from_secs(5), stream.write_all(&frame.bytes)) => result,
        };
        inner.queued_bytes.fetch_sub(len, Ordering::AcqRel);
        if !matches!(result, Ok(Ok(()))) {
            inner.fence().await;
            break;
        }
    }
}
async fn reader_loop(
    mut stream: tokio::net::unix::OwnedReadHalf,
    inner: Arc<Inner>,
    mut sequence: u64,
    mut cancel: watch::Receiver<bool>,
) {
    loop {
        let frame = async {
            let mut h = [0; 4];
            stream.read_exact(&mut h).await?;
            let n = u32::from_be_bytes(h) as usize;
            if n == 0 || n > MAX_FRAME {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "frame size"));
            }
            let mut b = vec![0; n];
            stream.read_exact(&mut b).await?;
            Ok::<_, io::Error>(b)
        };
        let result = tokio::select! {
            _ = cancel.changed() => break,
            result = tokio::time::timeout(Duration::from_secs(5), frame) => result,
        };
        let bytes = match result {
            Ok(Ok(v)) => v,
            _ => {
                inner.fence().await;
                break;
            }
        };
        let value = match strict_value(&bytes) {
            Ok(v) => v,
            Err(_) => {
                inner.fence().await;
                break;
            }
        };
        if value.get("type").and_then(Value::as_str) == Some("event") {
            let event = match serde_json::from_value::<Event>(value) {
                Ok(e) => e,
                Err(_) => {
                    inner.fence().await;
                    break;
                }
            };
            if verify_event(&event, &inner.session, &inner.epoch, &inner.fence).is_err() {
                inner.fence().await;
                break;
            }
            let seq = event.sequence.parse::<u64>().unwrap_or(0);
            if inner
                .admission
                .apply_worker_event(seq, sequence, &event.worker.id, &event.worker)
                .is_err()
            {
                inner.fence().await;
                break;
            }
            sequence = seq;
            if let Ok(next) = event.worker.generation.parse::<u64>() {
                let retired = event
                    .worker
                    .retired_generations
                    .iter()
                    .filter_map(|generation| generation.parse::<u64>().ok())
                    .collect::<Vec<_>>();
                if retired.iter().any(|old| *old < next) {
                    let mut uncertain = inner.uncertain.lock().await;
                    uncertain.retain(|_, reservation| {
                        !(reservation.worker().0 == event.worker.id
                            && retired.contains(&reservation.generation().0))
                    });
                }
            }
            inner
                .lifecycle
                .write()
                .await
                .insert(event.worker.id.clone(), event.worker);
            continue;
        }
        let reply = match serde_json::from_value::<Reply>(value) {
            Ok(r) => r,
            Err(_) => {
                inner.fence().await;
                break;
            }
        };
        if reply.kind != "reply"
            || reply.session != inner.session
            || reply.epoch != inner.epoch
            || reply.fence != inner.fence
            || reply.result.is_some() == reply.error.is_some()
        {
            inner.fence().await;
            break;
        }
        let pending = inner.pending.lock().await.remove(&reply.op);
        let Some((name, tx)) = pending else {
            inner.fence().await;
            break;
        };
        if reply.name != name {
            let _ = tx.send(Err(failure("session_invalid", true)));
            inner.fence().await;
            break;
        }
        let result = if let Some(e) = reply.error {
            let _message_bytes = e.message.len();
            let known = [
                "invalid_request",
                "unknown_worker",
                "model_mismatch",
                "stale_generation",
                "not_ready",
                "request_conflict",
                "not_prepared",
                "already_authorized",
                "preparation_failed",
                "unproven_completion",
                "cleanup_failed",
                "busy",
                "session_invalid",
            ];
            if !known.contains(&e.code.as_str()) {
                let _ = tx.send(Err(failure("session_invalid", true)));
                inner.fence().await;
                break;
            }
            let fatal = e.code == "session_invalid";
            let code = e.code;
            let answer = tx.send(Err(ControlFailure { code, fatal }));
            if fatal {
                inner.fence().await;
                break;
            }
            let _ = answer;
            continue;
        } else {
            Ok(reply.result.unwrap())
        };
        let _ = tx.send(result);
    }
}
fn counter(v: &str, zero: bool) -> bool {
    rust_control_plane::control_protocol::parse_counter(v, zero).is_some()
}
fn hex_exact(v: &str, n: usize) -> bool {
    v.len() == n
        && v.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn validate_socket_path(path: &Path) -> io::Result<()> {
    let parent = path.parent().ok_or_else(|| io::Error::other("no parent"))?;
    let pm = std::fs::symlink_metadata(parent)?;
    let sm = std::fs::symlink_metadata(path)?;
    let uid = unsafe { libc::geteuid() };
    if pm.file_type().is_symlink()
        || !pm.is_dir()
        || pm.uid() != uid
        || pm.permissions().mode() & 0o077 != 0
        || sm.file_type().is_symlink()
        || !sm.file_type().is_socket()
        || sm.uid() != uid
        || sm.permissions().mode() & 0o777 != 0o600
    {
        return Err(io::Error::other("unsafe control socket path"));
    }
    Ok(())
}
fn verify_peer_uid(stream: &UnixStream) -> io::Result<()> {
    let uid = unsafe { libc::geteuid() };
    #[cfg(target_os = "linux")]
    {
        let mut c: libc::ucred = unsafe { std::mem::zeroed() };
        let mut n = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        let r = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&mut c as *mut libc::ucred).cast(),
                &mut n,
            )
        };
        if r != 0 || c.uid != uid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "peer uid mismatch",
            ));
        }
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        let (mut peer, mut gid) = (0 as libc::uid_t, 0 as libc::gid_t);
        let r = unsafe { libc::getpeereid(stream.as_raw_fd(), &mut peer, &mut gid) };
        if r != 0 || peer != uid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "peer uid mismatch",
            ));
        }
        return Ok(());
    }
    #[allow(unreachable_code)]
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "peer credential unsupported",
    ))
}
