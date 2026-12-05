//! Typed v1 control messages and length-prefixed JSON framing.
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::io::{self, Read, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

pub const MAX_FRAME: usize = 1_048_576;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Hello {
    #[serde(rename = "type")]
    pub kind: String,
    pub version: u8,
    pub instance: String,
    pub config_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Command<T> {
    #[serde(rename = "type")]
    pub kind: String,
    pub session: String,
    pub epoch: String,
    pub fence: String,
    pub op: String,
    pub name: String,
    pub args: T,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WorkerSnapshot {
    pub id: String,
    pub model: String,
    pub generation: String,
    pub state: String,
    pub accept_new: bool,
    pub allow_accepted_dispatch: bool,
    pub quarantined: bool,
    pub retired_generations: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub sequence: String,
    pub workers: std::collections::BTreeMap<String, WorkerSnapshot>,
}

/// Blocking control-session client intended to run on a dedicated gateway I/O thread.
/// A timeout poisons the stream: callers must drop it and must never replay the op.
pub struct Client {
    stream: UnixStream,
    session: String,
    epoch: String,
    fence: String,
    next_op: u64,
    last_sequence: u64,
    pending_events: Vec<LifecycleEvent>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifecycleEvent {
    #[serde(rename = "type")]
    pub kind: String,
    pub session: String,
    pub epoch: String,
    pub fence: String,
    pub sequence: String,
    pub worker: WorkerSnapshot,
}

impl Client {
    pub fn connect(
        path: &std::path::Path,
        instance: String,
        config_sha256: String,
    ) -> io::Result<(Self, Snapshot)> {
        if !valid_hex(&instance, 32) || !valid_hex(&config_sha256, 64) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "control instance or config digest is invalid",
            ));
        }
        verify_socket_path(path)?;
        let mut stream = UnixStream::connect(path)?;
        verify_peer_uid(&stream)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        write_frame(
            &mut stream,
            &Hello {
                kind: "hello".into(),
                version: 1,
                instance: instance.clone(),
                config_sha256: config_sha256.clone(),
            },
        )?;
        let body = read_control_frame(&mut stream, None, Instant::now() + Duration::from_secs(5))?;
        let welcome: Welcome = serde_json::from_slice(&body).map_err(io::Error::other)?;
        if welcome.kind != "welcome"
            || welcome.version != 1
            || welcome.instance != instance
            || welcome.config_sha256 != config_sha256
            || !valid_hex(&welcome.session, 32)
            || !valid_hex(&welcome.epoch, 32)
            || parse_counter(&welcome.fence, false).is_none()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid control welcome",
            ));
        }
        let snapshot = welcome.snapshot;
        let last_sequence = parse_counter(&snapshot.sequence, true).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid snapshot sequence")
        })?;
        Ok((
            Self {
                stream,
                session: welcome.session,
                epoch: welcome.epoch,
                fence: welcome.fence,
                next_op: 1,
                last_sequence,
                pending_events: Vec::new(),
            },
            snapshot,
        ))
    }

    /// Acknowledge Python's authoritative snapshot before the caller enables admission.
    pub fn synchronize(&mut self, snapshot: &Snapshot) -> io::Result<()> {
        if snapshot.sequence.parse::<u64>().ok() != Some(self.last_sequence) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot sequence changed before synchronization",
            ));
        }
        let result = self.command(
            "synchronized",
            serde_json::json!({
                "sequence": snapshot.sequence,
            }),
        )?;
        if result.get("status").and_then(|v| v.as_str()) != Some("synchronized")
            || result.get("sequence").and_then(|v| v.as_str()) != Some(snapshot.sequence.as_str())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Python did not acknowledge the initial snapshot",
            ));
        }
        Ok(())
    }

    pub fn command<T: Serialize>(&mut self, name: &str, args: T) -> io::Result<serde_json::Value> {
        self.command_until(
            name,
            args,
            Instant::now()
                + match name {
                    "prepare" => Duration::from_secs(30),
                    "retire" => Duration::from_secs(60),
                    _ => Duration::from_secs(5),
                },
        )
    }

    pub fn command_until<T: Serialize>(
        &mut self,
        name: &str,
        args: T,
        deadline: Instant,
    ) -> io::Result<serde_json::Value> {
        let deadline = deadline.min(
            Instant::now()
                + match name {
                    "prepare" => Duration::from_secs(30),
                    "retire" => Duration::from_secs(60),
                    _ => Duration::from_secs(5),
                },
        );
        let op = self.next_op.to_string();
        self.next_op = self
            .next_op
            .checked_add(1)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "control op exhausted"))?;
        write_frame(
            &mut self.stream,
            &Command {
                kind: "command".into(),
                session: self.session.clone(),
                epoch: self.epoch.clone(),
                fence: self.fence.clone(),
                op: op.clone(),
                name: name.to_owned(),
                args,
            },
        )?;
        let long_command = matches!(name, "prepare" | "retire");
        let mut heartbeats = std::collections::HashMap::new();
        let mut result = None;
        loop {
            if Instant::now() >= deadline
                || heartbeats
                    .values()
                    .any(|sent: &Instant| sent.elapsed() >= Duration::from_secs(5))
            {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "control command or heartbeat deadline exceeded",
                ));
            }
            if result.is_some() && heartbeats.is_empty() {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            self.stream
                .set_read_timeout(Some(Duration::from_secs(2).min(remaining)))?;
            let mut first = [0u8; 1];
            match self.stream.read_exact(&mut first) {
                Ok(()) => (),
                Err(error)
                    if result.is_some()
                        && matches!(
                            error.kind(),
                            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                        ) =>
                {
                    continue
                }
                Err(error)
                    if long_command
                        && matches!(
                            error.kind(),
                            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                        ) =>
                {
                    let heartbeat_op = self.next_op.to_string();
                    self.next_op = self.next_op.checked_add(1).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "control op exhausted")
                    })?;
                    write_frame(
                        &mut self.stream,
                        &Command {
                            kind: "command".into(),
                            session: self.session.clone(),
                            epoch: self.epoch.clone(),
                            fence: self.fence.clone(),
                            op: heartbeat_op.clone(),
                            name: "ping".into(),
                            args: serde_json::json!({}),
                        },
                    )?;
                    heartbeats.insert(heartbeat_op, Instant::now());
                    continue;
                }
                Err(error) => return Err(error),
            }
            let body = read_control_frame(&mut self.stream, Some(first[0]), deadline)?;
            let value: serde_json::Value =
                serde_json::from_slice(&body).map_err(io::Error::other)?;
            if value.get("type").and_then(|v| v.as_str()) == Some("event") {
                let event: LifecycleEvent =
                    serde_json::from_value(value).map_err(io::Error::other)?;
                let sequence = parse_counter(&event.sequence, false).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "bad event sequence")
                })?;
                if event.session != self.session
                    || event.epoch != self.epoch
                    || event.fence != self.fence
                    || sequence
                        != self.last_sequence.checked_add(1).ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "event sequence exhausted")
                        })?
                    || event.kind != "event"
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "lifecycle event fence or sequence invalid",
                    ));
                }
                self.last_sequence = sequence;
                self.pending_events.push(event);
                continue;
            }
            let reply: Reply = serde_json::from_value(value).map_err(io::Error::other)?;
            if reply.name == "ping" && heartbeats.remove(&reply.op).is_some() {
                if reply.kind != "reply"
                    || reply.session != self.session
                    || reply.epoch != self.epoch
                    || reply.fence != self.fence
                    || reply.error.is_some()
                    || reply
                        .result
                        .as_ref()
                        .and_then(|r| r.get("status"))
                        .and_then(|s| s.as_str())
                        != Some("pong")
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "control heartbeat reply invalid",
                    ));
                }
                continue;
            }
            if result.is_some() || reply.op != op || reply.name != name {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected control reply",
                ));
            }
            result = Some(reply);
        }
        let reply = result
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing control reply"))?;
        if reply.kind != "reply"
            || reply.op != op
            || reply.session != self.session
            || reply.epoch != self.epoch
            || reply.fence != self.fence
            || reply.name != name
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "control reply correlation failed",
            ));
        }
        if let Some(error) = reply.error {
            return Err(io::Error::other(format!(
                "{}: {}",
                error.code, error.message
            )));
        }
        reply
            .result
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing control result"))
    }

    pub fn take_events(&mut self) -> Vec<LifecycleEvent> {
        std::mem::take(&mut self.pending_events)
    }

    /// Send the fixed v1 idle heartbeat; callers should invoke this at least every five seconds.
    pub fn ping(&mut self) -> io::Result<()> {
        self.ping_until(Instant::now() + Duration::from_secs(5))
    }

    pub fn ping_until(&mut self, deadline: Instant) -> io::Result<()> {
        let result = self.command_until("ping", serde_json::json!({}), deadline)?;
        if result.get("status").and_then(|value| value.as_str()) != Some("pong") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "control heartbeat was not acknowledged",
            ));
        }
        Ok(())
    }
}

fn verify_socket_path(path: &std::path::Path) -> io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "control socket has no parent")
    })?;
    let parent_meta = std::fs::symlink_metadata(parent)?;
    let socket_meta = std::fs::symlink_metadata(path)?;
    let uid = unsafe { geteuid() };
    if !parent_meta.is_dir()
        || parent_meta.uid() != uid
        || parent_meta.permissions().mode() & 0o077 != 0
        || !socket_meta.file_type().is_socket()
        || socket_meta.uid() != uid
        || socket_meta.permissions().mode() & 0o777 != 0o600
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "control socket ownership or permissions are invalid",
        ));
    }
    Ok(())
}

fn verify_peer_uid(stream: &UnixStream) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let mut uid = 0u32;
        let mut gid = 0u32;
        // SAFETY: getpeereid writes two u32 values and does not retain either pointer.
        let result = unsafe { getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) };
        if result != 0 || uid != unsafe { geteuid() } {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "control peer UID does not match the service UID",
            ));
        }
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct UCred {
            pid: i32,
            uid: u32,
            gid: u32,
        }
        let mut credential = UCred {
            pid: 0,
            uid: 0,
            gid: 0,
        };
        let mut length = std::mem::size_of::<UCred>() as u32;
        // SAFETY: the kernel writes at most `length` bytes into the initialized ucred buffer.
        let result = unsafe {
            getsockopt(
                stream.as_raw_fd(),
                1,
                17,
                (&mut credential as *mut UCred).cast(),
                &mut length,
            )
        };
        if result != 0
            || length as usize != std::mem::size_of::<UCred>()
            || credential.uid != unsafe { geteuid() }
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "control peer UID does not match the service UID",
            ));
        }
        return Ok(());
    }
    #[allow(unreachable_code)]
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "peer credentials are unsupported on this platform",
    ))
}

use std::os::fd::AsRawFd;

unsafe extern "C" {
    fn geteuid() -> u32;
    #[cfg(target_os = "macos")]
    fn getpeereid(fd: i32, euid: *mut u32, egid: *mut u32) -> i32;
    #[cfg(target_os = "linux")]
    fn getsockopt(
        fd: i32,
        level: i32,
        option: i32,
        value: *mut std::ffi::c_void,
        length: *mut u32,
    ) -> i32;
}

#[derive(Debug, Deserialize)]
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
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    #[serde(rename = "type")]
    kind: String,
    session: String,
    epoch: String,
    fence: String,
    op: String,
    name: String,
    result: Option<serde_json::Value>,
    error: Option<RemoteError>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoteError {
    code: String,
    message: String,
}

pub fn write_frame(mut writer: impl Write, value: &impl Serialize) -> io::Result<()> {
    let body = serde_json::to_vec(value).map_err(io::Error::other)?;
    if body.is_empty() || body.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control frame size invalid",
        ));
    }
    writer.write_all(&(body.len() as u32).to_be_bytes())?;
    writer.write_all(&body)?;
    writer.flush()
}

fn read_control_frame(
    stream: &mut UnixStream,
    first: Option<u8>,
    deadline: Instant,
) -> io::Result<Vec<u8>> {
    let deadline = deadline.min(Instant::now() + Duration::from_secs(5));
    let mut header = [0u8; 4];
    let offset = if let Some(byte) = first {
        header[0] = byte;
        1
    } else {
        0
    };
    read_control_exact(stream, &mut header[offset..], deadline)?;
    let size = u32::from_be_bytes(header) as usize;
    if size == 0 || size > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control frame size invalid",
        ));
    }
    let mut body = vec![0; size];
    read_control_exact(stream, &mut body, deadline)?;
    serde_json::from_slice::<StrictJson>(&body).map_err(io::Error::other)?;
    Ok(body)
}

fn read_control_exact(
    stream: &mut UnixStream,
    mut data: &mut [u8],
    deadline: Instant,
) -> io::Result<()> {
    while !data.is_empty() {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|time| !time.is_zero())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::TimedOut,
                    "partial control frame deadline exceeded",
                )
            })?;
        stream.set_read_timeout(Some(remaining))?;
        match stream.read(data)? {
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "partial control frame",
                ))
            }
            n => data = &mut data[n..],
        }
    }
    Ok(())
}

pub fn read_frame(mut reader: impl Read) -> io::Result<Vec<u8>> {
    let mut header = [0u8; 4];
    reader.read_exact(&mut header)?;
    let size = u32::from_be_bytes(header) as usize;
    if size == 0 || size > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control frame size invalid",
        ));
    }
    let mut body = vec![0; size];
    reader.read_exact(&mut body)?;
    parse_strict_json(&body).map_err(io::Error::other)?;
    Ok(body)
}

/// Parse a JSON value while rejecting duplicate object keys at every depth.
/// This is shared by the control transport and HTTP request validators.
pub fn parse_strict_json(input: &[u8]) -> Result<serde_json::Value, serde_json::Error> {
    serde_json::from_slice::<StrictJson>(input)?;
    serde_json::from_slice(input)
}

/// Serde's ordinary Value parser keeps the last duplicate key; v1 rejects duplicates at all depths.
#[derive(Debug)]
pub enum StrictJson {
    Null,
    Scalar,
    Sequence,
    Object,
}

impl<'de> Deserialize<'de> for StrictJson {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JsonVisitor;
        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = StrictJson;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a strict JSON value without duplicate object keys")
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(StrictJson::Null)
            }
            fn visit_bool<E: serde::de::Error>(self, _value: bool) -> Result<Self::Value, E> {
                Ok(StrictJson::Scalar)
            }
            fn visit_i64<E: serde::de::Error>(self, _value: i64) -> Result<Self::Value, E> {
                Ok(StrictJson::Scalar)
            }
            fn visit_u64<E: serde::de::Error>(self, _value: u64) -> Result<Self::Value, E> {
                Ok(StrictJson::Scalar)
            }
            fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Self::Value, E> {
                serde_json::Number::from_f64(value)
                    .map(|_| StrictJson::Scalar)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }
            fn visit_str<E: serde::de::Error>(self, _value: &str) -> Result<Self::Value, E> {
                Ok(StrictJson::Scalar)
            }
            fn visit_string<E: serde::de::Error>(self, _value: String) -> Result<Self::Value, E> {
                Ok(StrictJson::Scalar)
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> Result<Self::Value, A::Error> {
                while sequence.next_element::<StrictJson>()?.is_some() {}
                Ok(StrictJson::Sequence)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut object: A) -> Result<Self::Value, A::Error> {
                let mut keys = HashSet::new();
                while let Some(key) = object.next_key::<String>()? {
                    if !keys.insert(key) {
                        return Err(serde::de::Error::custom("duplicate JSON object key"));
                    }
                    let _ = object.next_value::<StrictJson>()?;
                }
                Ok(StrictJson::Object)
            }
        }
        deserializer.deserialize_any(JsonVisitor)
    }
}

fn valid_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

pub fn parse_counter(value: &str, allow_zero: bool) -> Option<u64> {
    if value.is_empty()
        || value.bytes().any(|byte| !byte.is_ascii_digit())
        || value.len() > 1 && value.starts_with('0')
    {
        return None;
    }
    let parsed = value.parse::<u64>().ok()?;
    (allow_zero || parsed != 0).then_some(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn framed_json_round_trips_and_rejects_unknown_fields() {
        let hello = Hello {
            kind: "hello".into(),
            version: 1,
            instance: "0123456789abcdef0123456789abcdef".into(),
            config_sha256: "a".repeat(64),
        };
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &hello).unwrap();
        let body = read_frame(Cursor::new(bytes)).unwrap();
        assert_eq!(serde_json::from_slice::<Hello>(&body).unwrap(), hello);
        assert!(serde_json::from_slice::<Hello>(
            br#"{"kind":"hello","version":1,"instance":"i","config_sha256":"x","extra":1}"#
        )
        .is_err());
    }

    #[test]
    fn frame_reader_rejects_empty_and_oversized_lengths() {
        for len in [0u32, (MAX_FRAME as u32) + 1] {
            assert!(read_frame(Cursor::new(len.to_be_bytes())).is_err());
        }
    }

    #[test]
    fn frame_reader_rejects_duplicate_keys_at_any_depth() {
        let body = br#"{"type":"hello","nested":{"key":1,"key":2}}"#;
        let mut frame = (body.len() as u32).to_be_bytes().to_vec();
        frame.extend_from_slice(body);
        assert!(read_frame(Cursor::new(frame)).is_err());
    }
}
