mod api;
mod config;
mod control;
mod metrics;
mod requests;
mod shutdown;
mod sse;
mod upstream;

use axum::{
    routing::{get, post},
    Router,
};
use config::GatewayConfig;
use control::{ControlFailure, ControlSession};
use hyper::{server::conn::http1, service::service_fn};
use hyper_util::rt::{TokioIo, TokioTimer};
use rust_control_plane::{
    admission::{Admission, Outcome, Reservation},
    identity::{ModelId, WorkerIdentity},
    routing::Policy,
};
use serde_json::{json, Value};
use std::task::{Context, Poll};
use std::{
    collections::HashMap,
    future::Future,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::TcpListener,
    sync::{Mutex, Semaphore},
    task::JoinSet,
};
use tower::ServiceExt;

const MAX_CONNECTIONS: usize = 256;
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(10);

struct DeadlineIo {
    stream: tokio::net::TcpStream,
    deadline: Arc<std::sync::Mutex<Option<tokio::time::Instant>>>,
    timer_deadline: Option<tokio::time::Instant>,
    timer: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl DeadlineIo {
    fn new(
        stream: tokio::net::TcpStream,
        deadline: Arc<std::sync::Mutex<Option<tokio::time::Instant>>>,
    ) -> Self {
        Self {
            stream,
            deadline,
            timer_deadline: None,
            timer: None,
        }
    }

    fn check_write_deadline(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let deadline = *self.deadline.lock().unwrap();
        let Some(deadline) = deadline else {
            self.timer_deadline = None;
            self.timer = None;
            return Poll::Ready(Ok(()));
        };
        if tokio::time::Instant::now() >= deadline {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "HTTP response write deadline",
            )));
        }
        if self.timer_deadline != Some(deadline) {
            self.timer_deadline = Some(deadline);
            self.timer = Some(Box::pin(tokio::time::sleep_until(deadline)));
        }
        if self
            .timer
            .as_mut()
            .is_some_and(|timer| timer.as_mut().poll(cx).is_ready())
        {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "HTTP response write deadline",
            )));
        }
        Poll::Ready(Ok(()))
    }

    fn start_write_stall(&mut self) {
        let mut deadline = self.deadline.lock().unwrap();
        if deadline.is_none() {
            *deadline = Some(tokio::time::Instant::now() + api::RESPONSE_WRITE_BUDGET);
        }
    }

    fn write_progress(&mut self) {
        *self.deadline.lock().unwrap() = None;
        self.timer_deadline = None;
        self.timer = None;
    }
}

impl AsyncRead for DeadlineIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buffer)
    }
}

impl AsyncWrite for DeadlineIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &[u8],
    ) -> Poll<io::Result<usize>> {
        if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
            return Poll::Ready(Err(error));
        }
        let result = Pin::new(&mut self.stream).poll_write(cx, buffer);
        match &result {
            Poll::Pending => {
                self.start_write_stall();
                if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
                    return Poll::Ready(Err(error));
                }
            }
            Poll::Ready(Ok(n)) if *n > 0 => self.write_progress(),
            Poll::Ready(_) => self.write_progress(),
        }
        result
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
            return Poll::Ready(Err(error));
        }
        let result = Pin::new(&mut self.stream).poll_flush(cx);
        match &result {
            Poll::Pending => {
                self.start_write_stall();
                if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
                    return Poll::Ready(Err(error));
                }
            }
            Poll::Ready(_) => self.write_progress(),
        }
        result
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
            return Poll::Ready(Err(error));
        }
        let result = Pin::new(&mut self.stream).poll_shutdown(cx);
        match &result {
            Poll::Pending => {
                self.start_write_stall();
                if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
                    return Poll::Ready(Err(error));
                }
            }
            Poll::Ready(_) => self.write_progress(),
        }
        result
    }
}

#[derive(Clone)]
pub struct App {
    pub config: GatewayConfig,
    pub admission: Admission,
    pub control: ControlSession,
    pub upstream: upstream::Upstream,
    pub handlers: Arc<Semaphore>,
    pub uncertain: Arc<Mutex<HashMap<String, Reservation>>>,
    pub metrics: Arc<metrics::Metrics>,
    pub shutting_down: Arc<AtomicBool>,
}

impl App {
    async fn retain_uncertain(&self, owner: &mut requests::RequestOwner) {
        let worker = rust_control_plane::identity::WorkerId(owner.worker.clone());
        let still_current = self
            .admission
            .snapshot()
            .0
             .0
            .get(&worker)
            .is_some_and(|state| state.generation.0 == owner.generation);
        if !still_current {
            owner.phase = requests::Phase::Settled;
            owner.reservation.take();
            return;
        }
        if let Some(reservation) = owner.make_uncertain() {
            self.uncertain
                .lock()
                .await
                .insert(owner.id.clone(), reservation);
        }
    }
    async fn release_before_dispatch(
        &self,
        owner: &mut requests::RequestOwner,
        outcome: Outcome,
    ) -> bool {
        let args = identity_args(&owner.worker, &owner.id, owner.generation);
        match self.control.command("release_unexecuted",json!({"worker":owner.worker,"request":owner.id,"generation":owner.generation.to_string(),"outcome":match outcome{Outcome::Failed=>"failed",Outcome::Canceled=>"canceled",_=>"timeout"}})).await {
            Ok(result) if result.get("status").and_then(Value::as_str)==Some("released")=>owner.release_unexecuted(outcome),
            _=>{let _=args;false}
        }
    }
    async fn execute(
        &self,
        request: api::ChatRequest,
        id: String,
        cancelled: Arc<AtomicBool>,
        mut stream_start: Option<
            tokio::sync::oneshot::Sender<Result<(), (axum::http::StatusCode, Value)>>,
        >,
        stream_frames: Option<tokio::sync::mpsc::Sender<bytes::Bytes>>,
    ) -> (axum::http::StatusCode, Value) {
        let result = self
            .execute_inner(request, id, cancelled, &mut stream_start, stream_frames)
            .await;
        if let Some(start) = stream_start.take() {
            let _ = start.send(Err(result.clone()));
        }
        result
    }

    async fn execute_inner(
        &self,
        request: api::ChatRequest,
        id: String,
        cancelled: Arc<AtomicBool>,
        stream_start: &mut Option<
            tokio::sync::oneshot::Sender<Result<(), (axum::http::StatusCode, Value)>>,
        >,
        stream_frames: Option<tokio::sync::mpsc::Sender<bytes::Bytes>>,
    ) -> (axum::http::StatusCode, Value) {
        use axum::http::StatusCode;
        if !self.control.healthy() || self.shutting_down.load(Ordering::Acquire) {
            if stream_frames.is_some() && !self.control.healthy() {
                self.metrics
                    .stream_control_failures
                    .fetch_add(1, Ordering::Relaxed);
            }
            return error_value(
                StatusCode::SERVICE_UNAVAILABLE,
                "not_ready",
                "Inference is unavailable.",
                &id,
            );
        }
        let model = ModelId(request.model.clone());
        let reservation = match self.admission.reserve(&model) {
            Ok(r) => r,
            Err(e) => {
                return error_value(
                    StatusCode::from_u16(e.status()).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
                    e.code(),
                    "Inference capacity is unavailable.",
                    &id,
                )
            }
        };
        let worker = reservation.worker().0.clone();
        let generation = reservation.generation().0;
        let mut owner =
            requests::RequestOwner::new(id.clone(), reservation, worker.clone(), generation);
        let worker_config = match self.config.workers.get(&worker) {
            Some(w) => w,
            None => {
                owner.release_unexecuted(Outcome::Failed);
                return error_value(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "not_ready",
                    "Inference is unavailable.",
                    &id,
                );
            }
        };
        let deadline = tokio::time::Instant::from_std(owner.deadline);
        let pin_args = identity_args(&worker, &id, generation);
        match tokio::time::timeout_at(deadline, self.control.command("pin", pin_args)).await {
            Ok(Ok(value)) if value.get("status").and_then(Value::as_str) == Some("pinned") => {
                owner.phase = requests::Phase::Pinned
            }
            Ok(Err(f)) => {
                if f.fatal {
                    if stream_frames.is_some() {
                        self.metrics
                            .stream_control_failures
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.retain_uncertain(&mut owner).await;
                } else {
                    owner.release_unexecuted(Outcome::Failed);
                }
                return control_error(f, &id, "pin failed");
            }
            _ => {
                self.control.fence().await;
                self.retain_uncertain(&mut owner).await;
                return error_value(
                    StatusCode::GATEWAY_TIMEOUT,
                    "request_timeout",
                    "Request deadline expired.",
                    &id,
                );
            }
        }
        owner.phase = requests::Phase::Preparing;
        let prepare_args = json!({"worker":worker,"request":id,"generation":generation.to_string(),"model":request.model,"messages":request.messages.iter().map(|m|json!({"role":m.role,"content":m.content})).collect::<Vec<_>>(),"max_tokens":request.max_tokens});
        let prepared_reply =
            match tokio::time::timeout_at(deadline, self.control.command("prepare", prepare_args))
                .await
            {
                Ok(Ok(v)) => v,
                Ok(Err(f)) => {
                    if f.fatal && stream_frames.is_some() {
                        self.metrics
                            .stream_control_failures
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    if f.code == "preparation_failed" {
                        owner.release_unexecuted(Outcome::Failed);
                    } else if !self
                        .release_before_dispatch(&mut owner, Outcome::Failed)
                        .await
                    {
                        self.retain_uncertain(&mut owner).await;
                    }
                    return control_error(f, &id, "preparation failed");
                }
                _ => {
                    self.control.fence().await;
                    self.retain_uncertain(&mut owner).await;
                    return error_value(
                        StatusCode::GATEWAY_TIMEOUT,
                        "request_timeout",
                        "Request deadline expired.",
                        &id,
                    );
                }
            };
        let prepared =
            match upstream::Upstream::validate_prepared(&prepared_reply, &request, worker_config) {
                Ok(p) => p,
                Err(_) => {
                    self.control.fence().await;
                    self.retain_uncertain(&mut owner).await;
                    return error_value(
                        StatusCode::BAD_GATEWAY,
                        "preparation_failed",
                        "Request preparation failed.",
                        &id,
                    );
                }
            };
        owner.phase = requests::Phase::Waiting;
        let reservation = owner.reservation.as_ref().expect("reservation retained");
        let queue_started = Instant::now();
        match tokio::time::timeout_at(deadline, reservation.wait_ready()).await {
            Ok(Ok(())) => {}
            _ => {
                if !self
                    .release_before_dispatch(&mut owner, Outcome::Timeout)
                    .await
                {
                    self.retain_uncertain(&mut owner).await;
                }
                return error_value(
                    StatusCode::GATEWAY_TIMEOUT,
                    "request_timeout",
                    "Request deadline expired.",
                    &id,
                );
            }
        }
        owner.queue_wait_ms = queue_started.elapsed().as_millis() as u64;
        if cancelled.load(Ordering::Acquire) {
            owner.client_disconnected = true;
            if !self
                .release_before_dispatch(&mut owner, Outcome::Canceled)
                .await
            {
                self.retain_uncertain(&mut owner).await;
            }
            return error_value(
                StatusCode::REQUEST_TIMEOUT,
                "request_timeout",
                "Request was canceled before dispatch.",
                &id,
            );
        }
        if owner.reservation.as_ref().unwrap().dispatchable().is_err() {
            if !self
                .release_before_dispatch(&mut owner, Outcome::Failed)
                .await
            {
                self.retain_uncertain(&mut owner).await;
            }
            return error_value(
                StatusCode::SERVICE_UNAVAILABLE,
                "not_ready",
                "Inference is unavailable.",
                &id,
            );
        }
        if owner
            .reservation
            .as_mut()
            .unwrap()
            .mark_possible_dispatch()
            .is_err()
        {
            if !self
                .release_before_dispatch(&mut owner, Outcome::Failed)
                .await
            {
                self.retain_uncertain(&mut owner).await;
            }
            return error_value(
                StatusCode::SERVICE_UNAVAILABLE,
                "not_ready",
                "Inference is unavailable.",
                &id,
            );
        }
        owner.phase = requests::Phase::PossibleDispatch;
        let auth_args = identity_args(&worker, &id, generation);
        match tokio::time::timeout_at(
            deadline,
            self.control.command("authorize_dispatch", auth_args),
        )
        .await
        {
            Ok(Ok(value)) if value.get("status").and_then(Value::as_str) == Some("authorized") => {
                owner.phase = requests::Phase::Authorized
            }
            Ok(Err(f)) => {
                if f.fatal && stream_frames.is_some() {
                    self.metrics
                        .stream_control_failures
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.retain_uncertain(&mut owner).await;
                return control_error(f, &id, "dispatch authorization failed");
            }
            _ => {
                self.control.fence().await;
                self.retain_uncertain(&mut owner).await;
                return error_value(
                    StatusCode::GATEWAY_TIMEOUT,
                    "request_timeout",
                    "Request deadline expired.",
                    &id,
                );
            }
        }
        if owner.reservation.as_ref().unwrap().dispatchable().is_err() {
            self.retain_uncertain(&mut owner).await;
            return error_value(
                StatusCode::SERVICE_UNAVAILABLE,
                "not_ready",
                "Inference is unavailable.",
                &id,
            );
        }
        owner.phase = requests::Phase::ReadingUpstream;
        let mut terminal_frames: Option<Vec<String>> = None;
        let mut stream_first_content_ms = None;
        let mut stream_client_disconnected = false;
        let mut stream_slow_consumer = false;
        let (body_bytes, upstream_status, prompt_tokens, completion_tokens, response) =
            if let Some(frames) = &stream_frames {
                match tokio::time::timeout_at(
                    deadline,
                    self.upstream.consume_stream(
                        worker_config,
                        &prepared,
                        &request,
                        &id,
                        upstream::StreamDelivery {
                            start: stream_start,
                            frames,
                            admitted: owner.admitted,
                        },
                    ),
                )
                .await
                {
                    Ok(Ok(v)) => {
                        terminal_frames = Some(v.terminal_frames);
                        stream_first_content_ms = v.first_content_ms;
                        stream_client_disconnected = v.client_disconnected;
                        stream_slow_consumer = v.slow_consumer;
                        (
                            v.body_bytes,
                            v.status,
                            v.prompt_tokens,
                            v.completion_tokens,
                            None,
                        )
                    }
                    Ok(Err(_)) => {
                        self.metrics
                            .stream_upstream_validation_failures
                            .fetch_add(1, Ordering::Relaxed);
                        self.retain_uncertain(&mut owner).await;
                        return error_value(
                            StatusCode::BAD_GATEWAY,
                            "upstream_failed",
                            "The inference worker failed to provide a valid response.",
                            &id,
                        );
                    }
                    Err(_) => {
                        self.metrics
                            .stream_service_timeouts
                            .fetch_add(1, Ordering::Relaxed);
                        self.retain_uncertain(&mut owner).await;
                        if stream_start.is_none() {
                            let _ = tokio::time::timeout(
                                Duration::from_secs(5),
                                frames.send(bytes::Bytes::from(format!(
                                    "data: {}\n\n",
                                    json!({"error":{"code":"request_timeout","message":"The request exceeded its deadline.","request_id":id}})
                                ))),
                            ).await;
                        }
                        return error_value(
                            StatusCode::GATEWAY_TIMEOUT,
                            "request_timeout",
                            "Request deadline expired.",
                            &id,
                        );
                    }
                }
            } else {
                match tokio::time::timeout_at(
                    deadline,
                    self.upstream
                        .forward(worker_config, &prepared, &request, &id),
                )
                .await
                {
                    Ok(Ok(v)) => (
                        v.body_bytes,
                        v.status,
                        v.prompt_tokens,
                        v.completion_tokens,
                        Some(v.response),
                    ),
                    Ok(Err(_)) => {
                        self.retain_uncertain(&mut owner).await;
                        return error_value(
                            StatusCode::BAD_GATEWAY,
                            "upstream_failed",
                            "The inference worker failed to provide a valid response.",
                            &id,
                        );
                    }
                    Err(_) => {
                        self.retain_uncertain(&mut owner).await;
                        return error_value(
                            StatusCode::GATEWAY_TIMEOUT,
                            "request_timeout",
                            "Request deadline expired.",
                            &id,
                        );
                    }
                }
            };
        owner.phase = requests::Phase::Completing;
        let evidence = json!({"kind":if terminal_frames.is_some(){"sse_eof"}else{"json_eof"},"status":upstream_status,"request":id,"model":request.model,"body_bytes":body_bytes,"parser_outcome":"valid_terminal"});
        let complete = json!({"worker":worker,"request":id,"generation":generation.to_string(),"outcome":"completed","evidence":evidence});
        let completion_ack = self.control.command("complete", complete);
        let completion_result = if stream_frames.is_some() {
            Ok(completion_ack.await)
        } else {
            tokio::time::timeout_at(deadline, completion_ack).await
        };
        match completion_result {
            Ok(Ok(value)) if value.get("status").and_then(Value::as_str) == Some("released") => {}
            _ => {
                self.control.fence().await;
                if stream_frames.is_some() {
                    self.metrics
                        .stream_control_failures
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.retain_uncertain(&mut owner).await;
                if let Some(frames) = &stream_frames {
                    let _ = tokio::time::timeout(
                        Duration::from_secs(5),
                        frames.send(bytes::Bytes::from(format!(
                            "data: {}\n\n",
                            json!({"error":{"code":"control_unavailable","message":"The worker lifecycle session is unavailable.","request_id":id}})
                        ))),
                    ).await;
                }
                return error_value(
                    StatusCode::BAD_GATEWAY,
                    "upstream_failed",
                    "Completion could not be acknowledged.",
                    &id,
                );
            }
        }
        owner.verified_prompt_tokens = prompt_tokens;
        owner.verified_completion_tokens = completion_tokens;
        owner.release_verified();
        if terminal_frames.is_some() {
            self.metrics.streams_settled.fetch_add(1, Ordering::Relaxed);
            if let Some(ms) = stream_first_content_ms {
                self.metrics.record_first_content(ms);
            }
            if stream_client_disconnected {
                self.metrics
                    .stream_client_disconnects
                    .fetch_add(1, Ordering::Relaxed);
            }
            if stream_slow_consumer {
                self.metrics
                    .stream_slow_consumers
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        self.metrics.completed.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .prompt_tokens
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        self.metrics
            .completion_tokens
            .fetch_add(completion_tokens, Ordering::Relaxed);
        self.metrics.record_latency(
            owner.admitted.elapsed().as_millis() as u64,
            owner.queue_wait_ms,
        );
        tracing::info!(request_id=%id,worker=%worker,generation,phase="settled",outcome="completed",duration_ms=owner.admitted.elapsed().as_millis() as u64,"request settled");
        if let (Some(frames), Some(terminal)) = (&stream_frames, terminal_frames) {
            let write_deadline =
                deadline.min(tokio::time::Instant::now() + api::RESPONSE_WRITE_BUDGET);
            let mut timed_out = false;
            for frame in terminal {
                if tokio::time::Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                match tokio::time::timeout_at(
                    write_deadline,
                    frames.send(bytes::Bytes::from(frame)),
                )
                .await
                {
                    Ok(Ok(())) => {}
                    Ok(Err(_)) => {
                        if !stream_client_disconnected {
                            self.metrics
                                .stream_client_disconnects
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        break;
                    }
                    _ => {
                        timed_out = tokio::time::Instant::now() >= deadline;
                        if !timed_out && !stream_slow_consumer {
                            self.metrics
                                .stream_slow_consumers
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        break;
                    }
                }
            }
            if timed_out {
                self.metrics
                    .stream_service_timeouts
                    .fetch_add(1, Ordering::Relaxed);
                if stream_start.is_none() {
                    let _ = tokio::time::timeout(
                        api::RESPONSE_WRITE_BUDGET,
                        frames.send(bytes::Bytes::from(format!(
                            "data: {}\n\n",
                            json!({"error":{"code":"request_timeout","message":"The request exceeded its deadline.","request_id":id}})
                        ))),
                    ).await;
                }
                return error_value(
                    StatusCode::GATEWAY_TIMEOUT,
                    "request_timeout",
                    "Request deadline expired.",
                    &id,
                );
            }
            (StatusCode::OK, json!({"object":"stream.completed"}))
        } else {
            (StatusCode::OK, response.unwrap_or(Value::Null))
        }
    }
}
fn identity_args(worker: &str, id: &str, generation: u64) -> Value {
    json!({"worker":worker,"request":id,"generation":generation.to_string()})
}
fn error_value(
    status: axum::http::StatusCode,
    code: &'static str,
    message: &'static str,
    id: &str,
) -> (axum::http::StatusCode, Value) {
    (
        status,
        json!({"error":{"code":code,"message":message,"request_id":id}}),
    )
}
fn control_error(
    f: ControlFailure,
    id: &str,
    _context: &'static str,
) -> (axum::http::StatusCode, Value) {
    let (status, code, message) = match f.code.as_str() {
        "preparation_failed" => (
            axum::http::StatusCode::BAD_GATEWAY,
            "preparation_failed",
            "Request preparation failed.",
        ),
        "busy" => (
            axum::http::StatusCode::TOO_MANY_REQUESTS,
            "server_busy",
            "The inference request queue is full.",
        ),
        "not_ready" | "stale_generation" | "unknown_worker" | "model_mismatch" => (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            "Inference is unavailable.",
        ),
        _ => (
            axum::http::StatusCode::BAD_GATEWAY,
            "preparation_failed",
            "Request preparation failed.",
        ),
    };
    let _ = f.fatal;
    error_value(status, code, message, id)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt().with_target(false).init();
    let args = <config::Args as clap::Parser>::parse();
    let config = config::load(&args).map_err(std::io::Error::other)?;
    let listener = TcpListener::bind(args.bind).await?;
    let identities = config
        .raw
        .workers
        .iter()
        .map(|w| WorkerIdentity::from_config(w, config.raw.queue_capacity_per_worker))
        .collect::<Vec<_>>();
    let admission =
        Admission::new_unsynchronized(identities, Policy::try_from(config.raw.policy.as_str())?)?;
    let uncertain = Arc::new(Mutex::new(HashMap::new()));
    let control = ControlSession::connect(
        &args.control_socket,
        &config.digest,
        admission.clone(),
        uncertain.clone(),
    )
    .await
    .map_err(std::io::Error::other)?;
    let upstream = upstream::Upstream::new().map_err(std::io::Error::other)?;
    let app = App {
        config,
        admission,
        control,
        upstream,
        handlers: Arc::new(Semaphore::new(api::MAX_HANDLERS)),
        uncertain,
        metrics: Arc::new(metrics::Metrics::new()),
        shutting_down: Arc::new(AtomicBool::new(false)),
    };
    let router = Router::new()
        .route("/health", get(api::health))
        .route("/ready", get(api::ready))
        .route("/metrics", get(api::metrics))
        .route("/v1/chat/completions", post(api::completion))
        .with_state(app.clone())
        .layer(axum::middleware::from_fn_with_state(
            app.clone(),
            api::record_status,
        ));
    serve(listener, router, app).await?;
    Ok(())
}

async fn serve(
    listener: TcpListener,
    router: Router,
    app: App,
) -> Result<(), Box<dyn std::error::Error>> {
    let permits = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    let mut connections = JoinSet::new();
    loop {
        tokio::select! {
            signal=shutdown_signal()=>{signal?;break;},
            accepted=listener.accept()=>{let (stream,_)=accepted?;let Ok(permit)=permits.clone().try_acquire_owned() else {continue};let service_router=router.clone();connections.spawn(async move{let _permit=permit;let write_deadline=Arc::new(std::sync::Mutex::new(None));let svc=service_fn(move|request|{let r=service_router.clone();async move{r.oneshot(request).await}});let mut builder=http1::Builder::new();builder.timer(TokioTimer::new()).header_read_timeout(HEADER_READ_TIMEOUT);let _=builder.serve_connection(TokioIo::new(DeadlineIo::new(stream,write_deadline)),svc).await;});},
            Some(_)=connections.join_next(),if !connections.is_empty()=>{}
        }
    }
    shutdown::shutdown(&app, &mut connections).await
}
async fn shutdown_signal() -> Result<(), std::io::Error> {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        tokio::select! {v=tokio::signal::ctrl_c()=>v,v=terminate.recv()=>{let _=v;Ok(())}}
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await
    }
}
