mod api;
mod config;
mod control;
mod metrics;
mod requests;
mod shutdown;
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

#[derive(Clone)]
pub struct ResponseWriteDeadline(pub Arc<std::sync::Mutex<Option<tokio::time::Instant>>>);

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
}

impl AsyncRead for DeadlineIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        *self.deadline.lock().unwrap() = None;
        self.timer_deadline = None;
        self.timer = None;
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
        Pin::new(&mut self.stream).poll_write(cx, buffer)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
            return Poll::Ready(Err(error));
        }
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if let Poll::Ready(Err(error)) = self.check_write_deadline(cx) {
            return Poll::Ready(Err(error));
        }
        Pin::new(&mut self.stream).poll_shutdown(cx)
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
    ) -> (axum::http::StatusCode, Value) {
        use axum::http::StatusCode;
        if !self.control.healthy() || self.shutting_down.load(Ordering::Acquire) {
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
                    self.retain_uncertain(&mut owner).await;
                } else {
                    owner.release_unexecuted(Outcome::Failed);
                }
                return control_error(f, &id, "pin failed");
            }
            _ => {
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
            };
        let prepared =
            match upstream::Upstream::validate_prepared(&prepared_reply, &request, worker_config) {
                Ok(p) => p,
                Err(_) => {
                    if !self
                        .release_before_dispatch(&mut owner, Outcome::Failed)
                        .await
                    {
                        self.retain_uncertain(&mut owner).await;
                    }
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
                self.retain_uncertain(&mut owner).await;
                return control_error(f, &id, "dispatch authorization failed");
            }
            _ => {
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
        let verified = match tokio::time::timeout_at(
            deadline,
            self.upstream
                .forward(worker_config, &prepared, &request, &id),
        )
        .await
        {
            Ok(Ok(v)) => v,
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
        };
        owner.phase = requests::Phase::Completing;
        let evidence = json!({"kind":"json_eof","status":verified.status,"request":id,"model":request.model,"body_bytes":verified.body_bytes,"parser_outcome":"valid_terminal"});
        let complete = json!({"worker":worker,"request":id,"generation":generation.to_string(),"outcome":"completed","evidence":evidence});
        match tokio::time::timeout_at(deadline, self.control.command("complete", complete)).await {
            Ok(Ok(value)) if value.get("status").and_then(Value::as_str) == Some("released") => {}
            _ => {
                self.retain_uncertain(&mut owner).await;
                return error_value(
                    StatusCode::BAD_GATEWAY,
                    "upstream_failed",
                    "Completion could not be acknowledged.",
                    &id,
                );
            }
        }
        owner.verified_prompt_tokens = verified.prompt_tokens;
        owner.verified_completion_tokens = verified.completion_tokens;
        owner.release_verified();
        self.metrics.completed.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .prompt_tokens
            .fetch_add(verified.prompt_tokens, Ordering::Relaxed);
        self.metrics
            .completion_tokens
            .fetch_add(verified.completion_tokens, Ordering::Relaxed);
        self.metrics.record_latency(
            owner.admitted.elapsed().as_millis() as u64,
            owner.queue_wait_ms,
        );
        tracing::info!(request_id=%id,worker=%worker,generation,phase="settled",outcome="completed",duration_ms=owner.admitted.elapsed().as_millis() as u64,"request settled");
        (StatusCode::OK, verified.response)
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
            accepted=listener.accept()=>{let (stream,_)=accepted?;let Ok(permit)=permits.clone().try_acquire_owned() else {continue};let service_router=router.clone();connections.spawn(async move{let _permit=permit;let write_deadline=Arc::new(std::sync::Mutex::new(None));let deadline_extension=ResponseWriteDeadline(write_deadline.clone());let svc=service_fn(move|mut request|{let r=service_router.clone();request.extensions_mut().insert(deadline_extension.clone());async move{r.oneshot(request).await}});let mut builder=http1::Builder::new();builder.timer(TokioTimer::new()).header_read_timeout(HEADER_READ_TIMEOUT);let _=builder.serve_connection(TokioIo::new(DeadlineIo::new(stream,write_deadline)),svc).await;});},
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
