use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::Instant,
};

pub struct Metrics {
    started: Instant,
    pub completed: AtomicU64,
    pub errors: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub streams_started: AtomicU64,
    pub streams_settled: AtomicU64,
    pub stream_bodies_terminal_produced: AtomicU64,
    pub stream_client_disconnects: AtomicU64,
    pub stream_slow_consumers: AtomicU64,
    pub stream_upstream_validation_failures: AtomicU64,
    pub stream_service_timeouts: AtomicU64,
    pub stream_control_failures: AtomicU64,
    samples: Mutex<VecDeque<u64>>,
    queue_samples: Mutex<VecDeque<u64>>,
    first_content_samples: Mutex<VecDeque<u64>>,
    http_statuses: Mutex<HashMap<String, u64>>,
}
impl Metrics {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            completed: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            streams_started: AtomicU64::new(0),
            streams_settled: AtomicU64::new(0),
            stream_bodies_terminal_produced: AtomicU64::new(0),
            stream_client_disconnects: AtomicU64::new(0),
            stream_slow_consumers: AtomicU64::new(0),
            stream_upstream_validation_failures: AtomicU64::new(0),
            stream_service_timeouts: AtomicU64::new(0),
            stream_control_failures: AtomicU64::new(0),
            samples: Mutex::new(VecDeque::with_capacity(256)),
            queue_samples: Mutex::new(VecDeque::with_capacity(256)),
            first_content_samples: Mutex::new(VecDeque::with_capacity(256)),
            http_statuses: Mutex::new(HashMap::new()),
        }
    }
    pub fn record_latency(&self, ms: u64, queue_ms: u64) {
        let mut v = self.samples.lock().unwrap();
        if v.len() == 256 {
            v.pop_front();
        }
        v.push_back(ms);
        drop(v);
        let mut q = self.queue_samples.lock().unwrap();
        if q.len() == 256 {
            q.pop_front();
        }
        q.push_back(queue_ms);
    }
    pub fn record_http_status(&self, status: u16) {
        *self
            .http_statuses
            .lock()
            .unwrap()
            .entry(status.to_string())
            .or_default() += 1;
    }
    pub fn record_first_content(&self, ms: u64) {
        let mut values = self.first_content_samples.lock().unwrap();
        if values.len() == 256 {
            values.pop_front();
        }
        values.push_back(ms);
    }
    pub async fn snapshot(&self, app: &crate::App) -> Value {
        let (registry, routing) = app.admission.snapshot();
        let lifecycle = app.control.lifecycle_snapshot().await;
        let workers = registry.0.iter().map(|(id, worker)| {
            let live = lifecycle.get(&id.0);
            let configured = app.config.raw.workers.iter().find(|row| row.id == id.0);
            (id.0.clone(), json!({
                "state":live.map(|x|x.state.clone()).unwrap_or_else(||"unavailable".into()),
                "generation":live.and_then(|x|x.generation.parse::<u64>().ok()).unwrap_or(worker.generation.0),
                "model":live.map(|x|x.model.clone()).or_else(||configured.map(|x|x.model.clone())).unwrap_or_default(),
                "active":worker.active,"queued":worker.queued,
                "accept_new":live.is_some_and(|x|x.accept_new),
                "allow_accepted_dispatch":live.is_some_and(|x|x.allow_accepted_dispatch),
                "quarantined":live.is_some_and(|x|x.quarantined),
                "host":configured.map(|x|x.host.clone()),"gpu_uuid":configured.map(|x|x.gpu_uuid.clone()),
                "cuda_device":configured.map(|x|x.cuda_device),"max_sequences":configured.map(|x|x.max_sequences),
                "queue_capacity":app.config.raw.queue_capacity_per_worker,"gpu_utilization":null
            }))
        }).collect::<serde_json::Map<_,_>>();
        let models = app
            .config
            .raw
            .models
            .values()
            .map(|model| {
                let configured = app
                    .config
                    .raw
                    .workers
                    .iter()
                    .filter(|worker| worker.model == model.id)
                    .count();
                let ready = lifecycle
                    .values()
                    .filter(|worker| {
                        worker.model == model.id
                            && worker.state == "ready"
                            && worker.accept_new
                    })
                    .count();
                (
                    model.id.clone(),
                    json!({"ready":ready,"configured":configured,"status":if ready > 0 {"ready"} else {"not_ready"}}),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        let active_worker_ids = lifecycle
            .values()
            .filter(|worker| worker.state == "ready" && worker.accept_new)
            .map(|worker| worker.id.clone())
            .collect::<Vec<_>>();
        let latencies: Vec<u64> = self.samples.lock().unwrap().iter().copied().collect();
        let queue_waits: Vec<u64> = self.queue_samples.lock().unwrap().iter().copied().collect();
        let first_content: Vec<u64> = self
            .first_content_samples
            .lock()
            .unwrap()
            .iter()
            .copied()
            .collect();
        let http_statuses = self.http_statuses.lock().unwrap().clone();
        let uncertain = app.uncertain.lock().await.len();
        json!({"gateway_backend":"rust","uptime_seconds":self.started.elapsed().as_secs(),"control_session":if app.control.healthy(){"connected"}else{"fenced"},"placement":app.config.raw.placement,"routing_policy":app.config.raw.policy,"models":models,"active_worker_ids":active_worker_ids,"workers":workers,"routing_outcomes":{"reserved":routing.reserved,"server_busy":routing.server_busy,"not_ready":routing.not_ready},"http":{"completed":self.completed.load(Ordering::Relaxed),"errors":self.errors.load(Ordering::Relaxed),"status_counts":http_statuses},"streaming":{"started":self.streams_started.load(Ordering::Relaxed),"settled":self.streams_settled.load(Ordering::Relaxed),"bodies_with_terminal_sequence_produced":self.stream_bodies_terminal_produced.load(Ordering::Relaxed),"client_disconnects":self.stream_client_disconnects.load(Ordering::Relaxed),"slow_consumers":self.stream_slow_consumers.load(Ordering::Relaxed),"upstream_validation_failures":self.stream_upstream_validation_failures.load(Ordering::Relaxed),"service_timeouts":self.stream_service_timeouts.load(Ordering::Relaxed),"control_failures":self.stream_control_failures.load(Ordering::Relaxed),"first_content_ms_samples":first_content},"verified_tokens":{"prompt":self.prompt_tokens.load(Ordering::Relaxed),"completion":self.completion_tokens.load(Ordering::Relaxed)},"uncertain_requests":uncertain,"latency_ms_samples":latencies,"queue_wait_ms_samples":queue_waits,"telemetry":{"gpu_utilization":"unavailable"}})
    }
}
