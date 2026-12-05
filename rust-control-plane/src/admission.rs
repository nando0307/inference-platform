use crate::error::Error;
use crate::identity::{Generation, ModelId, WorkerId, WorkerIdentity, WorkerState};
use crate::registry::{Counters, Registry};
use crate::routing::{self, Policy};
use num_bigint::BigInt;
use std::collections::HashMap;
use std::future::{poll_fn, Future};
use std::sync::{Arc, Mutex};
use std::task::{Poll, Waker};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Completed,
    Failed,
    Canceled,
    Timeout,
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoutingOutcomes {
    pub reserved: u64,
    pub server_busy: u64,
    pub not_ready: u64,
}
#[derive(Debug)]
struct State {
    registry: Registry,
    cursor: HashMap<ModelId, WorkerId>,
    credits: HashMap<ModelId, HashMap<WorkerId, BigInt>>,
    next_id: u64,
    outcomes: RoutingOutcomes,
    waiters: HashMap<u64, HashMap<u64, Waker>>,
    next_waiter: u64,
}
#[derive(Debug, Clone)]
pub struct Admission {
    inner: Arc<Mutex<State>>,
    policy: Policy,
}
/// Sole owner of a reservation. Dropping a waiting future only removes its registration;
/// dropping this owner cancels the reservation unless dispatch may have occurred.
#[derive(Debug)]
pub struct Reservation {
    inner: Arc<Mutex<State>>,
    id: u64,
    worker: WorkerId,
    generation: Generation,
    released: bool,
    possible_dispatch: bool,
}

fn count(c: &mut Counters, outcome: Outcome) {
    let n = match outcome {
        Outcome::Completed => &mut c.completed,
        Outcome::Failed => &mut c.failed,
        Outcome::Canceled => &mut c.canceled,
        Outcome::Timeout => &mut c.timeout,
    };
    *n += 1;
}
fn finish(
    state: &mut State,
    id: u64,
    worker: &WorkerId,
    generation: Generation,
    outcome: Outcome,
) -> (bool, Vec<Waker>) {
    let Some(w) = state.registry.workers.get_mut(worker) else {
        return (false, Vec::new());
    };
    if w.generation != generation {
        return (false, Vec::new());
    }
    let active = w.active.remove(&id);
    let queued = if let Some(index) = w.queue.iter().position(|entry| *entry == id) {
        w.queue.remove(index);
        true
    } else {
        false
    };
    if !active && !queued {
        return (false, Vec::new());
    }
    count(&mut w.counters, outcome);
    let mut wake = Vec::new();
    wake.extend(
        state
            .waiters
            .remove(&id)
            .into_iter()
            .flat_map(HashMap::into_values),
    );
    if active
        && matches!(w.state, WorkerState::Ready | WorkerState::Draining)
        && w.allow_accepted_dispatch
    {
        while w.active.len() < w.identity.max_sequences {
            let Some(next) = w.queue.pop_front() else {
                break;
            };
            w.active.insert(next);
            wake.extend(
                state
                    .waiters
                    .remove(&next)
                    .into_iter()
                    .flat_map(HashMap::into_values),
            );
        }
    }
    (true, wake)
}
fn wake_all(wakers: Vec<Waker>) {
    for waker in wakers {
        waker.wake();
    }
}
impl Admission {
    /// Construct a fail-closed registry that cannot reserve until Python's snapshot is applied.
    pub fn new_unsynchronized(
        identities: impl IntoIterator<Item = WorkerIdentity>,
        policy: Policy,
    ) -> Result<Self, Error> {
        let admission = Self::new(identities, policy)?;
        admission.stop_accepting();
        Ok(admission)
    }
    pub fn new(
        identities: impl IntoIterator<Item = WorkerIdentity>,
        policy: Policy,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(Mutex::new(State {
                registry: Registry::new(identities)?,
                cursor: HashMap::new(),
                credits: HashMap::new(),
                next_id: 0,
                outcomes: RoutingOutcomes::default(),
                waiters: HashMap::new(),
                next_waiter: 0,
            })),
            policy,
        })
    }
    /// Single mutex serializes readiness, selection, credit commit, slot ownership and counters.
    pub fn reserve(&self, model: &ModelId) -> Result<Reservation, Error> {
        let mut state = self.inner.lock().expect("admission state poisoned");
        if !state.registry.accepting {
            state.outcomes.not_ready += 1;
            return Err(Error::NotReady);
        }
        let candidates = state.registry.candidates(model);
        if candidates.is_empty() {
            if state.registry.ready(model) {
                let rejected = state
                    .registry
                    .workers
                    .values_mut()
                    .filter(|w| &w.identity.model == model && w.state == WorkerState::Ready)
                    .min_by_key(|w| (w.inflight(), w.identity.id.clone()))
                    .unwrap();
                rejected.counters.rejected += 1;
                state.outcomes.server_busy += 1;
                return Err(Error::ServerBusy);
            }
            state.outcomes.not_ready += 1;
            return Err(Error::NotReady);
        }
        let (worker, credits) = routing::select(
            &candidates,
            self.policy,
            state.cursor.get(model),
            state.credits.get(model).unwrap_or(&HashMap::new()),
        )?;
        let id = state
            .next_id
            .checked_add(1)
            .ok_or_else(|| Error::Config("Reservation ID exhausted".into()))?;
        state.next_id = id;
        let w = state
            .registry
            .workers
            .get_mut(&worker)
            .expect("selected worker exists");
        let generation = w.generation;
        if w.active.len() < w.identity.max_sequences {
            w.active.insert(id);
        } else {
            w.queue.push_back(id);
        }
        state.cursor.insert(model.clone(), worker.clone());
        state.credits.insert(model.clone(), credits);
        state.outcomes.reserved += 1;
        Ok(Reservation {
            inner: Arc::clone(&self.inner),
            id,
            worker,
            generation,
            released: false,
            possible_dispatch: false,
        })
    }
    /// Apply Python's authoritative initial state before the native gateway accepts traffic.
    pub fn synchronize(&self, snapshot: &crate::control_protocol::Snapshot) -> Result<(), Error> {
        let mut state = self.inner.lock().expect("admission state poisoned");
        state.registry.accepting = false;
        if state.registry.workers.len() != snapshot.workers.len()
            || state.registry.workers.values().any(|w| w.inflight() != 0)
        {
            return Err(Error::Config(
                "Snapshot does not match a quiescent worker registry".into(),
            ));
        }
        for (id, incoming) in &snapshot.workers {
            let worker = state
                .registry
                .workers
                .get_mut(&WorkerId(id.clone()))
                .ok_or_else(|| Error::Config("Snapshot contains an unknown worker".into()))?;
            if worker.identity.model.0 != incoming.model {
                return Err(Error::Config("Snapshot model identity mismatch".into()));
            }
            let generation = crate::control_protocol::parse_counter(&incoming.generation, true)
                .ok_or_else(|| Error::Config("Snapshot generation is invalid".into()))?;
            worker.generation = Generation(generation);
            worker.accept_new = incoming.accept_new;
            worker.allow_accepted_dispatch = incoming.allow_accepted_dispatch;
            worker.state = match incoming.state.as_str() {
                "ready" if incoming.accept_new => WorkerState::Ready,
                "draining" => WorkerState::Draining,
                "starting" => WorkerState::Starting,
                "stopped" => WorkerState::Stopped,
                "cleanup_failed" => WorkerState::CleanupFailed,
                "unavailable" => WorkerState::Unavailable,
                _ => return Err(Error::Config("Snapshot lifecycle flags are invalid".into())),
            };
        }
        state.registry.accepting = true;
        Ok(())
    }
    /// Apply an ordered authoritative lifecycle update. Sequence gaps fail closed.
    pub fn apply_worker_event(
        &self,
        sequence: u64,
        expected_sequence: u64,
        worker_id: &str,
        incoming: &crate::control_protocol::WorkerSnapshot,
    ) -> Result<(), Error> {
        if sequence
            != expected_sequence
                .checked_add(1)
                .ok_or_else(|| Error::Config("Lifecycle sequence exhausted".into()))?
        {
            self.stop_accepting();
            return Err(Error::Config("Lifecycle event sequence gap".into()));
        }
        let mut state = self.inner.lock().expect("admission state poisoned");
        let worker = state
            .registry
            .workers
            .get_mut(&WorkerId(worker_id.to_owned()))
            .ok_or(Error::NotReady)?;
        let generation = crate::control_protocol::parse_counter(&incoming.generation, true)
            .ok_or_else(|| Error::Config("Lifecycle generation invalid".into()))?;
        if generation != worker.generation.0 {
            let expected_next = worker
                .generation
                .0
                .checked_add(1)
                .ok_or_else(|| Error::Config("Worker generation exhausted".into()))?;
            if generation != expected_next
                || !incoming.retired_generations.iter().any(|value| {
                    crate::control_protocol::parse_counter(value, true) == Some(worker.generation.0)
                })
            {
                state.registry.accepting = false;
                return Err(Error::StaleGeneration);
            }
            let old_generation = worker.generation;
            let next_state = match incoming.state.as_str() {
                "ready" => WorkerState::Ready,
                "draining" => WorkerState::Draining,
                "starting" => WorkerState::Starting,
                "stopped" => WorkerState::Stopped,
                "cleanup_failed" => WorkerState::CleanupFailed,
                "unavailable" => WorkerState::Unavailable,
                _ => return Err(Error::Config("Lifecycle state invalid".into())),
            };
            drop(state);
            self.advance_generation(&WorkerId(worker_id.to_owned()), old_generation)?;
            let mut state = self.inner.lock().expect("admission state poisoned");
            let worker = state
                .registry
                .workers
                .get_mut(&WorkerId(worker_id.to_owned()))
                .ok_or(Error::NotReady)?;
            worker.generation = Generation(generation);
            worker.accept_new = incoming.accept_new;
            worker.allow_accepted_dispatch = incoming.allow_accepted_dispatch;
            worker.state = next_state;
            return Ok(());
        }
        worker.accept_new = incoming.accept_new;
        worker.allow_accepted_dispatch = incoming.allow_accepted_dispatch;
        worker.state = match incoming.state.as_str() {
            "ready" => WorkerState::Ready,
            "draining" => WorkerState::Draining,
            "starting" => WorkerState::Starting,
            "stopped" => WorkerState::Stopped,
            "cleanup_failed" => WorkerState::CleanupFailed,
            "unavailable" => WorkerState::Unavailable,
            _ => return Err(Error::Config("Lifecycle state invalid".into())),
        };
        let notify: Vec<_> = if !worker.allow_accepted_dispatch
            || !matches!(worker.state, WorkerState::Ready | WorkerState::Draining)
        {
            worker
                .active
                .iter()
                .chain(worker.queue.iter())
                .copied()
                .collect()
        } else {
            Vec::new()
        };
        let wake = notify
            .into_iter()
            .filter_map(|id| state.waiters.remove(&id))
            .flat_map(HashMap::into_values)
            .collect();
        drop(state);
        wake_all(wake);
        Ok(())
    }
    /// Apply every socket event in wire order before processing the next command result.
    pub fn apply_control_events(
        &self,
        events: impl IntoIterator<Item = crate::control_protocol::LifecycleEvent>,
        last_sequence: &mut u64,
    ) -> Result<(), Error> {
        for event in events {
            let sequence = match crate::control_protocol::parse_counter(&event.sequence, false) {
                Some(sequence) => sequence,
                None => {
                    self.stop_accepting();
                    return Err(Error::Config("Lifecycle sequence invalid".into()));
                }
            };
            if let Err(error) =
                self.apply_worker_event(sequence, *last_sequence, &event.worker.id, &event.worker)
            {
                self.stop_accepting();
                return Err(error);
            }
            *last_sequence = sequence;
        }
        Ok(())
    }
    /// Caller supplies the generation observed before external health/lifecycle work.
    /// Repeated or stale updates cannot resurrect a worker or an old reservation.
    pub fn set_state(
        &self,
        worker: &WorkerId,
        expected: Generation,
        next: WorkerState,
    ) -> Result<(), Error> {
        let mut state = self.inner.lock().expect("admission state poisoned");
        let w = state
            .registry
            .workers
            .get_mut(worker)
            .ok_or(Error::NotReady)?;
        if w.generation != expected {
            return Err(Error::StaleGeneration);
        }
        if (next == WorkerState::Ready
            && !matches!(w.state, WorkerState::Starting | WorkerState::Ready))
            || (next == WorkerState::Starting && w.state != WorkerState::Starting)
        {
            return Err(Error::StaleGeneration);
        }
        w.state = next;
        w.accept_new = next == WorkerState::Ready;
        if next != WorkerState::Draining {
            w.allow_accepted_dispatch = next == WorkerState::Ready;
        }
        let mut notify = Vec::new();
        if !matches!(next, WorkerState::Ready | WorkerState::Draining) {
            while let Some(id) = w.queue.pop_front() {
                count(&mut w.counters, Outcome::Failed);
                notify.push(id);
            }
            notify.extend(w.active.iter().copied());
        }
        let wake = notify
            .into_iter()
            .filter_map(|id| state.waiters.remove(&id))
            .flat_map(HashMap::into_values)
            .collect();
        drop(state);
        wake_all(wake);
        Ok(())
    }
    /// Fences old leases and pending health results before a new worker generation becomes ready.
    pub fn advance_generation(
        &self,
        worker: &WorkerId,
        expected: Generation,
    ) -> Result<Generation, Error> {
        let mut state = self.inner.lock().expect("admission state poisoned");
        let w = state
            .registry
            .workers
            .get_mut(worker)
            .ok_or(Error::NotReady)?;
        if w.generation != expected {
            return Err(Error::StaleGeneration);
        }
        let next = Generation(
            w.generation
                .0
                .checked_add(1)
                .ok_or_else(|| Error::Config("Worker generation exhausted".into()))?,
        );
        let mut notify = Vec::new();
        for id in w.active.drain() {
            count(&mut w.counters, Outcome::Failed);
            notify.push(id);
        }
        while let Some(id) = w.queue.pop_front() {
            count(&mut w.counters, Outcome::Failed);
            notify.push(id);
        }
        w.state = WorkerState::Starting;
        w.generation = next;
        w.accept_new = false;
        w.allow_accepted_dispatch = false;
        let wake = notify
            .into_iter()
            .filter_map(|id| state.waiters.remove(&id))
            .flat_map(HashMap::into_values)
            .collect();
        drop(state);
        wake_all(wake);
        Ok(next)
    }
    pub fn stop_accepting(&self) {
        self.inner
            .lock()
            .expect("admission state poisoned")
            .registry
            .accepting = false;
    }
    pub fn snapshot(&self) -> (RegistrySnapshot, RoutingOutcomes) {
        let state = self.inner.lock().expect("admission state poisoned");
        (
            RegistrySnapshot(
                state
                    .registry
                    .workers
                    .iter()
                    .map(|(id, w)| {
                        (
                            id.clone(),
                            WorkerSnapshot {
                                state: w.state,
                                generation: w.generation,
                                active: w.active.len(),
                                queued: w.queue.len(),
                                queue_ids: w.queue.iter().copied().collect(),
                                counters: w.counters.clone(),
                            },
                        )
                    })
                    .collect(),
            ),
            state.outcomes.clone(),
        )
    }
    pub fn ready(&self, models: impl IntoIterator<Item = ModelId>) -> bool {
        self.inner
            .lock()
            .expect("admission state poisoned")
            .registry
            .readiness(models)
    }
}
#[derive(Debug, Clone)]
pub struct WorkerSnapshot {
    pub state: WorkerState,
    pub generation: Generation,
    pub active: usize,
    pub queued: usize,
    pub queue_ids: Vec<u64>,
    pub counters: Counters,
}
#[derive(Debug, Clone)]
pub struct RegistrySnapshot(pub HashMap<WorkerId, WorkerSnapshot>);
impl Reservation {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn worker(&self) -> &WorkerId {
        &self.worker
    }
    pub fn generation(&self) -> Generation {
        self.generation
    }
    /// Verify current generation, readiness and active membership immediately before forwarding.
    pub fn dispatchable(&self) -> Result<(), Error> {
        let state = self.inner.lock().expect("admission state poisoned");
        let w = state.registry.get(&self.worker).ok_or(Error::NotReady)?;
        if w.generation != self.generation {
            return Err(Error::StaleGeneration);
        }
        if self.released
            || !w.allow_accepted_dispatch
            || !matches!(w.state, WorkerState::Ready | WorkerState::Draining)
            || !w.active.contains(&self.id)
        {
            return Err(Error::NotReady);
        }
        Ok(())
    }
    /// Each concurrent future owns its own registration. Dropping a future removes only
    /// that registration; dropping/releasing the reservation wakes all remaining waiters.
    /// The future does not borrow the owner, so release may occur while it is pending.
    pub fn wait_ready(&self) -> impl Future<Output = Result<(), Error>> + Send + 'static {
        let mut waiting = Waiting {
            inner: Arc::clone(&self.inner),
            reservation: self.id,
            id: None,
        };
        let worker = self.worker.clone();
        let generation = self.generation;
        let released = self.released;
        async move {
            poll_fn(|cx| {
                // Waker implementations may run arbitrary code on clone or drop.
                let new_waker = cx.waker().clone();
                let mut state = waiting.inner.lock().expect("admission state poisoned");
                let result = match state.registry.get(&worker) {
                    None => Some(Err(Error::NotReady)),
                    Some(w) if w.generation != generation => Some(Err(Error::StaleGeneration)),
                    Some(_) if released => Some(Err(Error::NotReady)),
                    Some(w)
                        if !w.allow_accepted_dispatch
                            || !matches!(w.state, WorkerState::Ready | WorkerState::Draining) =>
                    {
                        Some(Err(Error::NotReady))
                    }
                    Some(w) if w.active.contains(&waiting.reservation) => Some(Ok(())),
                    Some(w) if !w.queue.contains(&waiting.reservation) => {
                        Some(Err(Error::NotReady))
                    }
                    Some(_) => None,
                };
                if let Some(result) = result {
                    drop(state);
                    drop(new_waker);
                    return Poll::Ready(result);
                }
                let id = if let Some(id) = waiting.id {
                    id
                } else {
                    let Some(id) = state.next_waiter.checked_add(1) else {
                        drop(state);
                        drop(new_waker);
                        return Poll::Ready(Err(Error::Config("Waiter ID exhausted".into())));
                    };
                    state.next_waiter = id;
                    waiting.id = Some(id);
                    id
                };
                let old = state
                    .waiters
                    .entry(waiting.reservation)
                    .or_default()
                    .insert(id, new_waker);
                drop(state);
                drop(old);
                Poll::Pending
            })
            .await
        }
    }
    /// Once dispatch may have occurred, only verified completion or generation retirement
    /// can recycle capacity; a canceled request alone does not prove upstream termination.
    pub fn mark_possible_dispatch(&mut self) -> Result<(), Error> {
        self.dispatchable()?;
        self.possible_dispatch = true;
        Ok(())
    }
    pub fn release_verified(&mut self, outcome: Outcome) -> bool {
        self.possible_dispatch = false;
        self.release(outcome)
    }
    pub fn release(&mut self, outcome: Outcome) -> bool {
        if self.released || self.possible_dispatch {
            return false;
        }
        self.released = true;
        let mut state = self.inner.lock().expect("admission state poisoned");
        let (finished, wake) = finish(&mut state, self.id, &self.worker, self.generation, outcome);
        drop(state);
        wake_all(wake);
        finished
    }
}
struct Waiting {
    inner: Arc<Mutex<State>>,
    reservation: u64,
    id: Option<u64>,
}
impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            let mut state = self.inner.lock().expect("admission state poisoned");
            let old = state
                .waiters
                .get_mut(&self.reservation)
                .and_then(|waiters| waiters.remove(&id));
            if state
                .waiters
                .get(&self.reservation)
                .is_some_and(HashMap::is_empty)
            {
                state.waiters.remove(&self.reservation);
            }
            drop(state);
            drop(old);
        }
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.release(Outcome::Canceled);
    }
}
