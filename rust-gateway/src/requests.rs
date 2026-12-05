use rand::RngCore;
use rust_control_plane::admission::{Outcome, Reservation};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Reserved,
    Pinned,
    Preparing,
    Waiting,
    PossibleDispatch,
    Authorized,
    ReadingUpstream,
    Completing,
    Settled,
    Uncertain,
}

pub struct RequestOwner {
    pub id: String,
    pub phase: Phase,
    pub admitted: Instant,
    pub deadline: Instant,
    pub reservation: Option<Reservation>,
    pub worker: String,
    pub generation: u64,
    pub client_disconnected: bool,
    pub verified_prompt_tokens: u64,
    pub verified_completion_tokens: u64,
    pub queue_wait_ms: u64,
}
impl RequestOwner {
    pub fn new(id: String, reservation: Reservation, worker: String, generation: u64) -> Self {
        let admitted = Instant::now();
        Self {
            id,
            phase: Phase::Reserved,
            admitted,
            deadline: admitted + std::time::Duration::from_secs(120),
            reservation: Some(reservation),
            worker,
            generation,
            client_disconnected: false,
            verified_prompt_tokens: 0,
            verified_completion_tokens: 0,
            queue_wait_ms: 0,
        }
    }
    pub fn release_unexecuted(&mut self, outcome: Outcome) -> bool {
        self.phase = Phase::Settled;
        self.reservation
            .as_mut()
            .is_some_and(|r| r.release(outcome))
    }
    pub fn release_verified(&mut self) -> bool {
        self.phase = Phase::Settled;
        self.reservation
            .as_mut()
            .is_some_and(|r| r.release_verified(Outcome::Completed))
    }
    pub fn make_uncertain(&mut self) -> Option<Reservation> {
        self.phase = Phase::Uncertain;
        self.reservation.take()
    }
}
pub fn request_id() -> String {
    let mut bytes = [0u8; 16];
    rand::rng().fill_bytes(&mut bytes);
    hex::encode(bytes)
}
