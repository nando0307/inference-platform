use rust_control_plane::{
    admission::{Admission, Outcome},
    config::ServingConfig,
    control_protocol::{Snapshot, WorkerSnapshot},
    error::Error,
    identity::{Generation, ModelId, WorkerId, WorkerIdentity, WorkerState},
    routing::Policy,
};
use std::collections::BTreeMap;

fn snapshot(generation: &str, state: &str, accept_new: bool, allow_dispatch: bool) -> Snapshot {
    let config = ServingConfig::load(format!(
        "{}/../configs/serving-d.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let workers = config
        .workers
        .iter()
        .map(|worker| {
            let small = worker.id == "small-0";
            let row = WorkerSnapshot {
                id: worker.id.clone(),
                model: worker.model.clone(),
                generation: if small { generation } else { "0" }.into(),
                state: if small { state } else { "ready" }.into(),
                accept_new: if small { accept_new } else { true },
                allow_accepted_dispatch: if small { allow_dispatch } else { true },
                quarantined: false,
                retired_generations: Vec::new(),
            };
            (worker.id.clone(), row)
        })
        .collect::<BTreeMap<_, _>>();
    Snapshot {
        sequence: "0".into(),
        workers,
    }
}

fn admission() -> Admission {
    let config = ServingConfig::load(format!(
        "{}/../configs/serving-d.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let identities = config
        .workers
        .iter()
        .map(|worker| WorkerIdentity::from_config(worker, config.queue_capacity_per_worker));
    Admission::new_unsynchronized(identities, Policy::LeastInflight).unwrap()
}

#[test]
fn retirement_event_clears_uncertain_capacity_only_after_generation_proof() {
    let a = admission();
    let initial = snapshot("4", "ready", true, true);
    assert_eq!(
        a.reserve(&ModelId(initial.workers["small-0"].model.clone()))
            .unwrap_err(),
        Error::NotReady
    );
    a.synchronize(&initial).unwrap();
    let mut reservation = a
        .reserve(&ModelId(initial.workers["small-0"].model.clone()))
        .unwrap();
    reservation.mark_possible_dispatch().unwrap();

    let mut retired = initial.workers["small-0"].clone();
    retired.generation = "5".into();
    retired.state = "stopped".into();
    retired.accept_new = false;
    retired.allow_accepted_dispatch = false;
    retired.retired_generations = vec!["4".into()];
    let event = rust_control_plane::control_protocol::LifecycleEvent {
        kind: "event".into(),
        session: "0123456789abcdef0123456789abcdef".into(),
        epoch: "1123456789abcdef0123456789abcdef".into(),
        fence: "1".into(),
        sequence: "1".into(),
        worker: retired,
    };
    let mut last_sequence = 0;
    a.apply_control_events([event], &mut last_sequence).unwrap();
    assert_eq!(last_sequence, 1);
    assert_eq!(reservation.dispatchable(), Err(Error::StaleGeneration));
    let (state, _) = a.snapshot();
    let row = &state.0[&WorkerId("small-0".into())];
    assert_eq!(row.generation, Generation(5));
    assert_eq!(row.state, WorkerState::Stopped);
    assert_eq!((row.active, row.queued, row.counters.failed), (0, 0, 1));

    assert!(a
        .set_state(
            &WorkerId("small-0".into()),
            Generation(5),
            WorkerState::Ready
        )
        .is_err());
    assert_eq!(
        a.reserve(&ModelId(initial.workers["small-0"].model.clone()))
            .unwrap_err(),
        Error::NotReady
    );
    assert!(!reservation.release(Outcome::Completed));
}

#[test]
fn revocation_after_authorization_prevents_dispatch() {
    let a = admission();
    let initial = snapshot("0", "ready", true, true);
    a.synchronize(&initial).unwrap();
    let mut reservation = a
        .reserve(&ModelId(initial.workers["small-0"].model.clone()))
        .unwrap();
    reservation.mark_possible_dispatch().unwrap();
    let mut revoked = initial.workers["small-0"].clone();
    revoked.allow_accepted_dispatch = false;
    revoked.accept_new = false;
    a.apply_worker_event(1, 0, "small-0", &revoked).unwrap();
    assert_eq!(reservation.dispatchable(), Err(Error::NotReady));
    assert!(!reservation.release(Outcome::Completed));
}

#[test]
fn event_sequence_gap_fences_new_admission() {
    let a = admission();
    let initial = snapshot("0", "ready", true, true);
    a.synchronize(&initial).unwrap();
    let row = initial.workers["small-0"].clone();
    assert!(a.apply_worker_event(2, 0, "small-0", &row).is_err());
    assert_eq!(a.reserve(&ModelId(row.model)).unwrap_err(), Error::NotReady);
}
