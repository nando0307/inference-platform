use rust_control_plane::{
    admission::{Admission, Outcome},
    config::{ServingConfig, SMALL},
    control_protocol::WorkerSnapshot,
    error::Error,
    identity::{Generation, ModelId, WorkerId, WorkerIdentity, WorkerState},
    routing::Policy,
};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier,
    },
    task::{Context, Poll, Wake, Waker},
};

fn admission() -> Admission {
    let config = ServingConfig::load(format!(
        "{}/../configs/serving-d.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let mut worker = WorkerIdentity::from_config(&config.workers[0], 8);
    worker.max_sequences = 1;
    let a = Admission::new([worker], Policy::LeastInflight).unwrap();
    a.set_state(
        &WorkerId("small-0".into()),
        Generation(0),
        WorkerState::Ready,
    )
    .unwrap();
    a
}
fn reserve(a: &Admission) -> rust_control_plane::admission::Reservation {
    a.reserve(&ModelId(SMALL.into())).unwrap()
}
fn snapshot(a: &Admission) -> rust_control_plane::admission::WorkerSnapshot {
    a.snapshot().0 .0[&WorkerId("small-0".into())].clone()
}
fn poll<F: Future>(mut future: Pin<&mut F>, waker: &Waker) -> Poll<F::Output> {
    future.as_mut().poll(&mut Context::from_waker(waker))
}
#[derive(Default)]
struct Count(AtomicUsize);
impl Wake for Count {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}
fn counter() -> (Arc<Count>, Waker) {
    let count = Arc::new(Count::default());
    (count.clone(), Waker::from(count))
}
fn wakes(count: &Count) -> usize {
    count.0.load(Ordering::SeqCst)
}

#[test]
fn promotion_before_registration_and_registered_promotion() {
    let a = admission();
    let mut active = reserve(&a);
    let queued = reserve(&a);
    assert!(active.release(Outcome::Completed));
    let (count, waker) = counter();
    let mut wait = Box::pin(queued.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Ready(Ok(())));
    assert_eq!(wakes(&count), 0);

    let next = reserve(&a);
    let mut pending = Box::pin(next.wait_ready());
    assert_eq!(poll(pending.as_mut(), &waker), Poll::Pending);
    drop(queued);
    assert_eq!(wakes(&count), 1);
    assert_eq!(poll(pending.as_mut(), &waker), Poll::Ready(Ok(())));
}

#[test]
fn lifecycle_revocation_wakes_fifo_without_releasing_uncertain_capacity() {
    let a = admission();
    let mut active = reserve(&a);
    active.mark_possible_dispatch().unwrap();
    let queued = reserve(&a);
    let (count, waker) = counter();
    let mut wait = Box::pin(queued.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    let revoked = WorkerSnapshot {
        id: "small-0".into(),
        model: SMALL.into(),
        generation: "0".into(),
        state: "ready".into(),
        accept_new: false,
        allow_accepted_dispatch: false,
        quarantined: true,
        retired_generations: Vec::new(),
    };
    a.apply_worker_event(1, 0, "small-0", &revoked).unwrap();
    assert_eq!(wakes(&count), 1);
    assert_eq!(
        poll(wait.as_mut(), &waker),
        Poll::Ready(Err(Error::NotReady))
    );
    assert!(!active.release(Outcome::Canceled));
    assert_eq!((snapshot(&a).active, snapshot(&a).queued), (1, 1));
    a.advance_generation(&WorkerId("small-0".into()), Generation(0))
        .unwrap();
    assert_eq!((snapshot(&a).active, snapshot(&a).queued), (0, 0));
}

#[test]
fn promotion_concurrent_with_registration_has_no_lost_wakeup() {
    for _ in 0..64 {
        let a = admission();
        let mut active = reserve(&a);
        let queued = reserve(&a);
        let mut wait = Box::pin(queued.wait_ready());
        let (count, waker) = counter();
        let barrier = Arc::new(Barrier::new(2));
        let thread_barrier = barrier.clone();
        let thread = std::thread::spawn(move || {
            thread_barrier.wait();
            active.release(Outcome::Completed)
        });
        barrier.wait();
        let first = poll(wait.as_mut(), &waker);
        assert!(thread.join().unwrap());
        assert!(first == Poll::Pending || first == Poll::Ready(Ok(())));
        if first == Poll::Pending {
            assert_eq!(wakes(&count), 1);
            assert_eq!(poll(wait.as_mut(), &waker), Poll::Ready(Ok(())));
        }
    }
}

#[test]
fn cancel_waiting_future_keeps_reservation_queued_until_owner_releases() {
    let a = admission();
    let mut active = reserve(&a);
    let mut queued = reserve(&a);
    let (count, waker) = counter();
    let weak = Arc::downgrade(&count);
    let mut wait = Box::pin(queued.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    drop(waker);
    drop(count);
    drop(wait);
    assert!(weak.upgrade().is_none());
    assert_eq!((snapshot(&a).active, snapshot(&a).queued), (1, 1));
    assert!(queued.release(Outcome::Canceled));
    assert!(active.release(Outcome::Completed));
    assert_eq!(
        (
            snapshot(&a).active,
            snapshot(&a).queued,
            snapshot(&a).counters.canceled
        ),
        (0, 0, 1)
    );
}

#[test]
fn cancellation_and_promotion_in_both_orders() {
    // Cancellation wins: the polled waiter is removed before promotion.
    let a = admission();
    let mut active = reserve(&a);
    let mut queued = reserve(&a);
    let (count, waker) = counter();
    let mut wait = Box::pin(queued.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    let barrier = Arc::new(Barrier::new(2));
    let thread_barrier = barrier.clone();
    let thread = std::thread::spawn(move || {
        thread_barrier.wait();
        active.release(Outcome::Completed)
    });
    drop(wait);
    barrier.wait();
    assert!(thread.join().unwrap());
    assert_eq!(wakes(&count), 0);
    assert!(queued.release(Outcome::Canceled));
    let w = snapshot(&a);
    assert_eq!(
        (
            w.active,
            w.queued,
            w.counters.completed,
            w.counters.canceled
        ),
        (0, 0, 1, 1)
    );

    // Promotion wins: cancellation drops only the future, not its reservation.
    let a = admission();
    let mut active = reserve(&a);
    let mut queued = reserve(&a);
    let (count, waker) = counter();
    let mut wait = Box::pin(queued.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    let barrier = Arc::new(Barrier::new(2));
    let thread_barrier = barrier.clone();
    let thread = std::thread::spawn(move || {
        thread_barrier.wait();
        active.release(Outcome::Completed)
    });
    barrier.wait();
    assert!(thread.join().unwrap());
    assert_eq!(wakes(&count), 1);
    drop(wait);
    let mut ready = Box::pin(queued.wait_ready());
    assert_eq!(poll(ready.as_mut(), &waker), Poll::Ready(Ok(())));
    assert!(queued.release(Outcome::Completed));
    let w = snapshot(&a);
    assert_eq!((w.active, w.queued, w.counters.completed), (0, 0, 2));
}

#[test]
fn concurrent_waiters_are_independent_and_both_wake() {
    let a = admission();
    let mut active = reserve(&a);
    let queued = reserve(&a);
    let (first_count, first_waker) = counter();
    let (second_count, second_waker) = counter();
    let mut first = Box::pin(queued.wait_ready());
    let mut second = Box::pin(queued.wait_ready());
    assert_eq!(poll(first.as_mut(), &first_waker), Poll::Pending);
    assert_eq!(poll(second.as_mut(), &second_waker), Poll::Pending);
    assert!(active.release(Outcome::Completed));
    assert_eq!((wakes(&first_count), wakes(&second_count)), (1, 1));
    assert_eq!(poll(first.as_mut(), &first_waker), Poll::Ready(Ok(())));
    assert_eq!(poll(second.as_mut(), &second_waker), Poll::Ready(Ok(())));
}

#[test]
fn waiter_replacement_and_cleanup_do_not_drop_other_waiters() {
    let a = admission();
    let mut active = reserve(&a);
    let queued = reserve(&a);
    let (old_count, old_waker) = counter();
    let (replacement_count, replacement_waker) = counter();
    let (other_count, other_waker) = counter();
    let old_weak = Arc::downgrade(&old_count);
    let other_weak = Arc::downgrade(&other_count);
    let mut first = Box::pin(queued.wait_ready());
    let mut other = Box::pin(queued.wait_ready());
    assert_eq!(poll(first.as_mut(), &old_waker), Poll::Pending);
    assert_eq!(poll(other.as_mut(), &other_waker), Poll::Pending);
    assert_eq!(poll(first.as_mut(), &replacement_waker), Poll::Pending);
    drop(old_waker);
    drop(old_count);
    assert!(old_weak.upgrade().is_none());
    drop(other_waker);
    drop(other_count);
    drop(other);
    assert!(other_weak.upgrade().is_none());
    assert!(active.release(Outcome::Completed));
    assert_eq!(wakes(&replacement_count), 1);
    assert_eq!(
        poll(first.as_mut(), &replacement_waker),
        Poll::Ready(Ok(()))
    );
}

#[test]
fn generation_and_state_invalidation_wake_without_resurrection() {
    for advance in [false, true] {
        let a = admission();
        let active = reserve(&a);
        let queued = reserve(&a);
        let (count, waker) = counter();
        let mut wait = Box::pin(queued.wait_ready());
        assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
        if advance {
            a.advance_generation(&WorkerId("small-0".into()), Generation(0))
                .unwrap();
            assert_eq!(
                poll(wait.as_mut(), &waker),
                Poll::Ready(Err(Error::StaleGeneration))
            );
            assert_eq!(active.dispatchable(), Err(Error::StaleGeneration));
        } else {
            a.set_state(
                &WorkerId("small-0".into()),
                Generation(0),
                WorkerState::Unavailable,
            )
            .unwrap();
            assert_eq!(
                poll(wait.as_mut(), &waker),
                Poll::Ready(Err(Error::NotReady))
            );
        }
        assert_eq!(wakes(&count), 1);
        drop(active);
        drop(queued);
        assert_eq!(
            (
                snapshot(&a).active,
                snapshot(&a).queued,
                snapshot(&a).counters.failed
            ),
            (0, 0, if advance { 2 } else { 1 })
        );
    }
}

#[test]
fn reservation_release_wakes_waiters_even_if_future_survives_owner() {
    let a = admission();
    let active = reserve(&a);
    let mut queued = reserve(&a);
    let (count, waker) = counter();
    let mut wait = Box::pin(queued.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    assert!(queued.release(Outcome::Canceled));
    drop(queued);
    assert_eq!(wakes(&count), 1);
    assert_eq!(
        poll(wait.as_mut(), &waker),
        Poll::Ready(Err(Error::NotReady))
    );
    drop(active);
    assert_eq!(
        (snapshot(&a).counters.canceled, snapshot(&a).active),
        (2, 0)
    );
}

#[test]
fn repeated_polling_and_spurious_wakes_replace_one_registration() {
    let a = admission();
    let mut active = reserve(&a);
    let queued = reserve(&a);
    let (count, waker) = counter();
    let mut wait = Box::pin(queued.wait_ready());
    for _ in 0..10 {
        waker.wake_by_ref(); // Spurious scheduler wake, not a promotion.
        assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    }
    assert!(active.release(Outcome::Completed));
    assert_eq!(wakes(&count), 11); // One registration, not ten.
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Ready(Ok(())));
}

#[test]
fn concurrent_contention_conserves_slots_and_terminal_outcomes() {
    let a = admission();
    let barrier = Arc::new(Barrier::new(24));
    let tasks: Vec<_> = (0..24)
        .map(|_| {
            let a = a.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                a.reserve(&ModelId(SMALL.into()))
            })
        })
        .collect();
    let mut owners: Vec<_> = tasks
        .into_iter()
        .filter_map(|t| t.join().unwrap().ok())
        .collect();
    assert_eq!(owners.len(), 9);
    assert_eq!((snapshot(&a).active, snapshot(&a).queued), (1, 8));
    owners.sort_by_key(|owner| owner.id());
    for mut owner in owners {
        let mut wait = Box::pin(owner.wait_ready());
        let (_, waker) = counter();
        assert_eq!(poll(wait.as_mut(), &waker), Poll::Ready(Ok(())));
        drop(wait);
        assert!(owner.release(Outcome::Completed));
        assert!(!owner.release(Outcome::Failed));
    }
    let w = snapshot(&a);
    assert_eq!(
        (
            w.active,
            w.queued,
            w.counters.completed,
            w.counters.rejected
        ),
        (0, 0, 9, 15)
    );
}

struct Reentrant(Admission);
impl Wake for Reentrant {
    fn wake(self: Arc<Self>) {
        let _ = self.0.snapshot();
    }
}
impl Drop for Reentrant {
    fn drop(&mut self) {
        let _ = self.0.snapshot();
    }
}
#[test]
fn wake_and_waker_drop_are_outside_admission_lock() {
    let a = admission();
    let mut active = reserve(&a);
    let queued = reserve(&a);
    let waker = Waker::from(Arc::new(Reentrant(a.clone())));
    let mut wait = Box::pin(queued.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    drop(waker);
    assert!(active.release(Outcome::Completed));
    assert_eq!(
        poll(wait.as_mut(), &Waker::from(Arc::new(Reentrant(a.clone())))),
        Poll::Ready(Ok(()))
    );

    let active = reserve(&a);
    let pending = reserve(&a);
    let waker = Waker::from(Arc::new(Reentrant(a.clone())));
    let mut wait = Box::pin(pending.wait_ready());
    assert_eq!(poll(wait.as_mut(), &waker), Poll::Pending);
    drop(waker);
    drop(wait); // The last Waker reference is dropped during cleanup.
    drop(active);
}

#[test]
fn possible_dispatch_retains_capacity_until_verified_or_retired() {
    let a = admission();
    let mut active = reserve(&a);
    active.mark_possible_dispatch().unwrap();
    assert!(!active.release(Outcome::Canceled));
    drop(active);
    assert_eq!(
        (snapshot(&a).active, snapshot(&a).counters.canceled),
        (1, 0)
    );
    a.advance_generation(&WorkerId("small-0".into()), Generation(0))
        .unwrap();
    assert_eq!((snapshot(&a).active, snapshot(&a).counters.failed), (0, 1));
    a.set_state(
        &WorkerId("small-0".into()),
        Generation(1),
        WorkerState::Ready,
    )
    .unwrap();
    let mut verified = reserve(&a);
    verified.mark_possible_dispatch().unwrap();
    assert!(verified.release_verified(Outcome::Completed));
    assert!(!verified.release_verified(Outcome::Failed));
    assert_eq!(
        (snapshot(&a).active, snapshot(&a).counters.completed),
        (0, 1)
    );
}
