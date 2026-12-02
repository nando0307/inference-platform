use num_bigint::{BigInt, BigUint};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rust_control_plane::identity::WorkerId;
use rust_control_plane::routing::{self, Candidate, Policy};
use std::collections::{HashMap, HashSet};

type Selection = (String, HashMap<String, BigInt>);

/// Copy inputs into Rust-owned values. The core selector has no Python callbacks
/// or persistent state. Keep the GIL: this is a synchronous admission decision.
#[pyfunction]
#[pyo3(signature = (candidates, policy, cursor, credits))]
fn select(
    candidates: Vec<(String, usize, usize, BigUint)>,
    policy: &str,
    cursor: Option<String>,
    credits: HashMap<String, BigInt>,
) -> PyResult<Selection> {
    let policy = Policy::try_from(policy).map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let mut seen = HashSet::new();
    let mut view = Vec::with_capacity(candidates.len());
    for (id, inflight, queued, weight) in candidates {
        if !seen.insert(id.clone()) || weight == BigUint::default() {
            return Err(PyValueError::new_err(
                "IDs must be unique and weights positive",
            ));
        }
        view.push(Candidate {
            id: WorkerId(id),
            inflight,
            queued,
            weight,
        });
    }
    let cursor = cursor.map(WorkerId);
    let credits = credits
        .into_iter()
        .map(|(id, value)| (WorkerId(id), value))
        .collect();
    // Unexpected core panics become ordinary exceptions, never PanicException.
    std::panic::catch_unwind(|| routing::select(&view, policy, cursor.as_ref(), &credits))
        .map_err(|_| PyRuntimeError::new_err("Rust routing selector panicked"))?
        .map(|(id, next)| {
            (
                id.0,
                next.into_iter().map(|(id, value)| (id.0, value)).collect(),
            )
        })
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(select, module)?)
}
