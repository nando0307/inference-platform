use crate::App;
use serde_json::json;
use std::time::Duration;
use tokio::task::JoinSet;

const COMPLETION_WINDOW: Duration = Duration::from_secs(30);
const SHUTDOWN_BUDGET: Duration = Duration::from_secs(60);

pub async fn shutdown(
    app: &App,
    connections: &mut JoinSet<()>,
) -> Result<(), Box<dyn std::error::Error>> {
    app.shutting_down
        .store(true, std::sync::atomic::Ordering::Release);
    app.admission.stop_accepting();
    let started = tokio::time::Instant::now();
    let deadline = started + SHUTDOWN_BUDGET;
    let completion_deadline = started + COMPLETION_WINDOW;
    while !connections.is_empty() && tokio::time::Instant::now() < completion_deadline {
        if tokio::time::timeout_at(completion_deadline, connections.join_next())
            .await
            .is_err()
        {
            break;
        }
    }

    let snapshot = app.admission.snapshot().0;
    for (worker, state) in snapshot.0 {
        if state.active + state.queued == 0 {
            continue;
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err("gateway shutdown cleanup exceeded its deadline".into());
        }
        let command = app.control.command(
            "retire",
            json!({"worker":worker.0,"generation":state.generation.0.to_string()}),
        );
        match tokio::time::timeout(remaining, command).await {
            Ok(Ok(reply))
                if reply.get("status").and_then(serde_json::Value::as_str) == Some("retired") => {}
            _ => return Err("gateway worker retirement could not be proven".into()),
        }
    }

    if !app.uncertain.lock().await.is_empty() {
        return Err("gateway shutdown left uncertain request ownership".into());
    }
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Err("gateway shutdown cleanup exceeded its deadline".into());
    }
    match tokio::time::timeout(remaining, app.control.command("close", json!({}))).await {
        Ok(Ok(reply))
            if reply.get("status").and_then(serde_json::Value::as_str) == Some("closed") =>
        {
            Ok(())
        }
        _ => Err("gateway control session did not close cleanly".into()),
    }
}
