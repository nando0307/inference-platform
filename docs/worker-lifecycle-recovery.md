# Local worker lifecycle recovery

Local managers exclusively lock every configured physical GPU UUID, in sorted order.
Worker names, endpoint ports, host aliases, and the membership of a pool do not change
that resource identity. Disjoint GPUs can run independently. Managers sharing a GPU
must use the same persistent `XDG_STATE_HOME` directory and the same service account.

Version 2 journals are per GPU and record each armed worker generation and its
process-group ID. A start is armed durably before spawning. Startup remains blocked
while any prior group is present, inaccessible, or unknown, including a crash between
arming and recording the process ID. Do not delete unresolved journals to unblock
startup. Recovery checks group absence; it does not kill a PID from an old journal.

Upgrade with all old manager binaries stopped. Version 1 journals lack resource
identity, so the new manager conservatively checks all legacy journals and lock files
in the state directory. A held legacy lock or unresolved legacy group blocks startup,
even for otherwise disjoint GPUs. A legacy journal is removed only after every recorded
group is proven absent. Mixed old and new manager versions are unsupported because
old binaries do not honor the new resource locks.

Health loss fences dispatch and cancels native requests before waiting for cleanup.
An alive but unhealthy worker is drained. Native-only leader death does not trigger
an eager stop; explicit shutdown still finalizes its engine. Lifecycle-pinned work
requires independent group proof or a completed stop contract for custom engines.
Cleanup failures remain quarantined and subsequent health-loop probes retry them.
Waiters share the manager-owned stop task, which survives timeout and caller
cancellation, including when physical cleanup runs in a thread.

Shutdown reports current cleanup failures separately from historical incomplete
drain/preparation. A transient stop failure can be retried. A bounded preparation
or request-drain failure remains in the shutdown verdict even after the work settles.
Once current cleanup is proven, the resource locks can be released while that
historical failure remains visible. A successful drain is cached for its retired
generation; workers are not restarted automatically.
