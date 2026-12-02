"""Optional native selector, with conversion included in every call."""

from ._native import select as select_tuples


def select(candidates, policy, cursor, credits):
    return select_tuples(
        [(item.id, item.inflight, item.queued, item.weight) for item in candidates],
        policy, cursor, credits,
    )
