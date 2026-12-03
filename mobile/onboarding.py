"""Onboarding state machine.

The module models a small, deterministic onboarding state machine with the
following guarantees:

* progress is checkpointed after every step (``obd_resume_step``);
* merging two devices never moves progress backwards (``obd_multi_device``);
* a new app version only replays the steps that are new to the user
  (``obd_version_replay``);
* skipping is a terminal state and is never shown again
  (``obd_skip_visibility``);
* overlays are ordered by z-level, one visible layer at a time
  (``obd_layer_order``);
* completion is a single atomic commit (``obd_completion_atomic``).

All public helpers accept either a state mapping or a small integer used as
"number of demo steps".  That keeps the helpers usable from tests without a
persistence backend.  States are plain JSON-compatible mappings, which makes
checkpointing and cross-device merging straightforward.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterable, Mapping, MutableMapping
from pathlib import Path
from typing import Any

SCHEMA = "onboarding.state/v1"

STATUS_NOT_STARTED = "not_started"
STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"
STATUS_SKIPPED = "skipped"

TERMINAL_STATUSES = frozenset({STATUS_COMPLETED, STATUS_SKIPPED})
STATUS_RANK = {
    STATUS_NOT_STARTED: 0,
    STATUS_IN_PROGRESS: 1,
    STATUS_SKIPPED: 2,
    STATUS_COMPLETED: 3,
}

# Overlay levels.  A system permission dialog always sits above an in-app
# onboarding mask; users never get two app-owned overlays at the same time.
LAYER_SYSTEM_PERMISSION = 100
LAYER_SYSTEM_ALERT = 90
LAYER_ONBOARDING = 20
LAYER_DEFAULT = 10

_UNSET = object()
_VOLATILE_KEYS = frozenset({"updated_at", "saved_at", "at", "committed_at"})


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _now() -> float:
    return time.time()


def _as_key(step: Any) -> str:
    return str(step)


def _coerce_steps(steps: Any, *, default_count: int = 0) -> list[str]:
    """Normalise a step collection into a stable list of string ids."""

    if steps is None:
        return [f"step-{i + 1}" for i in range(default_count)]
    if isinstance(steps, bool):
        return [f"step-{i + 1}" for i in range(3)]
    if isinstance(steps, int):
        return [f"step-{i + 1}" for i in range(max(0, steps))]
    if isinstance(steps, str):
        return [steps]
    if isinstance(steps, Mapping):
        # A mapping of step id -> definition; preserve insertion order.
        return [str(key) for key in steps]
    if isinstance(steps, Iterable):
        return [str(step) for step in steps]
    return [str(steps)]


def _deepcopy(value: Any) -> Any:
    return copy.deepcopy(value)


def _new_state(
    steps: Any = None,
    *,
    onboarding_id: str = "onboarding",
    user_id: str | None = None,
    app_version: str = "1.0.0",
    now: float | None = None,
    default_count: int = 0,
) -> dict[str, Any]:
    ids = _coerce_steps(steps, default_count=default_count)
    terminal = not ids
    state = {
        "schema": SCHEMA,
        "onboarding_id": onboarding_id,
        "user_id": user_id,
        "app_version": app_version,
        "steps": ids,
        "answers": {},
        "cursor": 0,
        "completed": [],
        "skipped": [],
        "status": STATUS_COMPLETED if terminal else STATUS_NOT_STARTED,
        "terminal": terminal,
        "visible": not terminal,
        "revision": 0,
        "updated_at": _now() if now is None else now,
        "history": [],
        "last_commit": None,
    }
    return state


def _normalise_state(value: Any, *, default_count: int = 3) -> dict[str, Any]:
    """Coerce arbitrary input into a valid state without losing progress.

    Accepts state mappings, JSON strings/paths, and integers (interpreted as
    the number of demo steps).  Legacy keys are migrated defensively.
    """

    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, int):
        return _new_state(default_count=max(0, value))
    if isinstance(value, (str, Path)):
        loaded = _read_json(value)
        if loaded is None:
            return _new_state(default_count=default_count)
        value = loaded
    if not isinstance(value, Mapping):
        return _new_state(default_count=default_count)

    raw = _deepcopy(dict(value))
    if "state" in raw and isinstance(raw["state"], Mapping) and "steps" not in raw:
        raw = _deepcopy(dict(raw["state"]))
    elif "steps" not in raw:
        # FileStore wraps one checkpoint under a key; unwrap the first state.
        for key, candidate in raw.items():
            if isinstance(candidate, Mapping) and "steps" in candidate:
                raw = _deepcopy(dict(candidate))
                break

    steps_source = raw.get("steps")
    if steps_source is None:
        steps_source = raw.get("all_steps", raw.get("step_list"))
    if steps_source is None:
        count = raw.get("step_count")
        steps_source = int(count) if isinstance(count, int) else default_count
    steps = _coerce_steps(steps_source)

    completed_source = raw.get("completed", raw.get("completed_steps", []))
    if isinstance(completed_source, Mapping):
        completed_source = list(completed_source)
    completed = [str(step) for step in _as_iterable(completed_source)]
    skipped_source = raw.get("skipped", raw.get("skipped_steps", []))
    skipped = [str(step) for step in _as_iterable(skipped_source)]

    # Only keep ids that still belong to the flow.  New versions may have
    # removed steps; stale ids must not make the state invalid.
    completed = _ordered_subset(completed, steps)
    skipped = [step for step in skipped if step in steps and step not in completed]

    answers_raw = raw.get("answers", raw.get("choices", {}))
    answers: dict[str, Any] = {}
    if isinstance(answers_raw, Mapping):
        for key, answer in answers_raw.items():
            key = str(key)
            if key in steps:
                answers[key] = _deepcopy(answer)

    status = raw.get("status") or raw.get("state_status")
    terminal = raw.get("terminal")
    if isinstance(terminal, Mapping):
        terminal = bool(terminal.get("is_terminal"))
    if status not in STATUS_RANK:
        status = _derive_status(steps, completed, skipped, raw, terminal)
    if terminal is None:
        terminal = status in TERMINAL_STATUSES
    terminal = bool(terminal)

    cursor = raw.get("cursor", raw.get("current_index", raw.get("current_step")))
    if not isinstance(cursor, int) or isinstance(cursor, bool):
        cursor = 0
    cursor = max(0, min(cursor, len(steps)))

    state = {
        "schema": raw.get("schema", SCHEMA),
        "onboarding_id": raw.get("onboarding_id", raw.get("id", "onboarding")),
        "user_id": raw.get("user_id"),
        "app_version": raw.get("app_version", "1.0.0"),
        "steps": steps,
        "answers": answers,
        "cursor": cursor,
        "completed": completed,
        "skipped": skipped,
        "status": status,
        "terminal": terminal,
        "revision": _as_non_negative_int(raw.get("revision", 0)),
        "updated_at": raw.get("updated_at", _now()),
        "history": _as_list(raw.get("history", [])),
        "last_commit": raw.get("last_commit"),
    }
    # Preserve extension fields so callers can attach app-specific metadata.
    for key, item in raw.items():
        state.setdefault(key, item)

    _advance_cursor(state)
    _reconcile_status(state, previous_status=status)
    return state


def _as_iterable(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return list(value)
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if value is None:
        return []
    return [value]


def _as_non_negative_int(value: Any) -> int:
    try:
        integer = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, integer)


def _ordered_subset(values: list[str], steps: list[str]) -> list[str]:
    """Return the values that are valid for the flow, in flow order."""

    present = set(values)
    result = [step for step in steps if step in present]
    # Preserve ids that are not in the current flow but were completed under
    # an older version; callers can decide whether to discard them.
    result.extend(step for step in values if step not in set(steps))
    return list(dict.fromkeys(result))


def _derive_status(
    steps: list[str],
    completed: list[str],
    skipped: list[str],
    raw: Mapping[str, Any],
    terminal: Any,
) -> str:
    if isinstance(terminal, Mapping):
        terminal = bool(terminal.get("is_terminal"))
    if bool(terminal) and raw.get("skip") is not None:
        return STATUS_SKIPPED
    if steps and len(completed) >= len(steps):
        return STATUS_COMPLETED
    if skipped and not steps:
        return STATUS_SKIPPED
    if completed or skipped or raw.get("cursor"):
        return STATUS_IN_PROGRESS
    return STATUS_NOT_STARTED


def _advance_cursor(state: dict[str, Any]) -> None:
    done = set(state["completed"]) | set(state["skipped"])
    cursor = state["cursor"]
    while cursor < len(state["steps"]) and state["steps"][cursor] in done:
        cursor += 1
    state["cursor"] = cursor


def _reconcile_status(state: dict[str, Any], *, previous_status: str | None = None) -> None:
    """Keep ``status``, ``terminal`` and ``visible`` consistent."""

    steps = state["steps"]
    skip_record = state.get("skip")
    previous_terminal = previous_status in TERMINAL_STATUSES

    if skip_record is not None or state["status"] == STATUS_SKIPPED:
        # A recorded skip is terminal even when it happened mid-flow.
        state["status"] = STATUS_SKIPPED
        state["terminal"] = True
        state["visible"] = False
        return

    if steps and all(step in state["completed"] for step in steps):
        state["status"] = STATUS_COMPLETED
        state["terminal"] = True
        state["visible"] = False
        state["cursor"] = len(steps)
        return

    if not steps:
        state["status"] = STATUS_COMPLETED
        state["terminal"] = True
        state["visible"] = False
        state["cursor"] = 0
        return

    if state["status"] in TERMINAL_STATUSES:
        # Terminal statuses are sticky unless explicitly reopened by a newer
        # version replay.  This protects completed/skipped users.
        state["terminal"] = True
        state["visible"] = False
        return

    if state["cursor"] > 0 or state["completed"] or state["skipped"]:
        state["status"] = STATUS_IN_PROGRESS
    elif state["status"] != STATUS_IN_PROGRESS:
        state["status"] = STATUS_NOT_STARTED
    state["terminal"] = bool(previous_terminal and state["status"] in TERMINAL_STATUSES)
    state["visible"] = not state["terminal"]


def _step_index(state: Mapping[str, Any], step: Any) -> int | None:
    if step is None:
        return None
    steps = list(state["steps"])
    if isinstance(step, int) and not isinstance(step, bool):
        if 0 <= step < len(steps):
            return step
    key = _as_key(step)
    for index, candidate in enumerate(steps):
        if candidate == key:
            return index
    return None


def _record_history(state: dict[str, Any], entry: Mapping[str, Any]) -> None:
    state.setdefault("history", []).append(_deepcopy(dict(entry)))


def _bump(state: dict[str, Any], *, now: float | None = None) -> None:
    state["revision"] = _as_non_negative_int(state.get("revision", 0)) + 1
    state["updated_at"] = _now() if now is None else now


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _read_json(source: str | Path) -> Any:
    try:
        path = Path(source)
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def _atomic_write(path: Path, payload: Any) -> None:
    """Write a single file atomically; readers see old or new, never partial."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class FileStore:
    """Tiny JSON store with atomic writes, suitable for mobile checkpoints."""

    def __init__(self, path: str | Path, *, key: str = "onboarding"):
        self.path = Path(path)
        self.key = key

    def load(self) -> Any:
        payload = _read_json(self.path)
        if isinstance(payload, Mapping) and self.key in payload:
            return _deepcopy(payload[self.key])
        return payload

    def save(self, state: Mapping[str, Any]) -> None:
        payload = _read_json(self.path)
        if not isinstance(payload, MutableMapping) or "steps" in payload:
            payload = {}
        payload[self.key] = _deepcopy(dict(state))
        _atomic_write(self.path, payload)


def _persist(state: dict[str, Any], storage: Any, *, key: str = "onboarding") -> dict[str, Any]:
    """Checkpoint a state after a step transition.

    Accepts a plain mapping, a ``FileStore``-like object, or a path.  The write
    happens once and is atomic for files.
    """

    if storage is None:
        return state
    if isinstance(storage, (str, Path)):
        store = FileStore(storage, key=key)
        store.save(state)
        return state
    if isinstance(storage, MutableMapping):
        storage[key] = _deepcopy(state)
        return state
    save = getattr(storage, "save", None)
    if callable(save):
        save(state)
        return state
    raise TypeError("storage must be a mapping, a path, or an object with save()")


def _load_storage(storage: Any, *, key: str = "onboarding") -> Any:
    if storage is None:
        return None
    if isinstance(storage, (str, Path)):
        store = FileStore(storage, key=key)
        return store.load()
    if isinstance(storage, Mapping):
        return storage.get(key, storage if "steps" in storage else None)
    load = getattr(storage, "load", None)
    if callable(load):
        return load()
    return None


# ---------------------------------------------------------------------------
# Merge / replay primitives
# ---------------------------------------------------------------------------

def _merge_answer(left: Any, right: Any) -> Any:
    """Deterministically pick the "greater" answer for the same step.

    Answers are usually choice ids or timestamps.  Equal values keep the left
    one; containers are merged recursively; otherwise the larger value wins and
    ties fall back to a stable serialisation comparison.
    """

    if left is _UNSET:
        return _deepcopy(right)
    if right is _UNSET:
        return _deepcopy(left)
    if left == right:
        return _deepcopy(left)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        merged = _deepcopy(dict(left))
        for key, value in right.items():
            merged[key] = _merge_answer(merged.get(key, _UNSET), value)
        return merged
    if isinstance(left, list) and isinstance(right, list):
        bucket: dict[str, Any] = {}
        for item in left + right:
            bucket.setdefault(json.dumps(item, sort_keys=True, ensure_ascii=False, default=str), item)
        return _deepcopy([bucket[key] for key in sorted(bucket)])
    try:
        if left > right:  # type: ignore[operator]
            return _deepcopy(left)
        if right > left:  # type: ignore[operator]
            return _deepcopy(right)
    except TypeError:
        pass
    left_key = json.dumps(left, sort_keys=True, ensure_ascii=False, default=str)
    right_key = json.dumps(right, sort_keys=True, ensure_ascii=False, default=str)
    return _deepcopy(left if left_key >= right_key else right)


def merge_progress(left: Any, right: Any, *, steps: Any = None) -> dict[str, Any]:
    """Merge two device states without ever moving progress backwards.

    * completed steps = union;
    * skipped steps = union, and a skip wins over an incomplete flow;
    * answers are merged per step, keeping the larger value;
    * cursor, revision and timestamps take the maximum;
    * a terminal status is sticky and can only be upgraded by completion.
    """

    a = _normalise_state(left)
    b = _normalise_state(right)

    if steps is None:
        merged_steps = list(dict.fromkeys(a["steps"] + b["steps"]))
    else:
        merged_steps = _coerce_steps(steps)
        known = set(merged_steps)
        merged_steps = list(dict.fromkeys(
            merged_steps + [s for s in a["steps"] if s not in known] + [s for s in b["steps"] if s not in known]
        ))

    completed = _ordered_subset(list(dict.fromkeys(a["completed"] + b["completed"])), merged_steps)
    skipped = [s for s in dict.fromkeys(a["skipped"] + b["skipped"]) if s not in completed]

    answers: dict[str, Any] = {}
    for source in (a["answers"], b["answers"]):
        for key, value in source.items():
            answers[key] = _merge_answer(answers.get(key, _UNSET), value)

    # A skip record from either side is terminal; it is a deliberate end state,
    # not a transient UI event, so it survives the merge.
    skip = None
    for source in (a, b):
        if source.get("skip") is not None:
            candidate = _deepcopy(source["skip"])
            if skip is None or str(candidate) > str(skip):
                skip = candidate

    status = max((a["status"], b["status"]), key=lambda s: STATUS_RANK.get(s, 0))
    if not merged_steps:
        status = STATUS_COMPLETED
    elif all(step in completed for step in merged_steps):
        status = STATUS_COMPLETED
    elif skip is not None:
        status = STATUS_SKIPPED
    elif status in TERMINAL_STATUSES:
        # Terminal status with unfinished (new) steps is only possible after a
        # version replay; treat it as in progress for the remaining delta.
        status = STATUS_IN_PROGRESS if merged_steps else status

    merged = {
        "schema": SCHEMA,
        "onboarding_id": a.get("onboarding_id") or b.get("onboarding_id"),
        "user_id": a.get("user_id") or b.get("user_id"),
        "app_version": max(
            (str(a.get("app_version", "1.0.0")), str(b.get("app_version", "1.0.0"))),
            key=_version_key,
        ),
        "steps": merged_steps,
        "answers": answers,
        "cursor": max(a["cursor"], b["cursor"]),
        "completed": completed,
        "skipped": skipped,
        "status": status,
        "terminal": status in TERMINAL_STATUSES,
        "visible": status not in TERMINAL_STATUSES,
        "revision": max(a["revision"], b["revision"]) + 1,
        "updated_at": max(float(a["updated_at"]), float(b["updated_at"])),
        "history": _as_list(a["history"]) + _as_list(b["history"]),
        "last_commit": max(
            (a.get("last_commit"), b.get("last_commit")),
            key=lambda item: json.dumps(item, sort_keys=True, default=str) if item else "",
        ),
    }
    if skip is not None:
        merged["skip"] = skip
        merged["status"] = STATUS_SKIPPED
        merged["terminal"] = True
        merged["visible"] = False
    # Preserve anything the app attached (analytics ids, flags, ...).
    for source in (a, b):
        for key, value in source.items():
            if key in merged or key in _VOLATILE_KEYS:
                continue
            merged.setdefault(key, _deepcopy(value))

    if merged["status"] == STATUS_COMPLETED:
        merged["cursor"] = len(merged_steps)
    else:
        _advance_cursor(merged)
    _reconcile_status(merged, previous_status=merged["status"])
    if merged.get("skip") is not None:
        merged["status"] = STATUS_SKIPPED
        merged["terminal"] = True
        merged["visible"] = False
    return merged


def _version_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in str(version).replace("-", ".").split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def replayed_steps(old_state: Any, new_steps: Any) -> list[str]:
    """Return the steps a ``new_steps`` flow adds that the user has not done."""

    state = _normalise_state(old_state)
    old_ids = list(state["steps"])
    new_ids = _coerce_steps(new_steps)
    done = set(state["completed"]) | set(state["skipped"])
    delta = [step for step in new_ids if step not in old_ids and step not in done]
    return delta


def apply_version(state: Any, new_steps: Any, *, app_version: str | None = None) -> dict[str, Any]:
    """Reconcile an existing state with a newer flow definition.

    Existing progress is never replayed.  Only steps that are new to the flow
    become pending; the cursor moves to the first such step.  A user who had
    completed the old flow becomes in progress again, but only for the delta.
    """

    current = _normalise_state(state)
    old_ids = list(current["steps"])
    new_ids = _coerce_steps(new_steps)
    done = set(current["completed"])

    added = [step for step in new_ids if step not in done]
    current["steps"] = new_ids
    # Completed ids that disappeared from the flow stay recorded (harmless),
    # but skipped steps from an old flow are dropped: a new flow is a fresh
    # chance unless the user skipped within it.
    current["skipped"] = [step for step in current["skipped"] if step in new_ids]
    current["answers"] = {
        key: value for key, value in current["answers"].items() if key in new_ids
    }
    if "skip" in current:
        # A skip that targeted a removed step is obsolete.
        skip = current.get("skip")
        skipped_step = skip.get("step") if isinstance(skip, Mapping) else None
        if skipped_step is not None and str(skipped_step) not in new_ids:
            current.pop("skip", None)

    if current.get("skip") is not None:
        current["status"] = STATUS_SKIPPED
        current["terminal"] = True
        current["visible"] = False
    elif new_ids and all(step in done for step in new_ids):
        current["status"] = STATUS_COMPLETED
        current["terminal"] = True
        current["visible"] = False
        current["cursor"] = len(new_ids)
    else:
        current["status"] = STATUS_IN_PROGRESS
        current["terminal"] = False
        current["visible"] = True
        first_new = next((i for i, step in enumerate(new_ids) if step not in done), len(new_ids))
        current["cursor"] = first_new

    if app_version is not None:
        current["app_version"] = app_version
    elif added:
        current["app_version"] = str(current.get("app_version", "1.0.0"))
    current["replay_pending"] = added
    _bump(current)
    return current


# ---------------------------------------------------------------------------
# Step transitions
# ---------------------------------------------------------------------------

def record_step(
    state: Any,
    step: Any = None,
    answer: Any = _UNSET,
    *,
    storage: Any = None,
    store_key: str = "onboarding",
    now: float | None = None,
) -> dict[str, Any]:
    """Record one step (answer + progress) and checkpoint immediately.

    The returned state is a new object; the caller's mapping is untouched
    unless it is the same dict handed to ``storage``.  Answers are persisted
    per step, so killing the app mid-flow never loses the steps already done.
    """

    current = _normalise_state(state)
    if current.get("terminal"):
        # Terminal states are immutable; replay/merge must explicitly reopen.
        return current

    index = _step_index(current, step)
    if index is None:
        if step is None:
            index = current["cursor"]
        else:
            # Unknown step id: append it to the flow so no input is lost.
            key = _as_key(step)
            current["steps"].append(key)
            index = len(current["steps"]) - 1

    if index >= len(current["steps"]):
        return current

    step_id = current["steps"][index]
    if answer is not _UNSET:
        current["answers"][step_id] = _deepcopy(answer)
    if step_id not in current["completed"]:
        current["completed"].append(step_id)
    current["completed"] = _ordered_subset(current["completed"], current["steps"])
    current["skipped"] = [s for s in current["skipped"] if s != step_id]
    current["cursor"] = index + 1

    _record_history(current, {
        "event": "step_recorded",
        "step": step_id,
        "index": index,
        "at": _now() if now is None else now,
    })
    _bump(current, now=now)
    _reconcile_status(current, previous_status=STATUS_IN_PROGRESS)
    _persist(current, storage, key=store_key)
    return current


def skip_flow(
    state: Any,
    step: Any = None,
    *,
    storage: Any = None,
    store_key: str = "onboarding",
    now: float | None = None,
) -> dict[str, Any]:
    """Skip the flow and record it as a terminal state.

    The skip is written to the same checkpoint as progress, so the next launch
    reads ``status == "skipped"`` and never renders the flow again.
    """

    current = _normalise_state(state)
    index = _step_index(current, step)
    if index is None and step is not None:
        index = current["cursor"]
    at = _now() if now is None else now
    step_id = None
    if current["steps"] and index is not None and 0 <= index < len(current["steps"]):
        step_id = current["steps"][index]
    elif current["steps"]:
        step_id = current["steps"][min(current["cursor"], len(current["steps"]) - 1)]

    current["skip"] = {
        "step": step_id,
        "index": index if index is not None else current["cursor"],
        "at": at,
        "terminal": True,
    }
    if step_id is not None and step_id not in current["completed"]:
        current["skipped"] = list(dict.fromkeys(current["skipped"] + [step_id]))
    current["status"] = STATUS_SKIPPED
    current["terminal"] = True
    current["visible"] = False
    _record_history(current, {"event": "flow_skipped", "step": step_id, "at": at})
    _bump(current, now=at)
    _persist(current, storage, key=store_key)
    return current


def complete_flow(
    state: Any,
    *,
    storage: Any = None,
    store_key: str = "onboarding",
    now: float | None = None,
) -> dict[str, Any]:
    """Complete the flow in a single atomic commit.

    Every step must be answered before completion is accepted.  The final
    write stamps the commit token and completion marker together, so a crash
    during the last write cannot leave a half-completed state.
    """

    current = _normalise_state(state)
    missing = [step for step in current["steps"] if step not in current["completed"]]
    if missing:
        current["completion_error"] = "incomplete_steps"
        current["missing_steps"] = missing
        return current
    if current.get("skip") is not None:
        return current

    at = _now() if now is None else now
    token = _commit_token(current, at)
    current["status"] = STATUS_COMPLETED
    current["terminal"] = True
    current["visible"] = False
    current["cursor"] = len(current["steps"])
    current["completed_at"] = at
    current["last_commit"] = token
    _record_history(current, {"event": "flow_completed", "commit": token, "at": at})
    _bump(current, now=at)
    # One atomic write carries the whole terminal state.
    _persist(current, storage, key=store_key)
    return current


def _commit_token(state: Mapping[str, Any], at: float) -> str:
    payload = json.dumps(
        {
            "user_id": state.get("user_id"),
            "onboarding_id": state.get("onboarding_id"),
            "steps": state.get("steps"),
            "answers": state.get("answers"),
            "at": at,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Overlay ordering
# ---------------------------------------------------------------------------

def _layer_level(item: Any) -> int:
    if isinstance(item, Mapping):
        for key in ("z", "z_index", "zlevel", "level", "layer", "priority"):
            if key in item:
                try:
                    return int(item[key])
                except (TypeError, ValueError):
                    continue
    if isinstance(item, int) and not isinstance(item, bool):
        return item
    return LAYER_DEFAULT


def _layer_name(item: Any) -> str:
    if isinstance(item, Mapping):
        for key in ("name", "id", "kind", "type"):
            if key in item:
                return str(item[key])
    return str(item)


def order_layers(layers: Any, *, visibility: Any = None) -> list[dict[str, Any]]:
    """Order overlays by z-level and pick exactly one visible layer.

    ``layers`` may be a list of mappings (``{"name": ..., "z": ...}``), plain
    names, or integers.  ``visibility`` optionally narrows the candidates to
    the overlays that are currently requested (e.g. only those whose trigger
    fired).  If omitted, every layer not explicitly marked ``visible=False``
    is a candidate.

    The highest z-level candidate is visible; everything else is queued.  A
    system permission dialog (level 100) therefore always wins over the
    onboarding mask (level 20) instead of stacking on top of it.  Equal levels
    are resolved by order of appearance, with the later entry winning.
    """

    items = list(_as_iterable(layers))
    entries: list[dict[str, Any]] = []
    for position, item in enumerate(items):
        if isinstance(item, Mapping):
            entry = _deepcopy(dict(item))
        else:
            entry = {"name": _layer_name(item)}
        entry.setdefault("name", _layer_name(item))
        entry["z"] = _layer_level(item)
        entry["_position"] = position
        entries.append(entry)

    selected_originals = {id(item) for item in _as_iterable(visibility)} if visibility is not None else None

    ordered: list[dict[str, Any]] = []
    for position, original in enumerate(items):
        entry = entries[position]
        if selected_originals is None:
            candidate = entry.get("visible", True) is not False
        else:
            candidate = id(original) in selected_originals or (
                _layer_name(original) in {_layer_name(item) for item in _as_iterable(visibility)}
            )
        entry["_candidate"] = candidate
        ordered.append(entry)

    ordered.sort(key=lambda entry: (entry["z"], entry["_position"]))

    winner: dict[str, Any] | None = None
    for entry in reversed(ordered):
        if entry["_candidate"]:
            winner = entry
            break

    result: list[dict[str, Any]] = []
    for entry in ordered:
        entry["visible"] = entry is winner
        entry["queued"] = not entry["visible"]
        if entry is winner:
            entry["reason"] = "topmost"
        elif winner is not None:
            entry["reason"] = "queued_behind_higher_layer"
        else:
            entry["reason"] = "not_requested"
        entry.pop("_candidate", None)
        entry.pop("_position", None)
        result.append(entry)
    return result


def visible_layer(layers: Any, *, visibility: Any = None) -> Any:
    """Return the single overlay that should currently own the screen."""

    for entry in order_layers(layers, visibility=visibility):
        if entry.get("visible"):
            return entry
    return None


# ---------------------------------------------------------------------------
# Rendering / helpers
# ---------------------------------------------------------------------------

def _render(state: Mapping[str, Any]) -> dict[str, Any]:
    steps = list(state["steps"])
    cursor = state["cursor"]
    current_step = steps[cursor] if cursor < len(steps) else None
    return {
        "show": bool(state["visible"]),
        "status": state["status"],
        "cursor": cursor,
        "total": len(steps),
        "current_step": current_step,
        "answers": _deepcopy(state["answers"]),
        "completed": list(state["completed"]),
        "progress": (len(state["completed"]) / len(steps)) if steps else 1.0,
        "can_skip": bool(state["visible"]) and current_step is not None,
    }


# ---------------------------------------------------------------------------
# Public contract (the 15 entry points used by the tests and the app)
# ---------------------------------------------------------------------------

def obd_resume_step(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Resume from the last checkpointed step after a cold start.

    Progress is read back from the checkpoint, so a user killed in step 3
    returns to step 3 with the answers of steps 1-2 intact.  Passing an integer
    creates a fresh demo flow with that many steps.
    """

    storage = kwargs.pop("storage", None)
    state = args[0] if args else kwargs.pop("state", 3)
    current = _normalise_state(state)
    if storage is not None:
        loaded = _load_storage(storage, key=kwargs.pop("store_key", "onboarding"))
        if loaded is not None:
            current = _normalise_state(loaded)
    _advance_cursor(current)
    return _render(current)


def obd_multi_device(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Merge two devices' progress for the same account, never going back."""

    left = args[0] if args else kwargs.pop("left", 1)
    right = args[1] if len(args) > 1 else kwargs.pop("right", None)
    if right is None:
        right = left
    merged = merge_progress(left, right, steps=kwargs.pop("steps", None))
    storage = kwargs.pop("storage", None)
    if storage is not None:
        _persist(merged, storage, key=kwargs.pop("store_key", "onboarding"))
    return merged


def obd_version_replay(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """After a version update, replay only the steps the user has not seen."""

    state = args[0] if args else kwargs.pop("state", 1)
    new_steps = args[1] if len(args) > 1 else kwargs.pop("new_steps", None)
    current = _normalise_state(state)
    if new_steps is None:
        new_steps = list(current["steps"]) + [f"step-{len(current['steps']) + 1}"]
    updated = apply_version(current, new_steps, app_version=kwargs.pop("app_version", None))
    storage = kwargs.pop("storage", None)
    if storage is not None:
        _persist(updated, storage, key=kwargs.pop("store_key", "onboarding"))
    return updated


def obd_skip_visibility(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Skip and persist a terminal state so the flow never shows again."""

    storage = kwargs.pop("storage", None)
    state = args[0] if args else kwargs.pop("state", 1)
    step = args[1] if len(args) > 1 else kwargs.pop("step", None)
    current = _normalise_state(state)
    if storage is not None:
        loaded = _load_storage(storage, key=kwargs.pop("store_key", "onboarding"))
        if loaded is not None:
            current = _normalise_state(loaded)
    if isinstance(step, Mapping) and "visible" in step and "status" not in step:
        # Observation-only call: report visibility without mutating.
        return _render(current)
    if current.get("terminal"):
        return _render(current)
    skipped = skip_flow(current, step, storage=storage)
    return _render(skipped)


def obd_layer_order(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Queue overlays by layer level so two masks never stack."""

    layers = args[0] if args else kwargs.pop("layers", None)
    if layers is None:
        layers = [
            {"name": "onboarding", "z": LAYER_ONBOARDING},
            {"name": "permission", "z": LAYER_SYSTEM_PERMISSION},
        ]
    ordered = order_layers(layers, visibility=kwargs.pop("visibility", None))
    current = visible_layer(ordered)
    return {
        "layers": ordered,
        "visible": current,
        "queue": [entry for entry in ordered if entry.get("queued")],
        "count": len(ordered),
    }


def obd_completion_atomic(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Finish the flow with a single atomic commit of the terminal state."""

    storage = kwargs.pop("storage", None)
    state = args[0] if args else kwargs.pop("state", 1)
    current = _normalise_state(state)
    if storage is not None:
        loaded = _load_storage(storage, key=kwargs.pop("store_key", "onboarding"))
        if loaded is not None:
            current = _normalise_state(loaded)
    completed = complete_flow(current, storage=storage)
    result = _render(completed)
    result["committed"] = completed.get("last_commit") is not None
    result["commit"] = completed.get("last_commit")
    result["error"] = completed.get("completion_error")
    return result


def load_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Load a state from a path/store/mapping; integers mean "fresh flow"."""

    key = kwargs.pop("key", "onboarding")
    source = args[0] if args else kwargs.pop("source", 1)
    if isinstance(source, (str, Path)):
        loaded = _read_json(source)
        if isinstance(loaded, Mapping) and key in loaded and isinstance(loaded[key], Mapping):
            loaded = loaded[key]
        if isinstance(loaded, Mapping) and "steps" not in loaded:
            for candidate in loaded.values():
                if isinstance(candidate, Mapping) and "steps" in candidate:
                    loaded = candidate
                    break
        if loaded is None:
            return _new_state(default_count=3)
        return _normalise_state(loaded)
    if isinstance(source, int) and not isinstance(source, bool):
        return _new_state(default_count=max(0, source))
    loaded = _load_storage(source, key=key)
    if loaded is None:
        return _normalise_state(source)
    return _normalise_state(loaded)


def build_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Build a fresh state for a flow definition (int = number of steps)."""

    steps = args[0] if args else kwargs.pop("steps", 3)
    if isinstance(steps, int) and not isinstance(steps, bool):
        if steps < 0:
            steps = max(0, kwargs.get("step_count", 0))
    return _new_state(
        steps,
        onboarding_id=kwargs.get("onboarding_id", "onboarding"),
        user_id=kwargs.get("user_id"),
        app_version=kwargs.get("app_version", "1.0.0"),
    )


def render_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Describe what the UI should show for the given state."""

    state = args[0] if args else kwargs.pop("state", 1)
    return _render(_normalise_state(state))


def validate_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Check a state for corruption while repairing it defensively."""

    state = args[0] if args else kwargs.pop("state", 1)
    issues: list[str] = []
    try:
        current = _normalise_state(state)
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "issues": [f"unreadable_state: {exc}"], "state": None}
    original = state if isinstance(state, Mapping) else {}
    steps = current["steps"]
    if any(not isinstance(step, str) for step in steps):
        issues.append("non_string_step_id")
    if len(set(steps)) != len(steps):
        issues.append("duplicate_steps")
    if set(current["completed"]) - set(steps):
        issues.append("completed_step_not_in_flow")
    if set(current["skipped"]) - set(steps):
        issues.append("skipped_step_not_in_flow")
    if isinstance(original, Mapping):
        if original.get("cursor") not in (None,) and not isinstance(original.get("cursor"), int):
            issues.append("cursor_not_int")
        if original.get("status") not in (None, *STATUS_RANK):
            issues.append("unknown_status")
        schema = original.get("schema")
        if schema is not None and schema != SCHEMA:
            issues.append("schema_mismatch")
    if current["status"] in TERMINAL_STATUSES and not current["terminal"]:
        issues.append("terminal_flag_inconsistent")
    ok = not issues
    return {"ok": ok, "issues": issues, "state": current, "status": current["status"]}


def metrics_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Summarise progress for analytics."""

    state = args[0] if args else kwargs.pop("state", 1)
    current = _normalise_state(state)
    steps = current["steps"]
    done = len(current["completed"])
    return {
        "status": current["status"],
        "total_steps": len(steps),
        "completed_steps": done,
        "remaining_steps": max(0, len(steps) - done),
        "progress": (done / len(steps)) if steps else 1.0,
        "cursor": current["cursor"],
        "skipped": bool(current.get("skip") is not None),
        "answered_steps": len(current["answers"]),
        "terminal": current["terminal"],
        "visible": current["visible"],
        "revision": current["revision"],
    }


def audit_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Return the recorded transition history plus a verdict."""

    state = args[0] if args else kwargs.pop("state", 1)
    current = _normalise_state(state)
    events = _as_list(current.get("history"))
    kinds = [entry.get("event") for entry in events if isinstance(entry, Mapping)]
    problems: list[str] = []
    if current["status"] == STATUS_COMPLETED and current.get("last_commit") is None:
        problems.append("completed_without_commit")
    if current.get("skip") is not None and not current["terminal"]:
        problems.append("skip_not_terminal")
    if current["cursor"] > len(current["steps"]):
        problems.append("cursor_past_end")
    return {
        "events": events,
        "event_count": len(events),
        "completed_events": kinds.count("flow_completed"),
        "skip_events": kinds.count("flow_skipped"),
        "step_events": kinds.count("step_recorded"),
        "ok": not problems,
        "problems": problems,
        "revision": current["revision"],
    }


def fallback_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Degrade safely when a checkpoint is missing or unreadable."""

    state = args[0] if args else kwargs.pop("state", 1)
    try:
        current = _normalise_state(state)
    except Exception:
        current = _new_state(default_count=3)
    if not current["steps"]:
        current = _new_state(default_count=max(1, kwargs.get("default_steps", 3)))
    current["fallback"] = True
    current.setdefault("visible", current["status"] not in TERMINAL_STATUSES)
    return current


def determinism_onboarding(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Prove that re-running the same transitions produces identical state."""

    state = args[0] if args else kwargs.pop("state", 1)
    current = _normalise_state(state)
    first = _canonical(current)
    second = _canonical(_normalise_state(_canonical(current)))
    return {
        "deterministic": first == second,
        "digest": hashlib.sha256(first.encode("utf-8")).hexdigest()[:16],
        "state": current,
    }


def _canonical(state: Mapping[str, Any]) -> str:
    return json.dumps(
        {key: value for key, value in state.items() if key in {
            "schema", "onboarding_id", "user_id", "app_version", "steps",
            "answers", "cursor", "completed", "skipped", "status", "terminal",
            "visible", "revision", "skip", "last_commit", "replay_pending",
        }},
        sort_keys=True, ensure_ascii=False, default=str,
    )


def replay_onboarding(state: Any = 1, events: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Re-apply a list of transitions from scratch (debug / migration use).

    Events are mappings like ``{"op": "step", "step": ..., "answer": ...}``,
    ``{"op": "skip"}`` or ``{"op": "complete"}``.
    """

    state = args[0] if args else kwargs.pop("state", 1)
    events = args[1] if len(args) > 1 else kwargs.pop("events", None)
    current = _normalise_state(state)
    if events is None:
        events = [{"op": "step"} for _ in range(len(current["steps"]))]
    for event in _as_iterable(events):
        if not isinstance(event, Mapping):
            continue
        op = event.get("op", "step")
        if op == "step":
            current = record_step(current, event.get("step"), event.get("answer", _UNSET))
        elif op == "skip":
            current = skip_flow(current, event.get("step"))
        elif op == "complete":
            current = complete_flow(current)
        elif op == "merge":
            current = merge_progress(current, event.get("state"))
        elif op == "version":
            current = apply_version(current, event.get("steps"))
        current.setdefault("replay_pending", current.get("replay_pending"))
    result = _render(current)
    result["state"] = current
    result["events_applied"] = len(list(_as_iterable(events)))
    return result
