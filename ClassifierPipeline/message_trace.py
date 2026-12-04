"""Best-effort Celery message tracing for benchmark diagnostics."""

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from functools import wraps

import ClassifierPipeline.perf_metrics as perf_metrics


TRACE_TASK_NAMES = {
    "ClassifierPipeline.tasks.task_update_record",
    "ClassifierPipeline.tasks.task_send_input_record_to_classifier",
    "ClassifierPipeline.tasks.task_index_classified_record",
}


def _request_value(request, name, default=None):
    if request is None:
        return default
    if isinstance(request, dict):
        return request.get(name, default)
    value = getattr(request, name, default)
    if value is not default:
        return value
    request_dict = getattr(request, "request_dict", None)
    if not isinstance(request_dict, dict):
        request_dict = getattr(request, "_request_dict", None)
    if isinstance(request_dict, dict):
        return request_dict.get(name, default)
    return default


def request_headers(request):
    trace_keys = (
        "message_trace_enabled",
        "message_trace_path",
        "trace_run_id",
        "trace_context_id",
        "record_flow_ids",
        "trace_record_ids",
        "flow_enqueued_at",
        "flow_parent_task_id",
    )
    output = {}
    headers = _request_value(request, "headers", None)
    if isinstance(headers, dict):
        output.update(headers)
    request_dict = _request_value(request, "request_dict", None)
    if not isinstance(request_dict, dict):
        request_dict = _request_value(request, "_request_dict", None)
    if isinstance(request_dict, dict):
        if isinstance(request_dict.get("headers"), dict):
            output.update(request_dict["headers"])
        for key in trace_keys:
            if key in request_dict:
                output[key] = request_dict[key]
    for key in trace_keys:
        value = _request_value(request, key, None)
        if value is not None:
            output[key] = value
    return output


def record_identifier(record):
    return record.get("scix_id") or record.get("bibcode")


def record_ids(records):
    return [record_identifier(record) for record in records]


def batch_fingerprint(values):
    encoded = json.dumps(list(values), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def request_metadata(request):
    delivery = _request_value(request, "delivery_info", {}) or {}
    return {
        "celery_task_id": _request_value(request, "id"),
        "parent_task_id": _request_value(request, "parent_id"),
        "root_task_id": _request_value(request, "root_id") or _request_value(request, "id"),
        "retries": int(_request_value(request, "retries", 0) or 0),
        "exchange": delivery.get("exchange"),
        "routing_key": delivery.get("routing_key"),
        "redelivered": bool(delivery.get("redelivered", False)),
        "worker_hostname": _request_value(request, "hostname"),
        "worker_pid": os.getpid(),
    }


def _trace_settings(run_id=None, context_id=None, request=None, config=None):
    headers = request_headers(request)
    enabled = headers.get("message_trace_enabled")
    path = headers.get("message_trace_path")
    if enabled is None and run_id is not None:
        context = perf_metrics.resolve_run_metrics_context(
            run_id,
            config=config,
            context_id=context_id,
        )
        enabled = context.get("message_trace_enabled")
        path = path or context.get("message_trace_path")
    if enabled is None and config is not None:
        try:
            enabled = config.get("MESSAGE_TRACE_ENABLED")
            path = path or config.get("MESSAGE_TRACE_PATH")
        except Exception:
            pass
    if enabled is None:
        enabled = os.getenv("MESSAGE_TRACE_ENABLED")
    if path is None:
        path = os.getenv("MESSAGE_TRACE_PATH")
    return perf_metrics._as_bool(enabled), path


def emit_trace_event(
    event,
    run_id=None,
    context_id=None,
    request=None,
    records=None,
    flow_ids=None,
    path=None,
    config=None,
    **extra,
):
    """Append one compact event without allowing tracing to fail task work."""
    try:
        enabled, resolved_path = _trace_settings(
            run_id=run_id,
            context_id=context_id,
            request=request,
            config=config,
        )
        target = path or resolved_path
        if path:
            enabled = True
        if not enabled or not target:
            return
        current_records = list(records or [])
        current_flow_ids = list(flow_ids or [])
        current_record_ids = record_ids(current_records)
        payload = {
            "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ts": time.time(),
            "run_id": str(run_id) if run_id is not None else None,
            "context_id": context_id,
            "batch_size": len(current_records),
            "record_ids": current_record_ids,
            "flow_ids": current_flow_ids,
            "logical_batch_fingerprint": batch_fingerprint(
                [[str(run_id) if run_id is not None else None, value] for value in current_record_ids]
            ),
            "flow_batch_fingerprint": batch_fingerprint(current_flow_ids),
        }
        payload.update(request_metadata(request))
        payload.update(extra)
        directory = os.path.dirname(target)
        if directory:
            os.makedirs(directory, exist_ok=True)
        data = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        descriptor = os.open(target, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(descriptor, data)
        finally:
            os.close(descriptor)
    except Exception:
        return


def flow_ids_for_request(request, records, allow_generate=False):
    headers = request_headers(request)
    values = headers.get("record_flow_ids")
    if isinstance(values, list) and len(values) == len(records):
        return list(values)
    if allow_generate:
        root_id = _request_value(request, "root_id") or _request_value(request, "id") or uuid.uuid4().hex
        return ["{}:{}".format(root_id, index) for index in range(len(records))]
    return [None for _ in records]


def _task_name(task):
    return getattr(task, "name", None) or getattr(task, "__name__", None) or str(task)


def _task_queue(task):
    name = _task_name(task)
    if name.endswith("task_update_record"):
        return "update-record"
    if name.endswith("task_send_input_record_to_classifier"):
        return "classify-record"
    if name.endswith("task_index_classified_record"):
        return "index-record"
    return None


def publish_traced(
    task,
    message,
    records,
    flow_ids,
    run_id,
    context_id,
    parent_request,
    config=None,
):
    """Publish a child task with an explicit ID and correlated trace headers."""
    enabled, path = _trace_settings(run_id, context_id, parent_request, config)
    if not enabled:
        return task.delay(message)

    child_task_id = uuid.uuid4().hex
    attempt_id = uuid.uuid4().hex
    parent = request_metadata(parent_request)
    root_id = parent.get("root_task_id") or parent.get("celery_task_id") or child_task_id
    published_at = time.time()
    headers = {
        "message_trace_enabled": True,
        "message_trace_path": path,
        "trace_run_id": str(run_id) if run_id is not None else None,
        "trace_context_id": context_id,
        "record_flow_ids": list(flow_ids),
        "trace_record_ids": record_ids(records),
        "flow_enqueued_at": published_at,
        "flow_parent_task_id": parent.get("celery_task_id"),
    }
    common = {
        "path": path,
        "source_task": parent.get("celery_task_id"),
        "destination_task": _task_name(task),
        "destination_queue": _task_queue(task),
        "published_task_id": child_task_id,
        "publish_attempt_id": attempt_id,
        "published_at": published_at,
    }
    emit_trace_event(
        "publish_attempt",
        run_id,
        context_id,
        parent_request,
        records,
        flow_ids,
        config=config,
        **common,
    )
    try:
        result = task.apply_async(
            args=[message],
            task_id=child_task_id,
            headers=headers,
            parent_id=parent.get("celery_task_id"),
            root_id=root_id,
        )
    except Exception as error:
        emit_trace_event(
            "publish_failed",
            run_id,
            context_id,
            parent_request,
            records,
            flow_ids,
            config=config,
            error_class=type(error).__name__,
            **common,
        )
        raise
    emit_trace_event(
        "publish_returned",
        run_id,
        context_id,
        parent_request,
        records,
        flow_ids,
        config=config,
        **common,
    )
    return result


def publish_root(task, message, records, run_id, context_id, path=None, config=None):
    """Publish a benchmark root task and establish stable record flow IDs."""
    enabled, resolved_path = _trace_settings(run_id, context_id, config=config)
    path = path or resolved_path
    enabled = enabled or bool(path)
    if not enabled:
        return task.delay(message)
    task_id = uuid.uuid4().hex
    attempt_id = uuid.uuid4().hex
    flow_ids = ["{}:{}".format(task_id, index) for index in range(len(records))]
    published_at = time.time()
    headers = {
        "message_trace_enabled": True,
        "message_trace_path": path,
        "trace_run_id": str(run_id),
        "trace_context_id": context_id,
        "record_flow_ids": flow_ids,
        "trace_record_ids": record_ids(records),
        "flow_enqueued_at": published_at,
    }
    common = {
        "path": path,
        "source_task": "benchmark_producer",
        "destination_task": _task_name(task),
        "destination_queue": _task_queue(task),
        "published_task_id": task_id,
        "publish_attempt_id": attempt_id,
        "published_at": published_at,
    }
    emit_trace_event(
        "publish_attempt", run_id, context_id, records=records, flow_ids=flow_ids,
        config=config, **common
    )
    try:
        result = task.apply_async(
            args=[message], task_id=task_id, headers=headers, root_id=task_id
        )
    except Exception as error:
        emit_trace_event(
            "publish_failed", run_id, context_id, records=records, flow_ids=flow_ids,
            config=config, error_class=type(error).__name__, **common
        )
        raise
    emit_trace_event(
        "publish_returned", run_id, context_id, records=records, flow_ids=flow_ids,
        config=config, **common
    )
    return result


def trace_task(stage):
    """Decorate a bound Celery task with start/finish trace events."""
    def decorator(func):
        @wraps(func)
        def wrapper(task, message, *args, **kwargs):
            request = getattr(task, "request", None)
            headers = request_headers(request)
            if not perf_metrics._as_bool(headers.get("message_trace_enabled")):
                return func(task, message, *args, **kwargs)
            try:
                import ClassifierPipeline.utilities as utils
                records = utils.classifyRequestRecordList_to_list(message)
            except Exception:
                records = []
            run_id = records[0].get("run_id") if records else headers.get("trace_run_id")
            context_id = records[0].get("perf_metrics_context_id") if records else headers.get("trace_context_id")
            context_id = context_id or headers.get("trace_context_id")
            flow_ids = flow_ids_for_request(request, records, allow_generate=(stage == "update"))
            if len(headers.get("record_flow_ids") or []) != len(records):
                emit_trace_event(
                    "trace_metadata_error",
                    run_id,
                    context_id,
                    request,
                    records,
                    flow_ids,
                    stage=stage,
                    error="record_flow_ids length does not match payload",
                    config=getattr(task, "app", None) and getattr(task.app, "conf", None),
                )
            start_wall = time.time()
            start_perf = time.perf_counter()
            emit_trace_event(
                "task_started",
                run_id,
                context_id,
                request,
                records,
                flow_ids,
                stage=stage,
                queue_wait_ms=max(0.0, (start_wall - float(headers.get("flow_enqueued_at", start_wall))) * 1000.0),
            )
            status = "ok"
            error_class = None
            try:
                return func(task, message, *args, **kwargs)
            except Exception as error:
                status = "error"
                error_class = type(error).__name__
                raise
            finally:
                status = getattr(request, "message_trace_status", status)
                emit_trace_event(
                    "task_finished",
                    run_id,
                    context_id,
                    request,
                    records,
                    flow_ids,
                    stage=stage,
                    status=status,
                    error_class=error_class,
                    duration_ms=(time.perf_counter() - start_perf) * 1000.0,
                )
        return wrapper
    return decorator


def mark_task_skipped(request):
    try:
        setattr(request, "message_trace_status", "skipped")
    except Exception:
        return


def on_task_received(sender=None, request=None, **kwargs):
    headers = request_headers(request)
    if not perf_metrics._as_bool(headers.get("message_trace_enabled")):
        return
    task_name = _request_value(request, "name") or _request_value(request, "task")
    if task_name and task_name not in TRACE_TASK_NAMES:
        return
    flow_ids = list(headers.get("record_flow_ids") or [])
    ids = list(headers.get("trace_record_ids") or [])
    records = [{"bibcode": value} if value is not None else {} for value in ids]
    emit_trace_event(
        "task_received",
        headers.get("trace_run_id"),
        headers.get("trace_context_id"),
        request,
        records,
        flow_ids,
        destination_task=task_name,
    )


def _signal_event(event, request=None, **kwargs):
    headers = request_headers(request)
    if not perf_metrics._as_bool(headers.get("message_trace_enabled")):
        return
    ids = list(headers.get("trace_record_ids") or [])
    records = [{"bibcode": value} if value is not None else {} for value in ids]
    emit_trace_event(
        event,
        headers.get("trace_run_id"),
        headers.get("trace_context_id"),
        request,
        records,
        list(headers.get("record_flow_ids") or []),
        destination_task=_request_value(request, "name") or _request_value(request, "task"),
    )


def on_task_retry(sender=None, request=None, **kwargs):
    _signal_event("task_retry", request=request, **kwargs)


def on_task_revoked(sender=None, request=None, **kwargs):
    _signal_event("task_revoked", request=request, **kwargs)


def install_signal_handlers():
    try:
        from celery.signals import task_received, task_retry, task_revoked
        task_received.connect(on_task_received, weak=False)
        task_retry.connect(on_task_retry, weak=False)
        task_revoked.connect(on_task_revoked, weak=False)
    except Exception:
        return


install_signal_handlers()


def _sanitize(value):
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(secret in lowered for secret in ("password", "token", "secret", "credential")):
                output[key] = "<redacted>"
            elif "url" in lowered or "broker" in lowered:
                output[key] = "<redacted>" if isinstance(item, str) and "://" in item else _sanitize(item)
            else:
                output[key] = _sanitize(item)
        return output
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _summarize_inspect_tasks(workers):
    output = {}
    for worker, entries in (workers or {}).items():
        summarized = []
        for entry in entries or []:
            request = entry.get("request", entry) if isinstance(entry, dict) else {}
            if not isinstance(request, dict):
                request = {}
            summarized.append({
                "id": request.get("id"),
                "name": request.get("name"),
                "hostname": request.get("hostname"),
                "worker_pid": request.get("worker_pid"),
                "time_start": request.get("time_start"),
                "delivery_info": request.get("delivery_info"),
                "acknowledged": request.get("acknowledged"),
            })
        output[worker] = summarized
    return output


def collect_messaging_snapshot(app, queue_names=None):
    """Collect best-effort Celery and RabbitMQ state without exposing credentials."""
    names = list(queue_names or ["update-record", "classify-record", "index-record"])
    snapshot = {"timestamp": datetime.now(timezone.utc).isoformat(), "queues": {}, "workers": {}}
    conf = getattr(app, "conf", {})
    settings = {}
    for name in (
        "worker_prefetch_multiplier",
        "task_acks_late",
        "task_acks_on_failure_or_timeout",
        "task_reject_on_worker_lost",
        "broker_heartbeat",
        "broker_transport_options",
    ):
        try:
            settings[name] = conf.get(name)
        except Exception:
            settings[name] = getattr(conf, name, None)
    snapshot["effective_settings"] = settings
    try:
        inspect = app.control.inspect(timeout=2.0)
        snapshot["workers"] = {
            "stats": inspect.stats() or {},
            "active_queues": inspect.active_queues() or {},
            "active": _summarize_inspect_tasks(inspect.active()),
            "reserved": _summarize_inspect_tasks(inspect.reserved()),
            "scheduled": _summarize_inspect_tasks(inspect.scheduled()),
        }
    except Exception as error:
        snapshot["worker_inspect_error"] = type(error).__name__
    try:
        with app.connection_for_read() as connection:
            channel = connection.channel()
            for name in names:
                declared = channel.queue_declare(queue=name, passive=True)
                message_count = getattr(declared, "message_count", None)
                consumer_count = getattr(declared, "consumer_count", None)
                if message_count is None and isinstance(declared, (list, tuple)) and len(declared) >= 3:
                    message_count, consumer_count = declared[1], declared[2]
                snapshot["queues"][name] = {
                    "messages_ready": message_count,
                    "consumer_count": consumer_count,
                }
    except Exception as error:
        snapshot["queue_snapshot_error"] = type(error).__name__
    return _sanitize(snapshot)


def write_snapshot(path, snapshot):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(snapshot, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_trace(path):
    events = []
    with open(path, "r") as handle:
        for line in handle:
            try:
                events.append(json.loads(line))
            except (TypeError, ValueError):
                continue
    return events


def analyze_trace(events, bibcode=None):
    """Classify common replay signatures and retain one useful timeline."""
    starts = [event for event in events if event.get("event") == "task_started"]
    receives = [event for event in events if event.get("event") == "task_received"]
    publishes = [event for event in events if event.get("event") == "publish_attempt"]
    finishes = [event for event in events if event.get("event") == "task_finished"]
    findings = []

    roots_by_logical = {}
    for event in starts:
        if event.get("stage") == "update":
            roots_by_logical.setdefault(event.get("logical_batch_fingerprint"), set()).add(event.get("root_task_id"))
    if any(len(values) > 1 for values in roots_by_logical.values()):
        findings.append("producer_resubmission")

    children_by_parent = {}
    for event in publishes:
        key = (event.get("source_task"), event.get("destination_task"), event.get("logical_batch_fingerprint"))
        children_by_parent.setdefault(key, set()).add(event.get("published_task_id"))
    if any(len(values) > 1 for values in children_by_parent.values()):
        findings.append("duplicate_downstream_publication")

    receives_by_task = {}
    for event in receives:
        receives_by_task.setdefault(event.get("celery_task_id"), []).append(event)
    if any(len(values) > 1 and any(item.get("redelivered") for item in values) for values in receives_by_task.values()):
        findings.append("broker_redelivery")
    elif any(len(values) > 1 for values in receives_by_task.values()):
        findings.append("repeated_delivery_without_redelivery_flag")
    if any(int(event.get("retries") or 0) > 0 for event in starts):
        findings.append("celery_retry")

    finished_ids = {event.get("celery_task_id") for event in finishes}
    unfinished_ids = sorted({event.get("celery_task_id") for event in starts if event.get("celery_task_id") not in finished_ids})
    if unfinished_ids:
        findings.append("started_without_finish")

    selected = []
    if bibcode:
        selected = [event for event in events if bibcode in (event.get("record_ids") or [])]
    if not selected:
        repeated = next((values for values in receives_by_task.values() if len(values) > 1), None)
        if repeated:
            task_id = repeated[0].get("celery_task_id")
            selected = [
                event for event in events
                if event.get("celery_task_id") == task_id or event.get("published_task_id") == task_id
            ]
    if not selected:
        duplicate = next((key for key, values in children_by_parent.items() if len(values) > 1), None)
        if duplicate:
            source_task, destination_task, fingerprint = duplicate
            child_ids = children_by_parent[duplicate]
            selected = [
                event for event in events
                if event.get("celery_task_id") in child_ids
                or event.get("published_task_id") in child_ids
                or (
                    event.get("source_task") == source_task
                    and event.get("destination_task") == destination_task
                    and event.get("logical_batch_fingerprint") == fingerprint
                )
            ]
    selected.sort(key=lambda item: float(item.get("ts") or 0.0))
    return {
        "counts": {
            "events": len(events),
            "publish_attempts": len(publishes),
            "task_receipts": len(receives),
            "task_starts": len(starts),
            "task_finishes": len(finishes),
        },
        "findings": findings or ["no_known_replay_signature"],
        "unfinished_task_ids": unfinished_ids,
        "timeline": selected,
    }
