import importlib
import sys
import types
from functools import wraps

import pytest


class IdentityDecorator:
    def __call__(self, *args, **kwargs):
        bind = bool(kwargs.get("bind"))

        def wrapper(func):
            request = types.SimpleNamespace(
                id="task-id",
                root_id="task-id",
                parent_id=None,
                retries=0,
                headers={},
                delivery_info={},
                hostname="test-worker",
            )

            @wraps(func)
            def task(*task_args, **task_kwargs):
                if bind:
                    task_self = types.SimpleNamespace(request=request, app=types.SimpleNamespace(conf={}))
                    return func(task_self, *task_args, **task_kwargs)
                return func(*task_args, **task_kwargs)

            task.request = request
            task.delay = task
            task.apply_async = lambda args=None, kwargs=None, **options: task(
                *(args or []), **(kwargs or {})
            )
            task.name = "ClassifierPipeline.tasks.{}".format(func.__name__)
            return task
        return wrapper


class FakeForwardingConnection:
    def __init__(self):
        self.ensure_calls = []
        self.closed = False

    def ensure_connection(self, **kwargs):
        self.ensure_calls.append(kwargs)

    def close(self):
        self.closed = True


def _import_tasks_module(monkeypatch, base_fake_config, dummy_logger):
    fake_forward_task = types.SimpleNamespace(apply_async=lambda *args, **kwargs: None)
    fake_app_instance = types.SimpleNamespace(
        Task=object,
        exchange="exchange",
        conf=types.SimpleNamespace(CELERY_QUEUES=()),
        index_run=lambda *args, **kwargs: "RUNID",
        index_record=lambda record: (record, "record_indexed"),
        index_records_batch=lambda records: [(record, "record_indexed") for record in records],
        add_record_to_output_file=lambda record: None,
        query_final_collection_table=lambda **kwargs: [],
        query_recently_validated_final_collection_table=lambda **kwargs: [],
        update_validated_records=lambda run_id: ([], []),
        forward_message=lambda message: None,
        forward_message_dict={
            "default": {
                "broker": "pyamqp://test:test@localhost:5682/master_pipeline",
                "forward message": fake_forward_task,
            }
        },
        task=IdentityDecorator(),
    )

    class FakeCeleryFactory:
        def __call__(self, *args, **kwargs):
            return fake_app_instance

    fake_app_module = types.ModuleType("ClassifierPipeline.app")
    fake_app_module.SciXClassifierCelery = FakeCeleryFactory()

    fake_utils = types.ModuleType("ClassifierPipeline.utilities")
    fake_utils.classifyRequestRecordList_to_list = lambda message: message if isinstance(message, list) else [message]
    fake_utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    fake_utils.prepare_output_file = lambda path: None
    fake_utils.ensure_output_file = lambda path: None
    fake_utils.classify_record_from_scores = lambda record: record
    fake_utils.return_fake_data = lambda record: {**record, "categories": ["fake"], "scores": [1.0]}
    fake_utils.add_record_to_output_file = lambda record: None
    fake_utils.flush_output_file = lambda output_path=None: None
    fake_utils.dict_to_ClassifyResponseRecord = lambda message: {"wrapped": message}

    class FakeClassifier:
        def batch_score_SciX_categories(self, texts, **kwargs):
            return [["Astronomy"]], [[0.99]]

    fake_classifier_module = types.ModuleType("ClassifierPipeline.classifier")
    fake_classifier_module.Classifier = FakeClassifier

    monkeypatch.setattr("adsputils.load_config", lambda *args, **kwargs: dict(base_fake_config))
    monkeypatch.setattr("adsputils.setup_logging", lambda *args, **kwargs: dummy_logger)
    monkeypatch.setattr("kombu.Queue", lambda name, exchange, routing_key=None: (name, exchange, routing_key))

    import ClassifierPipeline

    monkeypatch.setitem(sys.modules, "ClassifierPipeline.app", fake_app_module)
    monkeypatch.setitem(sys.modules, "ClassifierPipeline.utilities", fake_utils)
    monkeypatch.setitem(sys.modules, "ClassifierPipeline.classifier", fake_classifier_module)
    monkeypatch.setattr(ClassifierPipeline, "app", fake_app_module, raising=False)
    monkeypatch.setattr(ClassifierPipeline, "utilities", fake_utils, raising=False)
    monkeypatch.setattr(ClassifierPipeline, "classifier", fake_classifier_module, raising=False)
    sys.modules.pop("ClassifierPipeline.tasks", None)
    module = importlib.import_module("ClassifierPipeline.tasks")
    module.config = dict(base_fake_config)
    module.logger = dummy_logger
    return module, fake_app_instance


def test_record_identifier_prefers_scix_id(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    assert module._record_identifier({"scix_id": "S", "bibcode": "B"}) == "S"


def test_celery_queues_include_index_record_queue(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    assert module.app.conf.CELERY_QUEUES == (
        ("update-record", "exchange", "update-record"),
        ("classify-record", "exchange", "classify-record"),
        ("index-record", "exchange", "index-record"),
        ("send-record-to-master", "exchange", "send-record-to-master"),
    )


def test_record_identifier_uses_bibcode_fallback(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    assert module._record_identifier({"bibcode": "B"}) == "B"


def test_generate_run_id_is_unique_positive_integer(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    run_id_one = module.generate_run_id("classify_verify")
    run_id_two = module.generate_run_id("classify_verify")
    assert run_id_one != run_id_two
    assert isinstance(run_id_one, int)
    assert run_id_one > 0


def test_build_output_path_uses_run_id_for_pre_ingest(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    output_path = module.build_output_path("/tmp/project", "pre_ingest", "custom-prefix", "RUNID")
    assert output_path == "/tmp/project/logs/custom-prefix_RUNID_classified.tsv"


def test_build_output_path_defaults_pre_ingest_filename_when_missing(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    output_path = module.build_output_path("/tmp/project", "pre_ingest", None, "RUNID")
    assert output_path == "/tmp/project/logs/pre-ingest_RUNID_classified.tsv"


def test_build_output_path_defaults_pre_ingest_filename_when_empty(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    output_path = module.build_output_path("/tmp/project", "pre_ingest", "", "RUNID")
    assert output_path == "/tmp/project/logs/pre-ingest_RUNID_classified.tsv"


def test_build_output_path_uses_run_id_for_non_pre_ingest(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    output_path = module.build_output_path("/tmp/project", "classify_verify", "custom-prefix", "RUNID")
    assert output_path == "/tmp/project/logs/custom-prefix_RUNID_classified.tsv"


def test_prepare_pre_ingest_run_prepares_output(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    prepared = []
    module.app.index_run = lambda *args, **kwargs: "RUNID"
    module.utils.prepare_output_file = lambda path: prepared.append(path)

    run_id, output_path = module.prepare_pre_ingest_run("custom-prefix", proj_home_path="/tmp/project")

    assert run_id == "RUNID"
    assert output_path == "/tmp/project/logs/custom-prefix_RUNID_classified.tsv"
    assert prepared == [output_path]


def test_task_update_record_creates_run_id_and_output_file(monkeypatch, base_fake_config, dummy_logger):
    module, fake_app = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    calls = {"prepared": [], "forwarded": [], "events": []}
    module.app.index_run = lambda *args, **kwargs: "RUNID"
    module.utils.prepare_output_file = lambda path: calls["prepared"].append(path)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.task_send_input_record_to_classifier = lambda message: calls["forwarded"].append(message)
    module.perf_metrics.emit_event = lambda **kwargs: calls["events"].append(kwargs)

    result = module.task_update_record({"bibcode": "B", "title": "T", "abstract": "A"})
    assert result["run_id"] == "RUNID"
    assert result["records_submitted"] == 1
    assert calls["prepared"]
    assert calls["forwarded"][0][0]["text"] == "T A"
    assert calls["events"][0]["stage"] == "ingest_enqueue"
    assert any(event["stage"] == "task_timing" and event["extra"]["name"] == "task_update_record" for event in calls["events"])


def test_task_update_record_forwards_fixed_size_sub_batches(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["CLASSIFY_STAGE_BATCH_SIZE"] = 2
    module.utils.prepare_output_file = lambda path: None
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    module.task_send_input_record_to_classifier = lambda message: forwarded.append(message)

    payload = [
        {"bibcode": "B1", "title": "T1", "abstract": "A1"},
        {"bibcode": "B2", "title": "T2", "abstract": "A2"},
        {"bibcode": "B3", "title": "T3", "abstract": "A3"},
    ]
    result = module.task_update_record(payload)
    assert result["records_submitted"] == 3
    assert [len(batch) for batch in forwarded] == [2, 1]
    assert forwarded[0][0]["run_id"] == forwarded[0][1]["run_id"]


def test_task_update_record_tracing_preserves_flow_ids_across_rebatching(
    monkeypatch, base_fake_config, dummy_logger, tmp_path
):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["DELAY_MESSAGE"] = True
    module.config["CLASSIFY_STAGE_BATCH_SIZE"] = 2
    module.utils.prepare_output_file = lambda path: None
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    trace_path = tmp_path / "message_trace.jsonl"
    module.task_update_record.request.headers = {
        "message_trace_enabled": True,
        "message_trace_path": str(trace_path),
        "record_flow_ids": ["root:0", "root:1", "root:2"],
        "trace_run_id": "RUNID",
        "trace_context_id": "ctx",
    }
    published = []

    class CaptureTask:
        name = "ClassifierPipeline.tasks.task_send_input_record_to_classifier"

        def apply_async(self, **kwargs):
            published.append(kwargs)
            return None

    module.task_send_input_record_to_classifier = CaptureTask()
    payload = [
        {"bibcode": "B1", "title": "T1", "abstract": "A1"},
        {"bibcode": "B2", "title": "T2", "abstract": "A2"},
        {"bibcode": "B3", "title": "T3", "abstract": "A3"},
    ]

    module.task_update_record(payload)

    assert [item["headers"]["record_flow_ids"] for item in published] == [
        ["root:0", "root:1"],
        ["root:2"],
    ]
    assert [item["headers"]["trace_record_ids"] for item in published] == [
        ["B1", "B2"],
        ["B3"],
    ]


def test_task_update_record_emits_batch_enqueue_metric(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["CLASSIFY_STAGE_BATCH_SIZE"] = 2
    module.utils.prepare_output_file = lambda path: None
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    events = []
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.task_send_input_record_to_classifier = lambda message: None
    module.task_update_record(
        [
            {"bibcode": "B1", "title": "T1", "abstract": "A1"},
            {"bibcode": "B2", "title": "T2", "abstract": "A2"},
            {"bibcode": "B3", "title": "T3", "abstract": "A3"},
        ]
    )
    enqueue_events = [event for event in events if event["stage"] == "ingest_enqueue"]
    assert [event["extra"]["record_count"] for event in enqueue_events] == [2, 1]
    assert enqueue_events[0]["record_id"] is None


def test_task_update_record_reuses_existing_run_id(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.prepare_output_file = lambda path: None
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.task_send_input_record_to_classifier = lambda message: None
    result = module.task_update_record({"run_id": "EXISTING", "bibcode": "B", "title": "T", "abstract": "A"})
    assert result["run_id"] == "EXISTING"


def test_task_update_record_pre_ingest_reuses_existing_run_id(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    prepared = []
    module.utils.prepare_output_file = lambda path: prepared.append(path)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.app.index_run = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("pre_ingest should reuse incoming run_id"))
    forwarded = []
    module.task_send_input_record_to_classifier = lambda message: forwarded.append(message)

    result = module.task_update_record({"title": "T", "abstract": "A", "operation_step": "pre_ingest", "run_id": "RUNID"})
    assert result["records_submitted"] == 1
    assert result["run_id"] == "RUNID"
    assert prepared and prepared[0].endswith("/logs/pre-ingest_RUNID_classified.tsv")
    assert forwarded[0][0]["operation_step"] == "pre_ingest"
    assert forwarded[0][0]["run_id"] == "RUNID"


def test_task_update_record_pre_ingest_preserves_custom_output_prefix(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    prepared = []
    forwarded = []
    module.utils.prepare_output_file = lambda path: prepared.append(path)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.app.index_run = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("pre_ingest should reuse incoming run_id"))
    module.task_send_input_record_to_classifier = lambda message: forwarded.append(message)

    result = module.task_update_record(
        {"title": "T", "abstract": "A", "operation_step": "pre_ingest", "output_path": "custom-prefix", "run_id": "RUNID"}
    )

    assert result["run_id"] == "RUNID"
    assert prepared and prepared[0].endswith("/logs/custom-prefix_RUNID_classified.tsv")
    assert forwarded and forwarded[0][0]["output_path"] == prepared[0]
    assert forwarded[0][0]["run_id"] == "RUNID"


def test_task_update_record_pre_ingest_reuses_absolute_output_path_when_run_id_present(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    prepared = []
    ensured = []
    forwarded = []
    warnings = []
    module.utils.prepare_output_file = lambda path: prepared.append(path)
    module.utils.ensure_output_file = lambda path: ensured.append(path)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.app.index_run = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("existing pre_ingest run should reuse incoming run_id"))
    module.task_send_input_record_to_classifier = lambda message: forwarded.append(message)
    module.logger.warning = lambda message, *args: warnings.append(message % args if args else message)

    result = module.task_update_record(
        {"title": "T", "abstract": "A", "operation_step": "pre_ingest", "output_path": "/tmp/project/logs/custom-prefix_RUNID_classified.tsv", "run_id": "RUNID"}
    )

    assert result["run_id"] == "RUNID"
    assert prepared == []
    assert ensured == []
    assert forwarded and forwarded[0][0]["output_path"] == "/tmp/project/logs/custom-prefix_RUNID_classified.tsv"
    assert forwarded[0][0]["run_id"] == "RUNID"
    assert warnings == []


def test_task_update_record_pre_ingest_legacy_replay_without_run_id_ensures_output(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    prepared = []
    ensured = []
    forwarded = []
    warnings = []
    module.utils.prepare_output_file = lambda path: prepared.append(path)
    module.utils.ensure_output_file = lambda path: ensured.append(path)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.app.index_run = lambda *args, **kwargs: "RUNID"
    module.task_send_input_record_to_classifier = lambda message: forwarded.append(message)
    module.logger.warning = lambda message, *args: warnings.append(message % args if args else message)

    result = module.task_update_record(
        {"title": "T", "abstract": "A", "operation_step": "pre_ingest", "output_path": "/tmp/project/logs/custom-prefix_RUNID_classified.tsv"}
    )

    assert result["run_id"] == "RUNID"
    assert prepared == []
    assert ensured == ["/tmp/project/logs/custom-prefix_RUNID_classified.tsv"]
    assert forwarded and forwarded[0][0]["output_path"] == "/tmp/project/logs/custom-prefix_RUNID_classified.tsv"
    assert forwarded[0][0]["run_id"] == "RUNID"
    assert warnings and "missing `run_id`" in warnings[0]


def test_task_update_record_uses_delay_when_enabled(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["DELAY_MESSAGE"] = True
    module.utils.prepare_output_file = lambda path: None
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    recorded = []

    def capture(message):
        recorded.append(message)

    capture.delay = capture
    module.task_send_input_record_to_classifier = capture
    module.task_update_record({"bibcode": "B", "title": "T", "abstract": "A"})
    assert recorded


def test_task_send_input_record_to_classifier_real_inference(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.classify_record_from_scores = lambda record: {**record, "classified": True}
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    events = []
    forwarded = []
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.classifier = types.SimpleNamespace(batch_score_SciX_categories=lambda texts, **kwargs: ([["Astronomy"]], [[0.9]]))
    message = {"bibcode": "B", "title": "T", "abstract": "A", "run_id": "R"}
    module.task_send_input_record_to_classifier(message)
    assert forwarded[0][0]["categories"] == ["Astronomy"]
    assert forwarded[0][0]["scores"] == [0.9]
    assert events[0]["stage"] == "classify"
    assert any(event["stage"] == "task_timing" and event["extra"]["name"] == "task_send_input_record_to_classifier" for event in events)


def test_pre_ingest_fingerprint_normalizes_whitespace_and_includes_run_id(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    record_one = {"run_id": "R", "title": "  T  one ", "abstract": "A   two"}
    record_two = {"run_id": "R", "title": "T one", "abstract": "A two"}
    record_three = {"run_id": "R2", "title": "T one", "abstract": "A two"}

    assert module.pre_ingest_state._pre_ingest_fingerprint(record_one) == module.pre_ingest_state._pre_ingest_fingerprint(record_two)
    assert module.pre_ingest_state._pre_ingest_fingerprint(record_one) != module.pre_ingest_state._pre_ingest_fingerprint(record_three)


def test_pre_ingest_fingerprint_prefers_bibcode_over_text(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    record_one = {"run_id": "R", "bibcode": "  B1 ", "title": "T one", "abstract": "A one"}
    record_two = {"run_id": "R", "bibcode": "B1", "title": "Different", "abstract": "Different"}
    record_three = {"run_id": "R2", "bibcode": "B1", "title": "T one", "abstract": "A one"}

    assert module.pre_ingest_state._pre_ingest_fingerprint(record_one) == module.pre_ingest_state._pre_ingest_fingerprint(record_two)
    assert module.pre_ingest_state._pre_ingest_fingerprint(record_one) != module.pre_ingest_state._pre_ingest_fingerprint(record_three)


def test_pre_ingest_fingerprint_prefers_scix_id_over_text(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    record_one = {"run_id": "R", "scix_id": " scix:1 ", "title": "T one", "abstract": "A one"}
    record_two = {"run_id": "R", "scix_id": "scix:1", "title": "Different", "abstract": "Different"}
    record_three = {"run_id": "R2", "scix_id": "scix:1", "title": "T one", "abstract": "A one"}

    assert module.pre_ingest_state._pre_ingest_fingerprint(record_one) == module.pre_ingest_state._pre_ingest_fingerprint(record_two)
    assert module.pre_ingest_state._pre_ingest_fingerprint(record_one) != module.pre_ingest_state._pre_ingest_fingerprint(record_three)


def test_task_send_input_record_to_classifier_real_inference_batch(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    module.config["CLASSIFIER_PRE_FORWARD_BATCH_SIZE"] = 2
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.classify_record_from_scores = lambda record: {**record, "classified": True}
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    calls = []
    events = []
    forwarded = []
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.classifier = types.SimpleNamespace(
        batch_score_SciX_categories=lambda texts, **kwargs: (calls.append(list(texts)) or ([["Astronomy"], ["Heliophysics"]], [[0.9], [0.8]]))
    )
    message = [
        {"bibcode": "B1", "title": "T1", "abstract": "A1", "run_id": "R"},
        {"bibcode": "B2", "title": "T2", "abstract": "A2", "run_id": "R"},
    ]
    module.task_send_input_record_to_classifier(message)
    assert calls == [["T1 A1", "T2 A2"]]
    assert [record["categories"] for record in forwarded[0]] == [["Astronomy"], ["Heliophysics"]]


def test_task_send_input_record_to_classifier_skips_replayed_anonymous_pre_ingest(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    calls = []

    module.classifier = types.SimpleNamespace(
        batch_score_SciX_categories=lambda texts, **kwargs: (calls.append(list(texts)) or ([["Astronomy"]], [[0.9]]))
    )
    module.task_index_classified_record = lambda message: forwarded.append(message)

    message = {
        "title": "T",
        "abstract": "A",
        "operation_step": "pre_ingest",
        "run_id": "R",
        "output_path": str(tmp_path / "out.tsv"),
    }

    module.task_send_input_record_to_classifier(message)
    module.task_send_input_record_to_classifier(message)

    assert calls == [["T A"]]
    assert len(forwarded) == 1


def test_task_send_input_record_to_classifier_skips_replayed_identified_pre_ingest(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    calls = []

    module.classifier = types.SimpleNamespace(
        batch_score_SciX_categories=lambda texts, **kwargs: (calls.append(list(texts)) or ([["Astronomy"]], [[0.9]]))
    )
    module.task_index_classified_record = lambda message: forwarded.append(message)

    message = {
        "bibcode": "B1",
        "title": "T",
        "abstract": "A",
        "operation_step": "pre_ingest",
        "run_id": "R",
        "output_path": str(tmp_path / "out.tsv"),
    }

    module.task_send_input_record_to_classifier(message)
    module.task_send_input_record_to_classifier(message)

    assert calls == [["T A"]]
    assert len(forwarded) == 1


def test_task_send_input_record_to_classifier_only_classifies_new_anonymous_pre_ingest_records(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message] if isinstance(message, list) else [dict(message)]
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    calls = []

    def batch_score(texts, **kwargs):
        calls.append(list(texts))
        return [[f"cat-{index}"] for index, _ in enumerate(texts, 1)], [[0.9] for _ in texts]

    module.classifier = types.SimpleNamespace(batch_score_SciX_categories=batch_score)
    module.task_index_classified_record = lambda message: forwarded.append(message)

    output_path = str(tmp_path / "out.tsv")
    duplicate = {"title": "T1", "abstract": "A1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path}
    fresh = {"title": "T2", "abstract": "A2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path}

    module.task_send_input_record_to_classifier(duplicate)
    module.task_send_input_record_to_classifier([duplicate, fresh])

    assert calls == [["T1 A1"], ["T2 A2"]]
    assert [record["title"] for record in forwarded[1]] == ["T2"]


def test_task_send_input_record_to_classifier_only_classifies_new_identified_pre_ingest_records(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message] if isinstance(message, list) else [dict(message)]
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    calls = []

    def batch_score(texts, **kwargs):
        calls.append(list(texts))
        return [[f"cat-{index}"] for index, _ in enumerate(texts, 1)], [[0.9] for _ in texts]

    module.classifier = types.SimpleNamespace(batch_score_SciX_categories=batch_score)
    module.task_index_classified_record = lambda message: forwarded.append(message)

    output_path = str(tmp_path / "out.tsv")
    duplicate = {"bibcode": "B1", "title": "T1", "abstract": "A1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path}
    fresh = {"bibcode": "B2", "title": "T2", "abstract": "A2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path}

    module.task_send_input_record_to_classifier(duplicate)
    module.task_send_input_record_to_classifier([duplicate, fresh])

    assert calls == [["T1 A1"], ["T2 A2"]]
    assert [record["bibcode"] for record in forwarded[1]] == ["B2"]


def test_task_send_input_record_to_classifier_honors_pre_forward_batch_size(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    module.config["CLASSIFIER_PRE_FORWARD_BATCH_SIZE"] = 2
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    calls = []

    def batch_score(texts, **kwargs):
        calls.append({"texts": list(texts), "kwargs": dict(kwargs)})
        categories = [[f"cat-{text.split()[0]}"] for text in texts]
        scores = [[float(len(text))] for text in texts]
        return categories, scores

    module.classifier = types.SimpleNamespace(batch_score_SciX_categories=batch_score)
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.task_send_input_record_to_classifier(
        [
            {"bibcode": "B1", "title": "T1", "abstract": "A1", "run_id": "R"},
            {"bibcode": "B2", "title": "T2", "abstract": "A2", "run_id": "R"},
            {"bibcode": "B3", "title": "T3", "abstract": "A3", "run_id": "R"},
        ]
    )
    assert [call["texts"] for call in calls] == [["T1 A1", "T2 A2"], ["T3 A3"]]
    assert [call["kwargs"]["configured_record_batch_size"] for call in calls] == [2, 1]
    assert [record["categories"] for record in forwarded[0]] == [["cat-T1"], ["cat-T2"], ["cat-T3"]]


def test_task_send_input_record_to_classifier_passes_model_inference_batch_size(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    module.config["CLASSIFIER_PRE_FORWARD_BATCH_SIZE"] = 2
    module.config["MODEL_INFERENCE_BATCH_SIZE"] = 16
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    captured = {}
    module.classifier = types.SimpleNamespace(
        batch_score_SciX_categories=lambda texts, **kwargs: (
            captured.update(kwargs) or ([["Astronomy"], ["Heliophysics"]], [[0.9], [0.8]])
        )
    )
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.task_send_input_record_to_classifier(
        [
            {"bibcode": "B1", "title": "T1", "abstract": "A1", "run_id": "R"},
            {"bibcode": "B2", "title": "T2", "abstract": "A2", "run_id": "R"},
        ]
    )
    assert captured["configured_record_batch_size"] == 2
    assert captured["model_inference_batch_size"] == 16
    assert forwarded


def test_resolve_positive_int_config_falls_back_for_invalid_values(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["CLASSIFIER_PRE_FORWARD_BATCH_SIZE"] = 0
    assert module._resolve_positive_int_config("CLASSIFIER_PRE_FORWARD_BATCH_SIZE", 7) == 7
    module.config["CLASSIFIER_PRE_FORWARD_BATCH_SIZE"] = -1
    assert module._resolve_positive_int_config("CLASSIFIER_PRE_FORWARD_BATCH_SIZE", 7) == 7
    module.config["CLASSIFIER_PRE_FORWARD_BATCH_SIZE"] = "bad"
    assert module._resolve_positive_int_config("CLASSIFIER_PRE_FORWARD_BATCH_SIZE", 7) == 7


def test_task_send_input_record_to_classifier_mixed_fake_and_real_batch(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.return_fake_data = lambda record: {**record, "categories": ["fake"], "scores": [1.0]}
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    forwarded = []
    calls = []
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.classifier = types.SimpleNamespace(
        batch_score_SciX_categories=lambda texts, **kwargs: (calls.append(list(texts)) or ([["Astronomy"]], [[0.9]]))
    )
    module.task_send_input_record_to_classifier(
        [
            {"bibcode": "B1", "title": "T1", "abstract": "A1", "run_id": "R"},
            {"bibcode": "B2", "title": "T2", "abstract": "A2", "run_id": "R", "fake_data": True},
        ]
    )
    assert calls == [["T1 A1"]]
    assert [record["categories"] for record in forwarded[0]] == [["Astronomy"], ["fake"]]


def test_task_send_input_record_to_classifier_preserves_input_order(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.utils.return_fake_data = lambda record: {**record, "categories": ["fake"], "scores": [1.0]}
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    forwarded = []
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.classifier = types.SimpleNamespace(
        batch_score_SciX_categories=lambda texts, **kwargs: ([["Astronomy"], ["Heliophysics"]], [[0.9], [0.8]])
    )
    module.task_send_input_record_to_classifier(
        [
            {"bibcode": "B1", "title": "T1", "abstract": "A1", "run_id": "R"},
            {"bibcode": "B2", "title": "T2", "abstract": "A2", "run_id": "R", "fake_data": True},
            {"bibcode": "B3", "title": "T3", "abstract": "A3", "run_id": "R"},
        ]
    )
    assert [record["bibcode"] for record in forwarded[0]] == ["B1", "B2", "B3"]
    assert [record["categories"] for record in forwarded[0]] == [["Astronomy"], ["fake"], ["Heliophysics"]]


def test_task_send_input_record_to_classifier_fake_data_config(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = True
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.return_fake_data = lambda record: {**record, "categories": ["fake"], "scores": [1.0]}
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.task_send_input_record_to_classifier({"bibcode": "B", "title": "T", "abstract": "A", "run_id": "R"})
    assert forwarded[0][0]["categories"] == ["fake"]


def test_task_send_input_record_to_classifier_fake_data_env_override(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.setenv("PERF_FORCE_FAKE_DATA", "true")
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.return_fake_data = lambda record: {**record, "categories": ["fake"], "scores": [1.0]}
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.task_send_input_record_to_classifier({"bibcode": "B", "title": "T", "abstract": "A", "run_id": "R"})
    assert forwarded[0][0]["categories"] == ["fake"]


def test_task_send_input_record_to_classifier_fake_data_record_override(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.return_fake_data = lambda record: {**record, "categories": ["fake"], "scores": [1.0]}
    module.utils.classify_record_from_scores = lambda record: record
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    module.task_index_classified_record = lambda message: forwarded.append(message)
    module.task_send_input_record_to_classifier({"bibcode": "B", "title": "T", "abstract": "A", "run_id": "R", "fake_data": True})
    assert forwarded[0][0]["categories"] == ["fake"]


def test_task_send_input_record_to_classifier_emits_error_metric_without_unboundlocalerror(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.config["FAKE_DATA"] = False
    monkeypatch.delenv("PERF_FORCE_FAKE_DATA", raising=False)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.utils.classify_record_from_scores = lambda record: record
    events = []
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.classifier = types.SimpleNamespace(
        batch_score_SciX_categories=lambda texts, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    with pytest.raises(RuntimeError, match="boom"):
        module.task_send_input_record_to_classifier({"bibcode": "B", "title": "T", "abstract": "A", "run_id": "R"})

    classify_events = [event for event in events if event["stage"] == "classify"]
    assert classify_events
    assert classify_events[0]["status"] == "error"


def test_task_index_classified_record_classify_verify_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.index_record = lambda record: (record, "record_indexed")
    module.perf_metrics.emit_event = lambda **kwargs: None
    calls = []
    module.utils.add_record_to_output_file = lambda record: calls.append(record)
    module.task_index_classified_record({"bibcode": "B", "operation_step": "classify_verify", "run_id": "R"})
    assert calls and calls[0]["bibcode"] == "B"


def test_task_index_classified_record_processes_all_records_in_batch(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    indexed = []
    events = []
    module.app.index_records_batch = lambda records: [(indexed.append(record["bibcode"]) or (record, "record_indexed")) for record in records]
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.utils.add_record_to_output_file = lambda record: None
    module.task_index_classified_record(
        [
            {"bibcode": "B1", "operation_step": "classify_verify", "run_id": "R"},
            {"bibcode": "B2", "operation_step": "classify_verify", "run_id": "R"},
        ]
    )
    assert indexed == ["B1", "B2"]
    assert any(event["stage"] == "task_timing" and event["extra"]["name"] == "task_index_classified_record" for event in events)


def test_task_index_classified_record_classify_path(monkeypatch, base_fake_config, dummy_logger):
    module, fake_app = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.index_record = lambda record: (record, "record_indexed")
    module.perf_metrics.emit_event = lambda **kwargs: None
    app_calls = []
    resend_calls = []
    module.app.add_record_to_output_file = lambda record: app_calls.append(record)
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.task_resend_to_master = lambda message: resend_calls.append(message)
    module.task_index_classified_record({"bibcode": "B", "operation_step": "classify", "run_id": "R"})
    assert app_calls and resend_calls


def test_task_index_classified_record_classify_batch_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.app.index_records_batch = lambda records: [(record, "record_indexed") for record in records]
    module.perf_metrics.emit_event = lambda **kwargs: None
    app_calls = []
    resend_calls = []
    module.app.add_record_to_output_file = lambda record: app_calls.append(record["bibcode"])
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.task_resend_to_master = lambda message: resend_calls.append(message[0]["bibcode"])
    module.task_index_classified_record(
        [
            {"bibcode": "B1", "operation_step": "classify", "run_id": "R"},
            {"bibcode": "B2", "operation_step": "classify", "run_id": "R"},
        ]
    )
    assert app_calls == ["B1", "B2"]
    assert resend_calls == ["B1", "B2"]


def test_task_index_classified_record_skips_replayed_side_effects(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.index_records_batch = lambda records: [(records[0], "record_already_indexed")]
    events = []
    output_calls = []
    resend_calls = []
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.app.add_record_to_output_file = lambda record: output_calls.append(record)
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.task_resend_to_master = lambda message: resend_calls.append(message)
    module.task_index_classified_record.request.delivery_info = {
        "routing_key": "index-record",
        "redelivered": True,
    }

    module.task_index_classified_record(
        {"bibcode": "B", "operation_step": "classify", "run_id": "R"}
    )

    assert output_calls == []
    assert resend_calls == []
    assert not any(event["stage"] == "index" for event in events)
    skip_event = next(event for event in events if event["stage"] == "idempotency_skip")
    assert skip_event["record_id"] == "B"
    assert skip_event["extra"]["redelivered"] is True
    assert skip_event["extra"]["routing_key"] == "index-record"


def test_task_index_classified_record_skips_replayed_classify_verify_output(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.index_records_batch = lambda records: [(records[0], "record_already_indexed")]
    output_calls = []
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.utils.add_record_to_output_file = lambda record: output_calls.append(record)

    module.task_index_classified_record(
        {"bibcode": "B", "operation_step": "classify_verify", "run_id": "R"}
    )

    assert output_calls == []


def test_task_index_classified_record_flushes_touched_output_paths_once_per_batch(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.app.index_records_batch = lambda records: [(record, "record_indexed") for record in records]
    module.perf_metrics.emit_event = lambda **kwargs: None
    flushed = []
    module.utils.add_record_to_output_file = lambda record: None
    module.utils.flush_output_file = lambda output_path=None: flushed.append(output_path)
    module.task_index_classified_record(
        [
            {"bibcode": "B1", "operation_step": "classify_verify", "run_id": "R", "output_path": "out.tsv"},
            {"bibcode": "B2", "operation_step": "classify_verify", "run_id": "R", "output_path": "out.tsv"},
        ]
    )
    assert flushed == ["out.tsv"]


def test_task_index_classified_record_pre_ingest_without_identifiers_writes_output_only(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.app.index_record = lambda record: (_ for _ in ()).throw(AssertionError("pre_ingest should not index records"))
    module.app.index_records_batch = lambda records: (_ for _ in ()).throw(AssertionError("pre_ingest should not batch index"))
    written = []
    resent = []
    flushed = []
    module.utils.add_record_to_output_file = lambda record: written.append(record["title"])
    module.utils.flush_output_file = lambda output_path=None: flushed.append(output_path)
    module.task_resend_to_master = lambda message: resent.append(message)

    output_path = str(tmp_path / "out.tsv")
    module.task_index_classified_record(
        [
            {"title": "T1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
            {"title": "T2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
        ]
    )

    assert written == ["T1", "T2"]
    assert resent == []
    assert flushed == [output_path]


def test_task_index_classified_record_pre_ingest_without_identifiers_skips_replayed_rows(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.app.index_record = lambda record: (_ for _ in ()).throw(AssertionError("pre_ingest should not index records"))
    module.app.index_records_batch = lambda records: (_ for _ in ()).throw(AssertionError("pre_ingest should not batch index"))
    written = []
    flushed = []
    module.utils.add_record_to_output_file = lambda record: written.append(record["title"])
    module.utils.flush_output_file = lambda output_path=None: flushed.append(output_path)
    module.task_resend_to_master = lambda message: None

    output_path = str(tmp_path / "out.tsv")
    payload = [
        {"title": "T1", "abstract": "A1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
        {"title": "T2", "abstract": "A2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
    ]

    module.task_index_classified_record(payload)
    module.task_index_classified_record(payload)

    assert written == ["T1", "T2"]
    assert flushed == [output_path]


def test_task_index_classified_record_pre_ingest_with_identifiers_skips_replayed_rows(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.perf_metrics.emit_event = lambda **kwargs: None
    indexed = []
    written = []
    flushed = []
    module.app.index_record = lambda record: (_ for _ in ()).throw(AssertionError("identified pre_ingest should batch index"))
    module.app.index_records_batch = lambda records: [(indexed.append(record["bibcode"]) or (record, "record_indexed")) for record in records]
    module.utils.add_record_to_output_file = lambda record: written.append(record["bibcode"])
    module.utils.flush_output_file = lambda output_path=None: flushed.append(output_path)
    module.task_resend_to_master = lambda message: None

    output_path = str(tmp_path / "out.tsv")
    payload = [
        {"bibcode": "B1", "title": "T1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
        {"bibcode": "B2", "title": "T2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
    ]

    module.task_index_classified_record(payload)
    module.task_index_classified_record(payload)

    assert indexed == ["B1", "B2"]
    assert written == ["B1", "B2"]
    assert flushed == [output_path]


def test_task_index_classified_record_pre_ingest_with_scix_id_skips_replayed_rows(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.perf_metrics.emit_event = lambda **kwargs: None
    indexed = []
    written = []
    flushed = []
    module.app.index_record = lambda record: (_ for _ in ()).throw(AssertionError("identified pre_ingest should batch index"))
    module.app.index_records_batch = lambda records: [(indexed.append(record["scix_id"]) or (record, "record_indexed")) for record in records]
    module.utils.add_record_to_output_file = lambda record: written.append(record["scix_id"])
    module.utils.flush_output_file = lambda output_path=None: flushed.append(output_path)
    module.task_resend_to_master = lambda message: None

    output_path = str(tmp_path / "out.tsv")
    payload = [
        {"scix_id": "scix:1", "title": "T1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
        {"scix_id": "scix:2", "title": "T2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
    ]

    module.task_index_classified_record(payload)
    module.task_index_classified_record(payload)

    assert indexed == ["scix:1", "scix:2"]
    assert written == ["scix:1", "scix:2"]
    assert flushed == [output_path]


def test_task_index_classified_record_pre_ingest_with_identifiers_batch_indexes_records(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.perf_metrics.emit_event = lambda **kwargs: None
    indexed = []
    written = []
    resent = []
    flushed = []
    module.app.index_record = lambda record: (_ for _ in ()).throw(AssertionError("identified pre_ingest should batch index"))
    module.app.index_records_batch = lambda records: [(indexed.append(record["bibcode"]) or (record, "record_indexed")) for record in records]
    module.utils.add_record_to_output_file = lambda record: written.append(record["bibcode"])
    module.utils.flush_output_file = lambda output_path=None: flushed.append(output_path)
    module.task_resend_to_master = lambda message: resent.append(message)

    output_path = str(tmp_path / "out.tsv")
    module.task_index_classified_record(
        [
            {"bibcode": "B1", "title": "T1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
            {"bibcode": "B2", "title": "T2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
        ]
    )

    assert indexed == ["B1", "B2"]
    assert written == ["B1", "B2"]
    assert resent == []
    assert flushed == [output_path]


def test_task_index_classified_record_pre_ingest_mixed_identifiers_preserves_order(monkeypatch, base_fake_config, dummy_logger, tmp_path):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    module.perf_metrics.emit_event = lambda **kwargs: None
    indexed_batches = []
    written = []
    resent = []
    flushed = []

    def batch_index(records):
        indexed_batches.append([record.get("bibcode") or record.get("scix_id") for record in records])
        return [(record, "record_indexed") for record in records]

    module.app.index_record = lambda record: (_ for _ in ()).throw(AssertionError("mixed pre_ingest should not per-record index"))
    module.app.index_records_batch = batch_index
    module.utils.add_record_to_output_file = lambda record: written.append(record.get("bibcode") or record.get("scix_id") or record["title"])
    module.utils.flush_output_file = lambda output_path=None: flushed.append(output_path)
    module.task_resend_to_master = lambda message: resent.append(message)

    output_path = str(tmp_path / "out.tsv")
    module.task_index_classified_record(
        [
            {"title": "No ID 1", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
            {"bibcode": "B1", "title": "With ID", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
            {"title": "No ID 2", "operation_step": "pre_ingest", "run_id": "R", "output_path": output_path},
        ]
    )

    assert indexed_batches == [["B1"]]
    assert written == ["No ID 1", "B1", "No ID 2"]
    assert resent == []
    assert flushed == [output_path]


def test_task_index_classified_record_falls_back_to_per_record_for_validation_batch(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(item) for item in message]
    indexed = []
    module.app.index_record = lambda record: (indexed.append(record["bibcode"]) or (record, "record_validated"))
    module.app.index_records_batch = lambda records: (_ for _ in ()).throw(AssertionError("should not batch validation"))
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    module.task_resend_to_master = lambda message: None
    module.task_index_classified_record(
        [
            {"bibcode": "B1", "operation_step": "validate", "run_id": "R"},
            {"bibcode": "B2", "operation_step": "validate", "run_id": "R"},
        ]
    )
    assert indexed == ["B1", "B2"]


def test_task_index_classified_record_validated_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.index_record = lambda record: (record, "record_validated")
    module.perf_metrics.emit_event = lambda **kwargs: None
    module.utils.list_to_ClassifyRequestRecordList = lambda payload: payload
    resend_calls = []
    module.task_resend_to_master = lambda message: resend_calls.append(message)
    module.task_index_classified_record({"bibcode": "B", "operation_step": "validate", "run_id": "R"})
    assert resend_calls


def test_out_message_converts_and_forwards(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    forwarded = []
    module.utils.dict_to_ClassifyResponseRecord = lambda message: {"wrapped": message}
    module.app.forward_message = lambda message: forwarded.append(message)
    module.out_message({"bibcode": "B"})
    assert forwarded == [{"wrapped": {"bibcode": "B"}}]


def test_out_message_uses_caller_owned_connection(monkeypatch, base_fake_config, dummy_logger):
    module, fake_app = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    publish_calls = []
    connection = object()
    fake_app.forward_message_dict["default"]["forward message"].apply_async = (
        lambda *args, **kwargs: publish_calls.append((args, kwargs))
    )

    module.out_message({"bibcode": "B"}, connection=connection)

    args, kwargs = publish_calls[0]
    assert args == ()
    assert kwargs["args"] == ({"wrapped": {"bibcode": "B"}},)
    assert kwargs["kwargs"] == {}
    assert kwargs["connection"] is connection
    assert kwargs["retry"] is True
    assert kwargs["retry_policy"] == module.MASTER_PUBLISH_RETRY_POLICY


def test_create_master_forwarding_connection_enables_confirms(monkeypatch, base_fake_config, dummy_logger):
    module, fake_app = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    calls = []
    connection = object()
    monkeypatch.setattr(
        module,
        "Connection",
        lambda broker, **kwargs: (calls.append((broker, kwargs)) or connection),
    )

    assert module._create_master_forwarding_connection() is connection
    assert calls == [
        (
            fake_app.forward_message_dict["default"]["broker"],
            {"transport_options": {"confirm_publish": True}},
        )
    ]


def test_task_message_to_master_dict_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    calls = []
    events = []
    module.out_message = lambda message, connection=None: calls.append(message)
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.task_message_to_master({"bibcode": "B", "run_id": "R"})
    assert calls == [{"bibcode": "B", "run_id": "R"}]
    assert events[0]["stage"] == "forward"


def test_task_message_to_master_list_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    calls = []
    events = []
    payload = [{"bibcode": "B1", "run_id": "R"}, {"bibcode": "B2", "run_id": "R"}]
    module.out_message = lambda message, connection=None: calls.append(message)
    module.perf_metrics.emit_event = lambda **kwargs: events.append(kwargs)
    module.task_message_to_master(payload)
    assert calls == payload
    forward_events = [event for event in events if event["stage"] == "forward"]
    assert len(forward_events) == 2


def test_task_resend_to_master_bibcode_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.query_final_collection_table = lambda **kwargs: [{"bibcode": "B"}]
    connection = FakeForwardingConnection()
    module._create_master_forwarding_connection = lambda: connection
    forwarded = []
    module._send_message_to_master = lambda message, connection=None: forwarded.append((message, connection))
    module.task_resend_to_master({"bibcode": "B"})
    assert forwarded == [({"bibcode": "B"}, connection)]
    assert connection.ensure_calls == [{"max_retries": 3}]
    assert connection.closed is True


def test_task_resend_to_master_scix_id_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.query_final_collection_table = lambda **kwargs: [{"scix_id": "S"}]
    connection = FakeForwardingConnection()
    module._create_master_forwarding_connection = lambda: connection
    forwarded = []
    module._send_message_to_master = lambda message, connection=None: forwarded.append((message, connection))
    module.task_resend_to_master({"scix_id": "S"})
    assert forwarded == [({"scix_id": "S"}, connection)]
    assert connection.closed is True


def test_task_resend_to_master_run_id_path(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.query_final_collection_table = lambda **kwargs: [{"bibcode": "B1"}, {"bibcode": "B2"}]
    connection = FakeForwardingConnection()
    module._create_master_forwarding_connection = lambda: connection
    forwarded = []
    module._send_message_to_master = lambda message, connection=None: forwarded.append((message, connection))
    module.task_resend_to_master({"run_id": "R"})
    assert forwarded == [
        ({"bibcode": "B1"}, connection),
        ({"bibcode": "B2"}, connection),
    ]
    assert connection.ensure_calls == [{"max_retries": 3}]
    assert connection.closed is True


@pytest.mark.parametrize("failure", [RuntimeError("publish failed"), KeyboardInterrupt()])
def test_task_resend_to_master_closes_connection_after_publish_failure(
    monkeypatch, base_fake_config, dummy_logger, failure
):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.query_final_collection_table = lambda **kwargs: [{"bibcode": "B1"}, {"bibcode": "B2"}]
    connection = FakeForwardingConnection()
    module._create_master_forwarding_connection = lambda: connection

    def fail_on_second_record(message, connection=None):
        if message["bibcode"] == "B2":
            raise failure

    module._send_message_to_master = fail_on_second_record

    with pytest.raises(type(failure)):
        module.task_resend_to_master({"run_id": "R"})

    assert connection.closed is True


def test_task_resend_validated_to_master_forwards_recent_records(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.app.query_recently_validated_final_collection_table = lambda **kwargs: [
        {"bibcode": "B1", "collections": ["Astronomy"]},
        {"scix_id": "S2", "collections": ["Physics"]},
    ]
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    module.task_message_to_master = lambda message: forwarded.append(message)

    module.task_resend_validated_to_master(7)

    assert forwarded == [
        {"bibcode": "B1", "collections": ["Astronomy"]},
        {"scix_id": "S2", "collections": ["Physics"]},
    ]


def test_task_resend_validated_to_master_forwards_nothing_for_empty_result(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.app.query_recently_validated_final_collection_table = lambda **kwargs: []
    module.perf_metrics.emit_event = lambda **kwargs: None
    forwarded = []
    module.task_message_to_master = lambda message: forwarded.append(message)

    module.task_resend_validated_to_master(7)

    assert forwarded == []


def test_task_update_validated_records_forwards_successes(monkeypatch, base_fake_config, dummy_logger):
    module, _ = _import_tasks_module(monkeypatch, base_fake_config, dummy_logger)
    module.utils.classifyRequestRecordList_to_list = lambda message: [dict(message)]
    module.app.update_validated_records = lambda run_id: ([{"bibcode": "B"}], ["success"])
    forwarded = []
    module.task_message_to_master = lambda message: forwarded.append(message)
    module.task_update_validated_records({"run_id": "R"})
    assert forwarded == [{"bibcode": "B"}]
