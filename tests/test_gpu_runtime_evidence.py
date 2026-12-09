import ctypes
import json
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.gpu_runtime_evidence import (
    RuntimeEvidenceExtension, current_cuda_identity, runtime_evidence_diagnostics,
    verify_runtime_evidence,
)
from src.vllm_engine import LOW_MODEL, MODEL_SPECS
from src.worker_manager import MultiWorkerManager

GPU = 'GPU-00000000-0000-0000-0000-000000000001'


class Driver:
    def __init__(self, *, count=1, ordinal=0, context=123, error=None):
        def call(name, action):
            def execute(*args):
                if name == error:
                    return 1
                action(*args)
                return 0
            return execute
        self.cuCtxGetCurrent = call('context', lambda ptr: setattr(ptr._obj, 'value', context))
        self.cuDeviceGetCount = call('count', lambda ptr: setattr(ptr._obj, 'value', count))
        self.cuCtxGetDevice = call('device', lambda ptr: setattr(ptr._obj, 'value', ordinal))
        self.cuDeviceGetUuid = call('uuid', lambda ptr, device: ctypes.memmove(
            ptr, uuid.UUID(GPU[4:]).bytes, 16))


class RuntimeEvidenceTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix" and Path("/proc/self/stat").exists(), "Linux /proc required")
    def test_process_rows_reports_current_process_ancestry(self):
        row = next(row for row in MultiWorkerManager._process_rows() if row["pid"] == os.getpid())
        self.assertEqual(
            {key: row[key] for key in ("pid", "ppid", "pgid")},
            {"pid": os.getpid(), "ppid": os.getppid(), "pgid": os.getpgrp()},
        )
        self.assertGreater(row["start_ticks"], 0)

    def setUp(self):
        self.worker = SimpleNamespace(id='small-0', model=LOW_MODEL, gpu_uuid=GPU)
        self.rows = [{'pid': 30, 'ppid': 12, 'pgid': 30},
                     {'pid': 127, 'ppid': 30, 'pgid': 30}]
        self.record = {'schema_version': 1, 'source': 'vllm_initialized_cuda_context',
                       'worker_id': 'small-0', 'model': LOW_MODEL,
                       'revision': MODEL_SPECS[LOW_MODEL]['revision'],
                       'nonce': 'launch-1', 'pid': 127, 'ppid': 30, 'pgid': 30,
                       'start_ticks': 456, 'visible_device_count': 1,
                       'cuda_ordinal': 0, 'gpu_uuid': GPU}

    def test_cuda_driver_reads_context_and_physical_uuid(self):
        self.assertEqual(current_cuda_identity(Driver()), {
            'visible_device_count': 1, 'cuda_ordinal': 0, 'gpu_uuid': GPU})
        for failure in ('context', 'count', 'device', 'uuid'):
            with self.subTest(failure=failure), self.assertRaises(RuntimeError):
                current_cuda_identity(Driver(error=failure))
        with self.assertRaisesRegex(RuntimeError, 'initialized context'):
            current_cuda_identity(Driver(context=None))

    def test_hook_writes_only_observed_context_identity_and_whitelisted_fields(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'INFERENCE_GPU_EXPECTED_UUID': GPU, 'INFERENCE_GPU_WORKER_ID': 'small-0',
                'INFERENCE_GPU_EVIDENCE_NONCE': 'launch-1', 'INFERENCE_GPU_EVIDENCE_DIR': directory,
                'WORKER_SMALL_0_TOKEN': 'never-persist-this'}), \
                patch('src.gpu_runtime_evidence.current_cuda_identity', return_value={
                    'visible_device_count': 1, 'cuda_ordinal': 0, 'gpu_uuid': GPU}), \
                patch('src.gpu_runtime_evidence.process_start_ticks', return_value=456):
            fake_worker = SimpleNamespace(model_config=SimpleNamespace(
                model=LOW_MODEL, revision=MODEL_SPECS[LOW_MODEL]['revision']))
            RuntimeEvidenceExtension.init_worker_extension(fake_worker)
            paths = list(Path(directory).iterdir())
            self.assertEqual(len(paths), 1)
            payload = paths[0].read_text()
            self.assertNotIn('never-persist-this', payload)
            record = json.loads(payload)
            self.assertEqual(record['pid'], os.getpid())
            self.assertEqual(record['gpu_uuid'], GPU)

    def test_hook_rejects_wrong_uuid_extra_devices_and_nonzero_ordinal(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'INFERENCE_GPU_EXPECTED_UUID': GPU, 'INFERENCE_GPU_EVIDENCE_DIR': directory}):
            for field, value in [('gpu_uuid', 'GPU-wrong'), ('visible_device_count', 2),
                                 ('cuda_ordinal', 1)]:
                identity = {'visible_device_count': 1, 'cuda_ordinal': 0, 'gpu_uuid': GPU}
                identity[field] = value
                with self.subTest(field=field), \
                        patch('src.gpu_runtime_evidence.current_cuda_identity', return_value=identity), \
                        self.assertRaises(RuntimeError):
                    RuntimeEvidenceExtension.init_worker_extension(SimpleNamespace())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def verify(self, directory, rows=None):
        with patch('src.gpu_runtime_evidence.process_start_ticks', return_value=456):
            return verify_runtime_evidence(directory, self.worker, 'launch-1', 30,
                                           self.rows if rows is None else rows)

    def test_owned_runtime_record_does_not_depend_on_provider_pid(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, '127.json').write_text(json.dumps(self.record))
            self.assertEqual(self.verify(directory)['pid'], 127)

    def test_runtime_identity_conflict_reports_safe_mismatched_fields(self):
        diagnostic = runtime_evidence_diagnostics(
            {**self.record, 'revision': 'unexpected', 'nonce': 'do-not-persist'},
            self.worker, 'launch-1', 30)
        self.assertEqual(diagnostic['mismatched_fields'], ['revision'])
        self.assertFalse(diagnostic['nonce_matches'])
        self.assertNotIn('do-not-persist', json.dumps(diagnostic))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, '127.json').write_text(json.dumps(
                {**self.record, 'revision': 'unexpected', 'nonce': 'wrong'}))
            with self.assertRaisesRegex(RuntimeError, r'fields: revision, nonce'):
                self.verify(directory)

    def test_vllm_resolved_cache_snapshot_matches_its_pinned_model_id(self):
        from modal_hf_cache import snapshot_path

        with tempfile.TemporaryDirectory() as directory:
            cache_root = Path(directory) / 'cache'
            snapshot = snapshot_path(
                cache_root, self.worker.model, MODEL_SPECS[self.worker.model]['revision'])
            snapshot.mkdir(parents=True)
            evidence_dir = Path(directory) / 'evidence'
            evidence_dir.mkdir()
            record = {**self.record, 'model': str(snapshot.resolve())}
            Path(evidence_dir, '127.json').write_text(json.dumps(record))
            with patch('modal_hf_cache.HF_HOME', cache_root), \
                    patch('src.gpu_runtime_evidence.process_start_ticks', return_value=456):
                diagnostic = runtime_evidence_diagnostics(record, self.worker, 'launch-1', 30)
                self.assertEqual(diagnostic['mismatched_fields'], [])
                self.assertEqual(diagnostic['observed']['model'], self.worker.model)
                self.assertEqual(verify_runtime_evidence(
                    evidence_dir, self.worker, 'launch-1', 30, self.rows)['pid'], 127)

                wrong = {**record, 'model': str(Path(directory) / 'different-model')}
                diagnostic = runtime_evidence_diagnostics(wrong, self.worker, 'launch-1', 30)
                self.assertEqual(diagnostic['mismatched_fields'], ['model'])

    def test_rejects_stale_foreign_missing_duplicate_and_malformed_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, '127.json')
            with self.assertRaises(RuntimeError):
                self.verify(directory)
            for field, value in [('nonce', 'old-run'), ('gpu_uuid', 'GPU-wrong'),
                                 ('pgid', 32), ('start_ticks', 1), ('pid', 1),
                                 ('ppid', 99), ('visible_device_count', 2),
                                 ('cuda_ordinal', 1), ('revision', 'wrong'),
                                 ('model', 'foreign/model')]:
                wrong = {**self.record, field: value}
                path.write_text(json.dumps(wrong))
                with self.subTest(field=field), self.assertRaises(RuntimeError):
                    self.verify(directory)
            path.write_text(json.dumps(self.record))
            with self.assertRaises(RuntimeError):
                self.verify(directory, rows=[self.rows[1]])
            Path(directory, '128.json').write_text(json.dumps(self.record))
            with self.assertRaises(RuntimeError):
                self.verify(directory)
