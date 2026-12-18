"""Operator-invoked live placement changes for one local worker manager."""

import asyncio
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
import time
from dataclasses import replace

import httpx

from .routing import select


class PlacementRejected(RuntimeError):
    """A requested placement is outside the adapter's proved safety boundary."""


def catalog_config(configs, initial):
    """Build a worker catalog while preserving exact identity for shared slots."""
    if initial not in configs or not configs:
        raise ValueError("Initial placement must be present in the config set.")
    reference = configs[initial]
    workers = {}
    for placement, config in configs.items():
        if config.models != reference.models or config.hosts != reference.hosts:
            raise ValueError("Placement configs must share pinned models and physical topology.")
        for worker in config.workers:
            previous = workers.setdefault(worker.id, worker)
            if previous != worker:
                raise ValueError(f"Worker {worker.id} has conflicting execution specs across layouts.")
    return replace(reference, workers=tuple(workers.values())), frozenset(
        worker.id for worker in reference.workers)


class LivePlacementAdapter:
    """Run one-replica-at-a-time changes while the gateway owns request admission."""

    def __init__(self, manager, configs, *, memory_reserve=0.1, resource_probe=None,
                 runtime_evidence_verifier=None):
        if (manager.mode != "local" or not isinstance(configs, dict) or not configs
                or not 0 <= memory_reserve < 1):
            raise ValueError("Live placement requires local manager and validated configs.")
        if manager.selector is not select:
            raise ValueError("Live placement requires Python routing.")
        self.resource_probe = resource_probe or manager._nvml_sample
        uuids = {uuid for config in configs.values() for host in config.hosts.values()
                 for uuid in host.gpu_uuids}
        if (sys.platform != "linux" or set(manager.config.hosts) != {"local"}
                or any(set(config.hosts) != {"local"} for config in configs.values())
                or len(uuids) != 2 or any(set(config.hosts["local"].gpu_uuids) != uuids
                                          for config in configs.values())
                or any((sample := self.resource_probe(uuid)) is None
                       or sample.get("name") not in {"Tesla T4", "NVIDIA T4"} for uuid in uuids)):
            raise ValueError("Live placement requires local Linux and two verified T4 GPUs.")
        self.manager, self.configs = manager, dict(configs)
        manager.require_runtime_identity = True
        self.memory_reserve = memory_reserve
        self.runtime_evidence_verifier = runtime_evidence_verifier
        self._lock = manager.placement_operation_lock
        self._journal = manager.lifecycle._state_dir / "placement-operations" / ("placement-" + hashlib.sha256(
            "|".join(manager.lifecycle._resources).encode()).hexdigest() + ".json")
        self._interrupted = self._journal.exists()
        self._operations = {}
        self._failed_operations = set()

    def _sync_journal_directory(self):
        fd = os.open(self._journal.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _persist(self, record):
        created = not self._journal.parent.exists()
        self._journal.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if created:
            self.manager.lifecycle._sync_directory()
        fd, name = tempfile.mkstemp(dir=self._journal.parent, prefix=".placement-")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(record, stream, allow_nan=False, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self._journal)
            self._sync_journal_directory()
        finally:
            Path(name).unlink(missing_ok=True)

    async def acknowledge_reconstructed_layout(self):
        """Clear interruption only after explicit fresh startup and old-group recovery."""
        try:
            record = json.loads(self._journal.read_text())
        except (OSError, ValueError) as error:
            raise PlacementRejected("Prior placement journal is unavailable.") from error
        if (not isinstance(record, dict) or record.get("schema_version") != 1
                or not isinstance(record.get("epoch"), str)
                or record["epoch"] == self.manager.lifecycle.epoch
                or not self.manager.lifecycle._started or self.manager.lifecycle._recovery_required
                or self.manager.lifecycle._lock_file is None
                or self.manager.active_placement not in self.configs
                or not await self._target_is_fresh(self.manager.active_placement, {})):
            raise PlacementRejected("Layout recovery is not proven.")
        archived = self._journal.with_name(self._journal.stem + "." + str(time.time_ns()) + ".json")
        os.replace(self._journal, archived)
        self._sync_journal_directory()
        self._interrupted = False

    async def _target_is_fresh(self, target, result):
        expected = {worker.id for worker in self.configs[target].workers}
        if (self.manager.active_placement != target
                or self.manager.active_worker_ids != expected):
            return False
        from .vllm_engine import VLLMEngine
        try:
            for key in expected:
                worker = self.manager.workers[key]
                if isinstance(worker.engine, VLLMEngine):
                    self.manager._verify_replica_identity(worker, worker.generation,
                        self.manager.runtime_launches[(key, worker.generation)])
                    token = os.environ.get(worker.definition.service_token_env, "")
                    headers = {"authorization": f"Bearer {token}"} if token else {}
                    async with httpx.AsyncClient(timeout=self.manager.config.health_timeout_s,
                                                  trust_env=False) as client:
                        health = await client.get(worker.engine.base_url + "/health", headers=headers)
                        models = await client.get(worker.engine.base_url + "/v1/models", headers=headers)
                    if (health.status_code != 200 or models.status_code != 200
                            or [item["id"] for item in models.json()["data"]] != [worker.definition.model]):
                        return False
        except (RuntimeError, OSError, KeyError, ValueError, TypeError, httpx.HTTPError):
            return False
        definitions = {worker.id: worker for worker in self.configs[target].workers}
        if any(self.manager.workers[key].state != "ready"
               or self.manager.workers[key].definition != definitions[key]
               or not self.manager.workers[key].engine.is_alive()
               for key in expected):
            return False
        if any(self.manager.workers[key].generation != generation
               for key, generation in result.get("generations", {}).items()):
            return False
        identity = result.get("runtime_identity")
        if identity is not None:
            if self.manager.workers[identity["worker"]].generation != identity["generation"]:
                return False
            current = self.manager.runtime_identity.get(
                (identity["worker"], identity["generation"]))
            if current != identity:
                return False
        return True

    async def transition(self, target, *, operation_id, deadline):
        task = asyncio.current_task()
        self.manager.placement_tasks.add(task)
        try:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise PlacementRejected("Placement deadline has expired.")
            async with asyncio.timeout(remaining):
                await self._lock.acquire()
            try:
                if self.manager.selector is not select:
                    raise PlacementRejected("Live placement requires Python routing.")
                if self._interrupted:
                    raise PlacementRejected("Interrupted operation requires explicit layout recovery.")
                async with asyncio.timeout_at(deadline):
                    return await self._transition(target, operation_id=operation_id, deadline=deadline)
            finally:
                self._lock.release()
        finally:
            self.manager.placement_tasks.discard(task)

    async def _transition(self, target, *, operation_id, deadline):
        if not isinstance(operation_id, str) or not operation_id or not math.isfinite(deadline):
            raise ValueError("Live placement requires an operation ID and finite monotonic deadline.")
        if self.manager.closing or self.manager.lifecycle.transferred:
            raise PlacementRejected("Gateway ownership is not current.")
        if target not in self.configs:
            raise PlacementRejected("Target placement is not registered.")
        if operation_id in self._failed_operations:
            raise PlacementRejected("Expired or failed operation cannot resume forward work.")
        prior = self._operations.get(operation_id)
        if prior is None and operation_id in self.manager.placement_receipts:
            prior = (self.manager.placement_receipts[operation_id].get("placement"),
                     self.manager.placement_receipts[operation_id])
        if prior is not None:
            if prior[0] != target:
                raise PlacementRejected("Operation ID was already used for another target.")
            if await self._target_is_fresh(target, prior[1]):
                result = dict(prior[1])
                result["reverified_at"] = time.time()
                return result
            raise PlacementRejected("Prior operation remains unresolved; inspect current workers.")
        source = self.manager.active_placement
        if source not in self.configs or source == target:
            raise PlacementRejected("Source or target placement is not transitionable.")
        if {source, target} != {"B", "D"}:
            raise PlacementRejected("Only the D-to-B and B-to-D transitions are supported.")
        if not await self._target_is_fresh(source, {}):
            raise PlacementRejected("Source runtime identity or health is unavailable.")
        before = {row.id: row for row in self.configs[source].workers}
        after = {row.id: row for row in self.configs[target].workers}
        common = before.keys() & after.keys()
        if any(before[key] != after[key] for key in common):
            raise PlacementRejected("Retained workers have different execution specs.")
        added, removed = after.keys() - before.keys(), before.keys() - after.keys()
        if len(added) + len(removed) != 1 or len(added) > 1 or len(removed) > 1:
            raise PlacementRejected("Only single-replica transitions are supported.")
        if self.manager.active_worker_ids != set(before):
            raise PlacementRejected("Observed live membership differs from the source layout.")
        if any(self.manager.workers[key].state != "ready" for key in before):
            raise PlacementRejected("Every source worker must be ready before transition.")
        budgets = {}
        for row in after.values():
            budgets[row.gpu_uuid] = budgets.get(row.gpu_uuid, 0.0) + row.memory_utilization
        if any(not math.isfinite(value) or value > 1 - self.memory_reserve
               for value in budgets.values()):
            raise PlacementRejected("Target exceeds the configured GPU memory reserve.")
        if added:
            key = next(iter(added))
            if key not in self.manager.workers:
                raise PlacementRejected("Added worker is absent from the manager catalog.")
            row = after[key]
            sample = self.resource_probe(row.gpu_uuid)
            if (not sample or sample.get("telemetry") != "available"
                    or type(sample.get("memory_total_bytes")) is not int
                    or type(sample.get("memory_used_bytes")) is not int):
                raise PlacementRejected("Fresh GPU memory evidence is unavailable.")
            if not 0 <= sample["memory_used_bytes"] <= sample["memory_total_bytes"] or sample["memory_total_bytes"] <= 0:
                raise PlacementRejected("GPU memory observation has invalid byte counts.")
            free = sample["memory_total_bytes"] - sample["memory_used_bytes"]
            if free < row.memory_utilization * sample["memory_total_bytes"]:
                raise PlacementRejected("Observed free GPU memory is below the new replica reservation.")
        key = next(iter(added or removed))
        worker = self.manager.workers[key]
        record = {"schema_version": 1, "epoch": self.manager.lifecycle.epoch,
                  "operation_id": operation_id, "source": source, "target": target,
                  "generation": worker.generation, "worker": key, "phase": "intent",
                  "forward_deadline": deadline, "started_at": time.time()}
        try:
            self._persist(record)
        except BaseException:
            self._interrupted = True
            raise
        try:
            if added:
                await self.manager.start_replica(
                    key, expected_generation=worker.generation, deadline=deadline,
                    runtime_evidence_verifier=self.runtime_evidence_verifier)
            else:
                await self.manager.drain_replica(
                    key, expected_generation=worker.generation, deadline=deadline,
                    operation_id=operation_id)
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Placement activation deadline expired.")
            result = {"status": "succeeded", "placement": target,
                      "workers": tuple(sorted(after)), "mode": "live", "operation_id": operation_id,
                      "activated_at": time.time()}
            if added:
                result["runtime_identity"] = self.manager.runtime_identity.get(
                    (key, self.manager.workers[key].generation))
            result["generations"] = {key: self.manager.workers[key].generation for key in after}
            committed = await self.manager.commit_placement(
                target, after, expected_placement=source, expected_worker_ids=before,
                operation_id=operation_id, receipt=result)
            result = committed
            result["generations"] = {key: self.manager.workers[key].generation for key in after}
        except BaseException:
            if operation_id in self.manager.placement_receipts:
                self._interrupted = True
                raise
            self._failed_operations.add(operation_id)
            record["phase"] = "compensating"
            record["recovery_deadline"] = asyncio.get_running_loop().time() + 30
            try:
                self._persist(record)
            except BaseException:
                self._interrupted = True
            try:
                async with asyncio.timeout_at(record["recovery_deadline"]):
                    if added and worker.state != "stopped":
                        await self.manager.lifecycle.drain(key)
                        worker.state = "stopped"
                    elif removed and worker.state in {"draining", "stopped"}:
                        entry = self.manager.lifecycle._drain_tasks.get(key)
                        if (entry is not None and entry[0] == record["generation"]
                                and worker.generation == record["generation"]):
                            await self.manager.lifecycle.drain(key)
                            worker.state = "stopped"
                        if worker.state == "draining":
                            if worker.generation != record["generation"] or not worker.engine.is_alive():
                                raise RuntimeError("Removed generation is no longer alive.")
                            worker.state = "ready"
                            self.manager.emit("ready", worker, placement_operation="restore_replica")
                        else:
                            await self.manager.start_replica(key, expected_generation=worker.generation,
                                deadline=record["recovery_deadline"],
                                runtime_evidence_verifier=self.runtime_evidence_verifier)
                    if not await self._target_is_fresh(source, {}):
                        raise RuntimeError("Original placement restoration is unproven.")
                record["phase"] = "rolled_back"
            except BaseException:
                record["phase"] = "degraded"
                self._interrupted = True
            try:
                self._persist(record)
            except BaseException:
                self._interrupted = True
            raise
        self._operations[operation_id] = (target, result)
        record.update(phase="succeeded", result=result)
        try:
            self._persist(record)
        except BaseException:
            self._interrupted = True
            raise
        return result
