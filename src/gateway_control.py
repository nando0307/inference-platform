"""Strict framing primitives for the local Python/Rust control channel."""

import json
import asyncio
import hashlib
import os
import socket
import stat
import struct
from uuid import uuid4
import re

MAX_FRAME_BYTES = 1_048_576
_HEX_ID = re.compile(r"^[0-9a-f]{32}$")
_COUNTER = re.compile(r"^(0|[1-9][0-9]*)$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ProtocolError(ValueError):
    """A peer sent a frame that is outside the v1 wire contract."""


class ControlCommandError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("Duplicate JSON object key.")
        result[key] = value
    return result


def _reject_constant(_value):
    raise ProtocolError("Non-finite JSON number.")


def decode_frame(body: bytes) -> dict:
    if not isinstance(body, bytes) or not 1 <= len(body) <= MAX_FRAME_BYTES:
        raise ProtocolError("Frame length is outside the v1 limit.")
    try:
        value = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProtocolError("Frame is not valid UTF-8 JSON.") from error
    if not isinstance(value, dict):
        raise ProtocolError("Frame root must be an object.")
    return value


def encode_frame(value: dict) -> bytes:
    if not isinstance(value, dict):
        raise ProtocolError("Frame root must be an object.")
    try:
        body = json.dumps(value, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise ProtocolError("Frame cannot be encoded as strict UTF-8 JSON.") from error
    if not 1 <= len(body) <= MAX_FRAME_BYTES:
        raise ProtocolError("Frame length is outside the v1 limit.")
    return struct.pack("!I", len(body)) + body


async def read_message(reader, timeout=5):
    deadline = asyncio.get_running_loop().time() + timeout
    try:
        header = await asyncio.wait_for(reader.readexactly(4), max(0, deadline - asyncio.get_running_loop().time()))
        size = struct.unpack("!I", header)[0]
        if not 1 <= size <= MAX_FRAME_BYTES:
            raise ProtocolError("Frame length is outside the v1 limit.")
        body = await asyncio.wait_for(reader.readexactly(size), max(0, deadline - asyncio.get_running_loop().time()))
    except (asyncio.IncompleteReadError, TimeoutError) as error:
        raise ProtocolError("Incomplete or late control frame.") from error
    return decode_frame(body)


async def write_message(writer, value):
    writer.write(encode_frame(value))
    try:
        await asyncio.wait_for(writer.drain(), 5)
    except TimeoutError as error:
        raise ProtocolError("Control writer exceeded its deadline.") from error


def _peer_uid(sock):
    if hasattr(sock, "getpeereid"):
        return sock.getpeereid()[0]
    if hasattr(socket, "SO_PEERCRED"):
        raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        return struct.unpack("3i", raw)[1]
    if hasattr(socket, "LOCAL_PEERCRED"):
        # Darwin xucred begins with version and effective uid; remaining groups and
        # label are irrelevant to the same-service-UID boundary.
        raw = sock.getsockopt(getattr(socket, "SOL_LOCAL", 0), socket.LOCAL_PEERCRED, 20)
        if len(raw) < 8:
            raise ProtocolError("Local peer credential record is truncated.")
        version, uid = struct.unpack_from("=II", raw)
        if version != 0:
            raise ProtocolError("Unsupported local peer credential version.")
        return uid
    raise ProtocolError("Peer credentials are unavailable on this platform.")


class ControlServer:
    """Single-owner Unix socket adapter over the existing worker lifecycle."""

    def __init__(self, manager, socket_path, config_bytes):
        self.manager = manager
        self.socket_path = os.path.abspath(socket_path)
        self.config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        self.server = None
        self._socket_identity = None
        self.writers = set()

    async def start(self):
        parent = os.path.dirname(self.socket_path)
        info = os.stat(parent, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ProtocolError("Control socket directory must be private and service-owned.")
        if os.path.lexists(self.socket_path):
            raise ProtocolError("Refusing to replace an existing control socket path.")
        self.server = await asyncio.start_unix_server(self._session, path=self.socket_path)
        created = os.lstat(self.socket_path)
        self._socket_identity = (created.st_dev, created.st_ino)
        os.chmod(self.socket_path, 0o600, follow_symlinks=False)

    async def close(self):
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        writers = tuple(self.writers)
        for writer in writers:
            writer.close()
        if writers:
            await asyncio.gather(*(writer.wait_closed() for writer in writers),
                                 return_exceptions=True)
        if self._socket_identity is not None:
            try:
                current = os.lstat(self.socket_path)
                if (current.st_dev, current.st_ino) == self._socket_identity and stat.S_ISSOCK(current.st_mode):
                    os.unlink(self.socket_path)
            except FileNotFoundError:
                pass
            self._socket_identity = None

    def _snapshot(self, session, lease):
        workers = {}
        for worker_id, worker in self.manager.workers.items():
            definition = worker.definition
            workers[worker_id] = {
                "id": worker_id,
                "model": definition.model,
                "generation": str(worker.generation),
                "state": worker.state,
                "accept_new": self.manager.lifecycle._ready(worker_id, worker),
                "allow_accepted_dispatch": self.manager.lifecycle._can_finish(worker_id, worker),
                "quarantined": worker_id in self.manager.lifecycle.quarantined,
                "retired_generations": [str(x) for x in self.manager.lifecycle.generations[worker_id]],
            }
        return {"type": "welcome", "version": 1, "instance": session["instance"],
                "session": session["id"], "epoch": lease.epoch, "fence": str(lease.fence),
                "config_sha256": self.config_sha256,
                "snapshot": {"sequence": "0", "workers": workers}}

    async def _session(self, reader, writer):
        self.writers.add(writer)
        lease = None
        try:
            sock = writer.get_extra_info("socket")
            if _peer_uid(sock) != os.getuid():
                raise ProtocolError("Control peer UID mismatch.")
            hello = await read_message(reader)
            if (set(hello) != {"type", "version", "instance", "config_sha256"}
                    or hello["type"] != "hello" or type(hello["version"]) is not int
                    or hello["version"] != 1 or hello["config_sha256"] != self.config_sha256):
                raise ProtocolError("Invalid control handshake.")
            instance = hello["instance"]
            if (not isinstance(instance, str) or len(instance) != 32
                    or any(c not in "0123456789abcdef" for c in instance)):
                raise ProtocolError("Invalid control instance ID.")
            lease = self.manager.lifecycle.acquire(instance, native=False)
            session = {"instance": instance, "id": uuid4().hex,
                       "synchronized": False, "sequence": 0, "requests": {}}
            queue = asyncio.Queue(maxsize=256)
            self.manager.lifecycle.control_listeners.add(queue)
            write_lock = asyncio.Lock()
            await write_message(writer, self._snapshot(session, lease))
            events = asyncio.create_task(self._events(writer, queue, session, lease, write_lock))
            try:
                commands = asyncio.create_task(
                    self._commands(reader, writer, queue, session, lease, write_lock))
                done, pending = await asyncio.wait({events, commands},
                    return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    task.result()
            finally:
                self.manager.lifecycle.control_listeners.discard(queue)
                events.cancel()
                await asyncio.gather(events, return_exceptions=True)
        except (ProtocolError, OSError, ValueError, RuntimeError, TypeError, KeyError):
            pass
        finally:
            if lease is not None and "session" in locals():
                session["disconnected"] = True
            if lease is not None:
                self.manager.lifecycle.disconnect(lease)
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            self.writers.discard(writer)

    async def _events(self, writer, queue, session, lease, write_lock):
        while True:
            worker = await queue.get()
            try:
                if worker is None:
                    raise ProtocolError("Lifecycle event queue overflow.")
                if session["sequence"] >= 2**64 - 1:
                    raise ProtocolError("Lifecycle sequence exhausted.")
                session["sequence"] += 1
                async with write_lock:
                    await write_message(writer, {"type": "event", "session": session["id"],
                        "epoch": lease.epoch, "fence": str(lease.fence),
                        "sequence": str(session["sequence"]), "worker": worker})
            finally:
                queue.task_done()

    async def _commands(self, reader, writer, queue, session, lease, write_lock):
        pending = set()

        async def reply(msg, name, args):
            try:
                result = await self._dispatch(name, args, lease, session)
                if name == "synchronized":
                    session["synchronized"] = True
                response = {"type": "reply", "op": msg["op"], "name": name, "result": result}
            except ControlCommandError as error:
                response = {"type": "reply", "op": msg["op"], "name": name,
                            "error": {"code": error.code, "message": str(error)[:1024]}}
            except (ValueError, RuntimeError, TypeError, KeyError, AttributeError):
                response = {"type": "reply", "op": msg["op"], "name": name,
                            "error": {"code": "invalid_request", "message": "Control operation was rejected."}}
            await queue.join()
            async with write_lock:
                await write_message(writer, {**response, "session": session["id"],
                                             "epoch": lease.epoch, "fence": str(lease.fence)})

        expected_op = 1
        try:
            while True:
                msg = await read_message(reader)
                if (set(msg) != {"type", "session", "epoch", "fence", "op", "name", "args"}
                        or msg.get("type") != "command" or msg.get("session") != session["id"]
                        or msg.get("epoch") != lease.epoch or msg.get("fence") != str(lease.fence)
                        or msg.get("op") != str(expected_op)):
                    raise ProtocolError("Control command sequence or owner fence is invalid.")
                expected_op += 1
                name = msg.get("name")
                args = msg.get("args")
                if not isinstance(args, dict):
                    raise ProtocolError("Command arguments must be an object.")
                if not session["synchronized"] and name != "synchronized":
                    raise ProtocolError("Initial snapshot must be acknowledged before commands.")
                if session["synchronized"] and name == "synchronized":
                    raise ProtocolError("Snapshot synchronization cannot be repeated.")
                if len(pending) >= 256:
                    raise ProtocolError("Control command limit exceeded.")
                # Commands are validated in wire order, then dispatched independently.
                # Request state transitions before an await remain synchronous in _dispatch.
                task = asyncio.create_task(reply(msg, name, args))
                pending.add(task)
                task.add_done_callback(pending.discard)
                if name == "synchronized":
                    await task
                if name == "close":
                    await task
                    return
        finally:
            tasks = tuple(pending)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _dispatch(self, name, args, lease, session):
        # The synchronization command is accepted before all request operations.
        if name == "synchronized":
            if set(args) != {"sequence"} or args["sequence"] != "0":
                raise ValueError("Initial snapshot sequence does not match.")
            return {"status": "synchronized", "sequence": "0"}
        if name == "ping" and not args:
            return {"status": "pong"}
        if name == "retire":
            if set(args) != {"worker", "generation"}:
                raise ValueError("Retirement fields are invalid.")
            worker_id = args["worker"]
            expected = args["generation"]
            if (not isinstance(worker_id, str) or not isinstance(expected, str)
                    or not _COUNTER.fullmatch(expected)
                    or int(expected) > 2**64 - 1):
                raise ValueError("Retirement identity is invalid.")
            worker = self.manager.workers.get(worker_id)
            if worker is None or worker.generation != int(expected):
                raise ValueError("Retirement generation is stale.")
            try:
                next_generation = await asyncio.wait_for(
                    self.manager.lifecycle.drain(worker_id, lease=lease), timeout=60)
            except Exception:
                raise ControlCommandError("cleanup_failed", "Worker cleanup could not be proven.") from None
            for record in session["requests"].values():
                if record["worker"] == worker_id and record["generation"] == int(expected):
                    if record["state"] != "settled":
                        record.update(state="settled", outcome="retired")
            return {"status": "retired", "generation": expected,
                    "next_generation": str(next_generation)}
        if name == "close":
            if args or self.manager.lifecycle.pins:
                raise ValueError("Control session cannot close while requests remain pinned.")
            return {"status": "closed"}
        worker = args.get("worker")
        request = args.get("request")
        generation = args.get("generation")
        if (not isinstance(worker, str) or not worker or len(worker.encode("utf-8")) > 256
                or any(ord(c) < 32 or ord(c) == 127 for c in worker)
                or not isinstance(request, str) or not _HEX_ID.fullmatch(request)
                or not isinstance(generation, str) or not _COUNTER.fullmatch(generation)):
            raise ValueError("Request identity is invalid.")
        generation = int(generation)
        if generation > 2**64 - 1:
            raise ValueError("Request generation exceeds the v1 limit.")
        if name == "pin":
            if set(args) != {"worker", "request", "generation"}:
                raise ValueError("Pin fields are invalid.")
            records = session["requests"]
            if len(records) >= 1_000_000:
                raise ValueError("Request ownership limit has been reached.")
            if request in records or len(self.manager.lifecycle.pins) >= 65536:
                raise ControlCommandError("request_conflict", "Request ID has already been used.")
            if worker not in self.manager.workers:
                raise ControlCommandError("unknown_worker", "Worker is not configured.")
            try:
                self.manager.lifecycle.pin(lease, worker, generation, request)
            except RuntimeError:
                raise ControlCommandError("not_ready", "Worker generation is not ready.") from None
            records[request] = {"worker": worker, "generation": generation,
                                "state": "pinned", "outcome": None, "evidence": None}
            return {"status": "pinned"}
        if name == "release_unexecuted":
            if set(args) != {"worker", "request", "generation", "outcome"}:
                raise ValueError("Unexecuted release fields are invalid.")
            if args["outcome"] not in {"failed", "canceled", "timeout"}:
                raise ValueError("Unexecuted release outcome is invalid.")
            record = self._request_record(session, request, worker, generation)
            if record["state"] == "settled":
                if record["outcome"] != args["outcome"]:
                    raise ValueError("Settled request identity conflicts.")
                return {"status": "released"}
            if record["state"] not in {"pinned", "preparing", "prepared"}:
                raise ValueError("Request may already have been dispatched.")
            self.manager.lifecycle.release(lease, worker, request)
            record.update(state="settled", outcome=args["outcome"])
            return {"status": "released"}
        if name == "prepare":
            if set(args) != {"worker", "request", "generation", "model", "messages", "max_tokens"}:
                raise ValueError("Preparation fields are invalid.")
            record = self._request_record(session, request, worker, generation)
            if record["state"] != "pinned":
                raise ValueError("Request is not eligible for preparation.")
            if worker not in self.manager.workers:
                raise ControlCommandError("unknown_worker", "Worker is not configured.")
            if args["model"] != self.manager.workers[worker].definition.model:
                raise ControlCommandError("model_mismatch", "Model does not match the selected worker.")
            from .model_router import RoutingRequest
            validated = RoutingRequest.model_validate({"model": args["model"],
                "messages": args["messages"], "max_tokens": args["max_tokens"]})
            record["state"] = "preparing"
            try:
                prepared = await self.manager.lifecycle.prepare(
                    lease, worker, generation, request, validated.model,
                    [message.model_dump() for message in validated.messages], validated.max_tokens)
            except Exception:
                if record["state"] == "preparing":
                    record.update(state="settled", outcome="preparation_failed")
                raise ControlCommandError("preparation_failed", "Request preparation failed.") from None
            if record["state"] != "preparing" or session.get("disconnected"):
                raise ControlCommandError("not_ready", "Request changed during preparation.")
            record["state"] = "prepared"
            endpoint = self.manager.workers[worker].definition.endpoint
            from urllib.parse import urlsplit
            parsed = urlsplit(endpoint)
            import ipaddress
            try:
                address = ipaddress.ip_address(parsed.hostname)
            except (ValueError, TypeError):
                raise ValueError("Worker endpoint must use a numeric loopback address.") from None
            if (parsed.scheme != "http" or parsed.port is None
                    or not address.is_loopback or parsed.username or parsed.password or parsed.path not in {"", "/"}
                    or parsed.query or parsed.fragment):
                raise ValueError("Worker endpoint must be a numeric loopback origin.")
            host = f"[{address.compressed}]" if address.version == 6 else address.compressed
            origin = f"http://{host}:{parsed.port}"
            return {"status": "prepared", "prepared": prepared, "endpoint": origin}
        if name == "authorize_dispatch":
            if set(args) != {"worker", "request", "generation"}:
                raise ValueError("Authorization fields are invalid.")
            record = self._request_record(session, request, worker, generation)
            if record["state"] == "authorized":
                raise ControlCommandError("already_authorized", "Dispatch was already authorized.")
            if record["state"] != "prepared":
                raise ValueError("Request has not been prepared.")
            try:
                self.manager.lifecycle.authorize_dispatch(lease, worker, generation, request)
            except RuntimeError:
                raise ControlCommandError("not_ready", "Dispatch authority is no longer current.") from None
            record["state"] = "authorized"
            return {"status": "authorized"}
        if name == "complete":
            evidence = args.get("evidence")
            if (set(args) != {"worker", "request", "generation", "outcome", "evidence"}
                    or args.get("outcome") != "completed" or not isinstance(evidence, dict)
                    or set(evidence) != {"kind", "status", "request", "model",
                                         "body_bytes", "parser_outcome"}
                    or evidence["kind"] not in {"json_eof", "sse_eof"}
                    or type(evidence["status"]) is not int or not 200 <= evidence["status"] < 300
                    or evidence["request"] != request or type(evidence["body_bytes"]) is not int
                    or evidence["body_bytes"] < 0 or evidence["parser_outcome"] != "valid_terminal"):
                raise ControlCommandError("unproven_completion", "Verified completion evidence is required.")
            if evidence["model"] != self.manager.workers[worker].definition.model:
                raise ControlCommandError("unproven_completion", "Completion model identity does not match.")
            record = self._request_record(session, request, worker, generation)
            if record["state"] == "settled":
                if record["outcome"] == "completed" and record["evidence"] == evidence:
                    return {"status": "released"}
                raise ValueError("Settled request evidence conflicts.")
            if record["state"] != "authorized":
                raise ValueError("Request was not authorized for dispatch.")
            self.manager.lifecycle.release(lease, worker, request, completed=True)
            record.update(state="settled", outcome="completed", evidence=evidence)
            return {"status": "released"}
        raise ValueError("Unsupported control operation.")

    def _request_record(self, session, request, worker, generation):
        record = session["requests"].get(request)
        if (record is None or record["worker"] != worker
                or record["generation"] != generation):
            raise ValueError("Request is unknown or its identity conflicts.")
        return record
