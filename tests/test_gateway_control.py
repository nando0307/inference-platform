import struct
import asyncio
import hashlib
import os
import tempfile
import unittest

from src.gateway_control import (ControlServer, ProtocolError, decode_frame, encode_frame,
                                 read_message, write_message)


class ControlFrameTests(unittest.TestCase):
    def test_round_trip_utf8_object(self):
        message = {"type": "reply", "message": "ready ✓", "sequence": "1"}
        framed = encode_frame(message)
        size = struct.unpack("!I", framed[:4])[0]
        self.assertEqual(size, len(framed[4:]))
        self.assertEqual(decode_frame(framed[4:]), message)

    def test_rejects_duplicate_nested_keys(self):
        with self.assertRaises(ProtocolError):
            decode_frame(b'{"type":"hello","nested":{"x":1,"x":2}}')

    def test_rejects_non_object_and_non_finite_values(self):
        for body in (b'[]', b'{"value":NaN}', b'{"value":Infinity}'):
            with self.subTest(body=body), self.assertRaises(ProtocolError):
                decode_frame(body)

    def test_rejects_invalid_utf8_and_size(self):
        for body in (b'\xff', b'', b' ' * (1_048_576 + 1)):
            with self.subTest(length=len(body)), self.assertRaises(ProtocolError):
                decode_frame(body)

    def test_rejects_unencodable_or_oversized_messages(self):
        for value in ({"value": float("nan")}, {"value": "x" * 1_048_576}):
            with self.subTest(size=len(str(value))), self.assertRaises(ProtocolError):
                encode_frame(value)


class _Lifecycle:
    def __init__(self):
        self.control_listeners = set()
        self.pins = {}
        self.epoch = "epoch-1"
        self.fence = 0

    def acquire(self, instance_id, *, native=False):
        self.fence += 1
        return type("Lease", (), {"instance_id": instance_id, "epoch": self.epoch,
                                   "fence": self.fence})()

    def disconnect(self, _lease):
        pass

    def _ready(self, _id, _worker):
        return True

    def _can_finish(self, _id, _worker):
        return True


class ControlSocketTests(unittest.IsolatedAsyncioTestCase):
    async def test_refused_start_does_not_remove_existing_path(self):
        manager = type("Manager", (), {"lifecycle": _Lifecycle(), "workers": {}})()
        with tempfile.TemporaryDirectory() as root:
            os.chmod(root, 0o700)
            path = os.path.join(root, "control.sock")
            with open(path, "w", encoding="utf-8") as existing:
                existing.write("owned elsewhere")
            service = ControlServer(manager, path, b"config")
            with self.assertRaises(ProtocolError):
                await service.start()
            await service.close()
            with open(path, encoding="utf-8") as existing:
                self.assertEqual(existing.read(), "owned elsewhere")

    async def test_prepare_rejects_invalid_chat_messages_before_tokenization(self):
        from types import SimpleNamespace
        from tests.gateway_control_service_fixture import ProcessEngine

        model = "Qwen/Qwen2.5-0.5B-Instruct"
        definition = SimpleNamespace(model=model, endpoint="http://127.0.0.1:8101")
        class Lifecycle(_Lifecycle):
            calls = 0

            async def prepare(self, *_args):
                self.calls += 1
                return {"prompt_tokens": 1, "prompt_token_ids": [11], "eos_token_ids": [7]}

        lifecycle = Lifecycle()
        manager = SimpleNamespace(lifecycle=lifecycle, workers={"small-0": SimpleNamespace(definition=definition)})
        service = ControlServer(manager, "/unused", b"config")
        request = "a" * 32
        session = {"requests": {request: {"worker": "small-0", "generation": 0, "state": "pinned"}}}
        valid = {"worker": "small-0", "request": request, "generation": "0", "model": model,
                 "messages": [{"role": "user", "content": "hello"}], "max_tokens": 1}
        invalid_messages = (
            [{"role": "user", "content": "ok"}] * 65,
            [{"role": "tool", "content": "ok"}],
            [{"role": "user", "content": "   "}],
            [{"role": "user", "content": 123}],
            [{"role": "user", "content": "ok", "extra": "x"}],
            [{"role": "user", "content": "x" * 16385}],
        )
        for messages in invalid_messages:
            with self.subTest(messages=messages[:1]), self.assertRaises(ValueError):
                await service._dispatch("prepare", {**valid, "messages": messages}, object(), session)
            with self.assertRaises(ValueError):
                await ProcessEngine(definition).prepare(model, messages, 1)
        self.assertEqual(lifecycle.calls, 0)
        response = await service._dispatch("prepare", valid, object(), session)
        self.assertEqual(response["status"], "prepared")
        self.assertEqual(lifecycle.calls, 1)

    async def test_handshake_ping_close_over_real_unix_socket(self):
        lifecycle = _Lifecycle()
        manager = type("Manager", (), {"lifecycle": lifecycle, "workers": {}})()
        with tempfile.TemporaryDirectory() as root:
            os.chmod(root, 0o700)
            path = os.path.join(root, "control.sock")
            config = b"validated config bytes"
            service = ControlServer(manager, path, config)
            await service.start()
            try:
                reader, writer = await asyncio.open_unix_connection(path)
                await write_message(writer, {"type": "hello", "version": 1,
                    "instance": "0123456789abcdef0123456789abcdef",
                    "config_sha256": hashlib.sha256(config).hexdigest()})
                welcome = await read_message(reader)
                self.assertEqual(welcome["type"], "welcome")
                self.assertEqual(welcome["snapshot"]["workers"], {})
                base = {"type": "command", "session": welcome["session"],
                        "epoch": welcome["epoch"], "fence": welcome["fence"]}
                await write_message(writer, {**base, "op": "1", "name": "synchronized",
                                             "args": {"sequence": "0"}})
                synchronized = await read_message(reader)
                self.assertEqual(synchronized["result"]["status"], "synchronized")
                await write_message(writer, {**base, "op": "2", "name": "ping", "args": {}})
                reply = await read_message(reader)
                self.assertEqual(reply["result"], {"status": "pong"})
                await write_message(writer, {**base, "op": "3", "name": "close", "args": {}})
                closed = await read_message(reader)
                self.assertEqual(closed["result"], {"status": "closed"})
                writer.close()
                await writer.wait_closed()
                reader, writer = await asyncio.open_unix_connection(path)
                await write_message(writer, {"type": "hello", "version": 1,
                    "instance": "1123456789abcdef0123456789abcdef",
                    "config_sha256": "0" * 64})
                self.assertEqual(await reader.read(), b"")
                writer.close()
                await writer.wait_closed()
            finally:
                await service.close()


if __name__ == "__main__":
    unittest.main()
