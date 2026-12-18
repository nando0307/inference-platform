"""Open-loop asynchronous replay against the public inference API."""

import asyncio
import codecs
import json
import math
from pathlib import Path
from time import perf_counter

import httpx


MAX_RESPONSE_BYTES = 1_048_576
MAX_SSE_EVENT_BYTES = 65_536


async def _sse_events(response):
    """Yield complete UTF-8 SSE data events while requiring normal framing EOF."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    pending = bytearray()
    data_lines = []
    event_name = ""
    event_size = 0
    total = 0
    first_line = True
    done = False

    def line_event(line, delimiter_size):
        nonlocal data_lines, event_name, event_size, first_line, done
        event_size += len(line) + delimiter_size
        if event_size > MAX_SSE_EVENT_BYTES:
            raise ValueError("oversized_sse_event")
        if first_line:
            first_line = False
            if line.startswith(b"\xef\xbb\xbf"):
                line = line[3:]
        try:
            text = line.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            raise ValueError("invalid_sse_utf8") from None
        if not line:
            result = None
            if data_lines:
                if event_name not in ("", "message"):
                    raise ValueError("unsupported_sse_event")
                result = "\n".join(data_lines)
            data_lines = []
            event_name = ""
            event_size = 0
            return result
        if done:
            raise ValueError("event_after_terminal")
        if text.startswith(":"):
            return None
        field, separator, value = text.partition(":")
        if not separator:
            value = ""
        elif value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
        elif field == "event":
            event_name = value
        return None

    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise ValueError("oversized_response")
        # Decode incrementally to reject malformed UTF-8 even across transport chunks.
        decoded = decoder.decode(chunk, final=False)
        pending.extend(decoded.encode("utf-8"))
        while True:
            delimiters = [(pending.find(b"\n"), 1), (pending.find(b"\r"), 1)]
            delimiters = [(index, width) for index, width in delimiters if index >= 0]
            if not delimiters:
                break
            index, width = min(delimiters, key=lambda item: item[0])
            if pending[index : index + 1] == b"\r":
                if index + 1 == len(pending):
                    break
                if pending[index + 1 : index + 2] == b"\n":
                    width = 2
            line = bytes(pending[:index])
            del pending[: index + width]
            emitted = line_event(line, width)
            if emitted is not None:
                if done:
                    raise ValueError("event_after_terminal")
                if emitted == "[DONE]":
                    done = True
                yield emitted
    # Finalize decoder after HTTPX has observed a normal HTTP body end.
    tail = decoder.decode(b"", final=True)
    pending.extend(tail.encode("utf-8"))
    if pending.endswith(b"\r"):
        line = bytes(pending[:-1])
        pending.clear()
        emitted = line_event(line, 1)
        if emitted is not None:
            if done:
                raise ValueError("event_after_terminal")
            if emitted == "[DONE]":
                done = True
            yield emitted
    if pending or data_lines:
        raise ValueError("truncated_sse_event")


def _strict_json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate_json_key")
            value[key] = item
        return value

    def constant(_value):
        raise ValueError("nonfinite_json_number")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite_json_number")
        return number

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant,
                      parse_float=finite_float)


def _integer(value):
    return type(value) is int and value >= 0


def _validate_identity(payload, record, response):
    server_id = response.headers.get("x-request-id")
    if not isinstance(payload, dict) or payload.get("error") is not None:
        raise ValueError("invalid_completion_object")
    if payload.get("model") != record["model"]:
        raise ValueError("model_mismatch")
    if (
        not isinstance(server_id, str)
        or not server_id
        or payload.get("id") != "chatcmpl-" + server_id
    ):
        raise ValueError("request_identity_mismatch")
    return server_id


def _validate_usage(usage, record, finish, has_text):
    if not isinstance(usage, dict):
        raise ValueError("missing_usage")
    prompt, output, total = (
        usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    )
    if (
        not all(_integer(value) for value in (prompt, output, total))
        or total != prompt + output
    ):
        raise ValueError("invalid_usage")
    expected_prompt = record.get("actual_prompt_tokens")
    if expected_prompt is not None and prompt != expected_prompt:
        raise ValueError("prompt_usage_mismatch")
    if (
        output > record["max_tokens"]
        or (finish == "length" and output != record["max_tokens"])
        or (has_text and output == 0)
    ):
        raise ValueError("completion_usage_mismatch")
    return prompt, output, total


def _validate_json_completion(payload, record, response):
    _validate_identity(payload, record, response)
    if payload.get("object") != "chat.completion":
        raise ValueError("invalid_completion_object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("invalid_choices")
    choice = choices[0]
    if (
        not isinstance(choice, dict)
        or type(choice.get("index")) is not int
        or choice["index"] != 0
    ):
        raise ValueError("invalid_choice")
    if choice.get("finish_reason") not in ("stop", "length"):
        raise ValueError("invalid_finish_reason")
    message = choice.get("message")
    if (
        not isinstance(message, dict)
        or message.get("role") != "assistant"
        or not isinstance(message.get("content"), str)
    ):
        raise ValueError("invalid_message")
    if (
        message.get("reasoning")
        or message.get("reasoning_content")
        or message.get("tool_calls")
    ):
        raise ValueError("unsupported_completion_content")
    _validate_usage(
        payload.get("usage"), record, choice["finish_reason"], bool(message["content"])
    )
    prompt_ids = payload.get("prompt_token_ids")
    if prompt_ids is not None:
        if not isinstance(prompt_ids, list) or any(
            not _integer(token) for token in prompt_ids
        ):
            raise ValueError("invalid_prompt_tokens")
        if len(prompt_ids) != payload["usage"]["prompt_tokens"]:
            raise ValueError("prompt_token_identity_mismatch")
    return payload["usage"]


async def _request(
    client, endpoint, record, origin, *, cancel_after_s=None, time_scale=1.0
):
    started = perf_counter()
    submit_offset = started - origin
    scheduled_arrival = record["scheduled_offset_s"] / time_scale
    result = {
        "result_schema_version": 2,
        "request_id": record["request_id"],
        "model_revision": record.get("model_revision"),
        "trace_id": record.get("trace_id"),
        "scenario_id": record["scenario_id"],
        "phase_id": record["phase_id"],
        "model": record["model"],
        "stream": record["stream"],
        "scheduled_offset_s": record["scheduled_offset_s"],
        "scheduled_arrival_offset_s": scheduled_arrival,
        "actual_submit_offset_s": submit_offset,
        "scheduling_delay_ms": (submit_offset - scheduled_arrival) * 1000,
        "status": "error",
        "http_status": None,
        "error_code": None,
        "first_event_ms": None,
        "first_text_ms": None,
        "first_text_offset_s": None,
        "completion_ms": None,
        "completion_offset_s": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    payload = {
        "model": record["model"],
        "messages": record["messages"],
        "max_tokens": record["max_tokens"],
        "temperature": record["temperature"],
        "top_p": record["top_p"],
        "stream": record["stream"],
    }
    try:
        async with asyncio.timeout(record["request_timeout_s"]):
            async with client.stream(
                "POST", endpoint.rstrip("/") + "/v1/chat/completions", json=payload
            ) as response:
                result["http_status"] = response.status_code
                result["server_request_id"] = response.headers.get("x-request-id")
                if response.status_code != 200:
                    body = bytearray()
                    async for piece in response.aiter_bytes():
                        if len(body) + len(piece) > MAX_RESPONSE_BYTES:
                            result["error_code"] = "oversized_error_response"
                            result["status"] = "error"
                            return result
                        body.extend(piece)
                    try:
                        error_body = _strict_json(body)
                        error_value = (
                            error_body.get("error")
                            if isinstance(error_body, dict)
                            else None
                        )
                        error_code = (
                            error_value.get("code")
                            if isinstance(error_value, dict)
                            else None
                        )
                        result["error_code"] = (
                            error_code if isinstance(error_code, str) else "http_error"
                        )
                    except ValueError:
                        result["error_code"] = "http_error"
                    result["status"] = (
                        "rejected" if response.status_code == 429 else "error"
                    )
                    return result
                if not record["stream"]:
                    if (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .lower()
                        != "application/json"
                    ):
                        raise ValueError("invalid_json_content_type")
                    body = bytearray()
                    async for piece in response.aiter_bytes():
                        if len(body) + len(piece) > MAX_RESPONSE_BYTES:
                            raise ValueError("oversized_response")
                        body.extend(piece)
                    payload = _strict_json(bytes(body))
                    usage = _validate_json_completion(payload, record, response)
                    now = perf_counter()
                    result.update(
                        {
                            "status": "success",
                            "completion_ms": (now - started) * 1000,
                            "completion_offset_s": now - origin,
                            "scheduled_latency_ms": (now - origin - scheduled_arrival) * 1000,
                            "prompt_tokens": usage["prompt_tokens"],
                            "completion_tokens": usage["completion_tokens"],
                            "total_tokens": usage["total_tokens"],
                        }
                    )
                    return result
                terminal = False
                finish = None
                usage = None
                prompt_token_ids = None
                if (
                    response.headers.get("content-type", "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                    != "text/event-stream"
                ):
                    raise ValueError("invalid_stream_content_type")
                async for event in _sse_events(response):
                    event_at = perf_counter()
                    now_ms = (event_at - started) * 1000
                    if terminal:
                        raise ValueError("event_after_terminal")
                    if event == "[DONE]":
                        if finish is None or usage is None:
                            raise ValueError("incomplete_terminal")
                        terminal = True
                        continue
                    chunk = _strict_json(event)
                    _validate_identity(chunk, record, response)
                    if chunk.get("object") != "chat.completion.chunk":
                        raise ValueError("invalid_chunk_object")
                    if result["first_event_ms"] is None:
                        ids = chunk.get("prompt_token_ids")
                        if not isinstance(ids, list) or any(
                            not _integer(token) for token in ids
                        ):
                            raise ValueError("invalid_prompt_tokens")
                        prompt_token_ids = ids
                    elif (
                        "prompt_token_ids" in chunk
                        and chunk["prompt_token_ids"] != prompt_token_ids
                    ):
                        raise ValueError("prompt_token_identity_mismatch")
                    if result["first_event_ms"] is None:
                        result["first_event_ms"] = now_ms
                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or len(choices) > 1:
                        raise ValueError("invalid_choices")
                    if choices:
                        if finish is not None:
                            raise ValueError("chunk_after_finish")
                        choice = choices[0]
                        delta = (
                            choice.get("delta") if isinstance(choice, dict) else None
                        )
                        if (
                            not isinstance(choice, dict)
                            or type(choice.get("index")) is not int
                            or choice["index"] != 0
                            or not isinstance(delta, dict)
                        ):
                            raise ValueError("invalid_choice")
                        if (
                            delta.get("role", "assistant") != "assistant"
                            or delta.get("reasoning")
                            or delta.get("reasoning_content")
                            or delta.get("tool_calls")
                        ):
                            raise ValueError("unsupported_chunk_content")
                        if delta.get("content") is not None and not isinstance(
                            delta.get("content"), str
                        ):
                            raise ValueError("invalid_content")
                        finish_value = choice.get("finish_reason")
                        if finish_value not in (None, "stop", "length"):
                            raise ValueError("invalid_finish_reason")
                        if finish_value is not None:
                            finish = finish_value
                        if delta.get("content") and result["first_text_ms"] is None:
                            result["first_text_ms"] = now_ms
                            result["first_text_offset_s"] = event_at - origin
                    elif finish is None or chunk.get("usage") is None:
                        raise ValueError("usage_before_finish")
                    chunk_usage = chunk.get("usage")
                    if chunk_usage is not None:
                        if finish is None or usage is not None:
                            raise ValueError("invalid_usage_order")
                        _validate_usage(
                            chunk_usage,
                            record,
                            finish,
                            result["first_text_ms"] is not None,
                        )
                        if len(prompt_token_ids) != chunk_usage["prompt_tokens"]:
                            raise ValueError("prompt_token_identity_mismatch")
                        usage = chunk_usage
                if terminal:
                    now = perf_counter()
                    result.update(
                        {
                            "completion_ms": (now - started) * 1000,
                            "completion_offset_s": now - origin,
                            "scheduled_latency_ms": (now - origin - scheduled_arrival) * 1000,
                            "prompt_tokens": usage["prompt_tokens"],
                            "completion_tokens": usage["completion_tokens"],
                            "total_tokens": usage["total_tokens"],
                            "status": "success",
                        }
                    )
                if not terminal:
                    raise ValueError("missing_terminal_marker")
    except asyncio.TimeoutError:
        result["status"], result["error_code"] = "timeout", "timeout"
    except asyncio.CancelledError:
        result["status"], result["error_code"] = "canceled", "canceled"
    except (httpx.HTTPError, OSError):
        result["status"], result["error_code"] = "error", "transport_error"
    except (ValueError, json.JSONDecodeError) as error:
        result["status"], result["error_code"] = (
            "error",
            str(error) or "malformed_response",
        )
    except Exception:
        # Preserve a result row for unexpected parser/client failures without exposing details.
        result["status"], result["error_code"] = "error", "invalid_response"
    finally:
        result.setdefault("completion_ms", None)
    return result


async def replay_trace(
    records,
    endpoint,
    *,
    auth_token=None,
    max_inflight=64,
    max_connections=64,
    time_scale=1.0,
    drain_timeout_s=180.0,
    duration_s=None,
    transport=None,
    on_result=None,
    on_start=None,
):
    if time_scale <= 0 or max_inflight < 1 or max_connections < 1:
        raise ValueError(
            "time_scale, max_inflight, and max_connections must be positive."
        )
    headers = {"authorization": f"Bearer {auth_token}"} if auth_token else {}
    limits = httpx.Limits(
        max_connections=max_connections, max_keepalive_connections=max_connections
    )
    origin = perf_counter()
    if on_start is not None:
        on_start(origin)
    active = set()
    tasks = []
    results = []

    async def run_one(client, record):
        task = asyncio.create_task(
            _request(client, endpoint, record, origin, time_scale=time_scale)
        )
        try:
            cancel_after = record.get("cancel_after_s")
            if cancel_after is not None:
                done, _ = await asyncio.wait({task}, timeout=cancel_after)
                if not done:
                    task.cancel()
            result = await task
            if on_result is not None:
                on_result(result)
            return result
        except asyncio.CancelledError:
            task.cancel()
            outcome = (await asyncio.gather(task, return_exceptions=True))[0]
            if isinstance(outcome, dict):
                if on_result is not None:
                    on_result(outcome)
                return outcome
            raise
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async with httpx.AsyncClient(
        headers=headers,
        timeout=None,
        limits=limits,
        trust_env=False,
        transport=transport,
    ) as client:
        try:
            for record in records:
                target = record["scheduled_offset_s"] / time_scale
                await asyncio.sleep(max(0.0, target - (perf_counter() - origin)))
                if len(active) >= max_inflight:
                    row = {
                        "result_schema_version": 2,
                        "request_id": record["request_id"],
                        "model_revision": record.get("model_revision"),
                        "trace_id": record.get("trace_id"),
                        "scenario_id": record["scenario_id"],
                        "phase_id": record["phase_id"],
                        "model": record["model"],
                        "stream": record["stream"],
                        "scheduled_offset_s": record["scheduled_offset_s"],
                        "scheduled_arrival_offset_s": record["scheduled_offset_s"]
                        / time_scale,
                        "actual_submit_offset_s": None,
                        "scheduling_delay_ms": None,
                        "status": "not_submitted",
                        "error_code": "client_inflight_limit",
                    }
                    results.append(row)
                    if on_result is not None:
                        on_result(row)
                    continue
                task = asyncio.create_task(run_one(client, record))
                tasks.append(task)
                active.add(task)
                task.add_done_callback(active.discard)
            if duration_s is not None:
                await asyncio.sleep(
                    max(0.0, duration_s / time_scale - (perf_counter() - origin))
                )
            if tasks:
                _, pending = await asyncio.wait(tasks, timeout=drain_timeout_s)
                for task in pending:
                    task.cancel()
                completed = await asyncio.gather(*tasks, return_exceptions=True)
                for task, result in zip(tasks, completed):
                    if (task in pending and drain_timeout_s == 0 and duration_s is not None
                            and isinstance(result, dict)):
                        result["error_code"] = "trace_window_exhausted"
                results.extend(result for result in completed if isinstance(result, dict))
                if on_result is not None:
                    for result in completed:
                        if isinstance(result, Exception):
                            raise result
        finally:
            pending = [task for task in tasks if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
    return results


def write_results(results, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, sort_keys=True) + "\n")
