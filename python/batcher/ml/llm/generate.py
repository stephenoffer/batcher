"""LLM batch generation — the columnar half of offline text generation.

Builds each row's request from its columns (a `template`, an image column for
vision-language models, a per-row LoRA adapter tag, per-row sampling overrides), hands
the batch to an `Engine`, and appends the generated text — optionally parsed as JSON
into a struct column, and with per-row token usage, finish reason, and logprob.

Two entry points over **one** implementation: `llm_udf` packages the work as a
load-once class UDF (what `ds.ml.generate` schedules on GPU actors), and `llm_generate`
streams `RecordBatch`es for library use by instantiating that same class. Both describe
what they want with a single `GenerateSpec`, so an option added to one reaches the other
by construction rather than by remembering to.

The engine is built **once per worker** and does its *own* continuous batching, so no
outer batch size is imposed by default: an outer fixed batch would fight vLLM's
scheduler, and re-chunking the caller's stream would change its memory shape. Both are
available through `llm_generate(target_batch_rows=...)` when a caller wants them.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

from batcher.metadata.udf_stats import carry_udf_identity
from batcher.ml.llm.columns import _usage_columns as _usage_columns  # test seam (relocated)
from batcher.ml.llm.engines import Engine, EngineFactory
from batcher.ml.llm.requests import (
    GenerateSpec,
    _build_requests,
    _length_sorted_order,
    _restore_order,
)
from batcher.ml.llm.requests import _decode_image_inputs as _decode_image_inputs  # test seam

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["llm_generate", "llm_udf"]


def llm_udf(
    engine_factory: EngineFactory,
    *,
    prompt_column: str,
    output_column: str = "response",
    template: str | None = None,
    image_column: str | None = None,
    adapter_column: str | None = None,
    max_tokens_column: str | None = None,
    temperature_column: str | None = None,
    few_shot: list[tuple[str, str]] | None = None,
    parse_json: bool = False,
    raw_column: str | None = None,
    usage: bool = False,
    finish_reason: bool = False,
    logprobs: bool = False,
    dedup: bool = False,
    skip_null_prompts: bool = False,
    request_id_column: str | None = None,
    request_id_key: str | list[str] | None = None,
) -> type:
    """A **load-once class UDF** that appends an LLM-generated column to each batch.

    The implementation both entry points share, packaged as a class so `map_batches`
    builds the engine once per worker and schedules it on GPU actors — which is what lets
    `ds.ml.generate` reuse the whole `num_gpus`/`concurrency`/`accelerator_type`
    machinery instead of owning a second scheduler. A plain function would rebuild the
    engine (reloading the model) on every batch.

    Examples:
        .. doctest::

            >>> from batcher.ml import llm_udf, vllm_engine  # doctest: +SKIP
            >>> engine = vllm_engine("meta-llama/Llama-3-8B")  # doctest: +SKIP
            >>> udf = llm_udf(engine, prompt_column="question")  # doctest: +SKIP
            >>> ds.map_batches(udf, num_gpus=1).collect()  # doctest: +SKIP

    Args:
        engine_factory: zero-arg callable returning an `Engine`; called once per worker.
        prompt_column: the text column to send (ignored when `template` is set).
        output_column: name of the appended generated column.
        template: optional ``str.format`` template over the row's columns.
        image_column: optional image column for vision-language models.
        adapter_column: optional per-row LoRA adapter name.
        max_tokens_column: optional column giving each row its own token budget, so one
            batch can mix a 16-token classification with a 2000-token summary instead of
            paying the longest budget for every row. A null uses the engine's default.
        temperature_column: optional column giving each row its own sampling temperature
            (a null uses the engine's default), so a factual extraction and a creative
            rewrite can share one pass over the data.
        few_shot: fixed ``(input, output)`` demonstration pairs prepended to every prompt,
            so the model is shown the task format once rather than per row in a template.
        parse_json: parse each output as JSON into a struct column (null on error).
        raw_column: with `parse_json`, also keep each output's unparsed text in this
            column, so a row whose struct is null (a parse failure) still has the text.
        usage: also append ``prompt_tokens`` / ``completion_tokens``.
        finish_reason: also append a ``finish_reason`` column, so a generation truncated
            at ``max_tokens`` is detectable rather than silently corrupting a parse.
        logprobs: also append a ``logprob`` column holding the generation's cumulative
            log-probability — the model's own confidence, for routing the least certain
            rows to review. Null for an engine that does not report one.
        dedup: send each distinct prompt to the engine only once and copy its result to
            every row that repeats it — a throughput win for deterministic decoding over a
            corpus with duplicate prompts. Leave off when sampling and you want an
            independent draw per row even for identical prompts.
        skip_null_prompts: leave a row whose `prompt_column` is null out of the request
            and give it a null output, instead of sending it as ``""``. Off by default;
            turn it on to stop spending a decode slot (GPU engine) or a billed request
            (hosted engine) on a row that has no prompt. Ignored when `template` or
            `image_column` is set.
        request_id_column: give every request a stable id, sent to an engine that accepts
            one (`http_engine` sends it as a header) and recorded in this column. A column
            of this name in the data supplies the ids; otherwise each is derived from the
            row's request content (see `request_id_key`) and appended. Retries resend the
            same id. Requests become ``{"prompt": ..., "request_id": ...}`` dicts, so a
            custom engine must accept the dict form.
        request_id_key: column(s) folded into a derived id, so rows sending identical
            requests get distinct ids. Only meaningful when the ids are derived.

    Returns:
        A class whose instances map a `pyarrow.RecordBatch` to the batch plus the
        generated column(s).

    Raises:
        PlanError: If `raw_column` is set without `parse_json`, or names `output_column`;
            or if `request_id_key` is set without `request_id_column`.
    """
    _check_raw_column(raw_column, parse_json=parse_json, output_column=output_column)
    key = _check_request_id(request_id_column, request_id_key, output_column)
    spec = GenerateSpec(
        prompt_column=prompt_column,
        output_column=output_column,
        template=template,
        image_column=image_column,
        adapter_column=adapter_column,
        max_tokens_column=max_tokens_column,
        temperature_column=temperature_column,
        few_shot=tuple(tuple(pair) for pair in few_shot) if few_shot else None,
        parse_json=parse_json,
        raw_column=raw_column,
        usage=usage,
        finish_reason=finish_reason,
        logprobs=logprobs,
        dedup=dedup,
        skip_null_prompts=skip_null_prompts,
        request_id_column=request_id_column,
        request_id_key=key,
    )

    class _LlmGenerate:
        """Holds one engine for the worker's lifetime; called once per batch."""

        def __init__(self) -> None:
            self._engine = engine_factory()

        def __call__(self, batch: pa.RecordBatch) -> pa.RecordBatch:
            return _generate_batch(self._engine, batch, spec)

        def close(self) -> None:
            """Release the engine when the worker is done with it.

            `close` is the teardown contract `core.udf.lifecycle` and `InferencePool` look
            for, and they look for it on *this* object — so an engine holding a request
            thread pool (the OpenAI and Anthropic ones do) or a loaded model never heard
            about it, and its threads outlived every worker that was built. Best-effort by
            the same contract: the rows are already produced.
            """
            close = getattr(self._engine, "close", None)
            if callable(close):
                close()

    # Keyed as the engine it runs rather than as this class, whose one name made every
    # `generate` call in a process share a single `max_errored_rows` allowance.
    carry_udf_identity(_LlmGenerate, engine_factory)
    return _LlmGenerate


def llm_generate(
    batches: Iterable[pa.RecordBatch],
    engine_factory: EngineFactory,
    *,
    prompt_column: str,
    output_column: str = "response",
    template: str | None = None,
    image_column: str | None = None,
    adapter_column: str | None = None,
    max_tokens_column: str | None = None,
    temperature_column: str | None = None,
    few_shot: list[tuple[str, str]] | None = None,
    parse_json: bool = False,
    usage: bool = False,
    finish_reason: bool = False,
    logprobs: bool = False,
    dedup: bool = False,
    skip_null_prompts: bool = False,
    request_id_column: str | None = None,
    request_id_key: str | list[str] | None = None,
    num_workers: int = 1,
    target_batch_rows: int | None = None,
) -> Iterator[pa.RecordBatch]:
    """Append an LLM-generated `output_column` to each batch.

    The streaming form of `llm_udf`, and built from it, so the two cannot produce
    different columns for the same input. By default each input batch comes back with the
    generated column appended and its **row boundaries unchanged**, generated by a single
    engine — the same shape `ds.ml.generate` produces. `num_workers` and
    `target_batch_rows` opt into extra scheduling on top of that; see their descriptions
    for what each costs.

    Examples:
        .. doctest::

            >>> import batcher as bt  # doctest: +SKIP
            >>> from batcher.ml import llm_generate, vllm_engine  # doctest: +SKIP
            >>> engine = vllm_engine("meta-llama/Llama-3-8B")  # doctest: +SKIP
            >>> batches = ds.iter_batches()  # doctest: +SKIP
            >>> out = list(llm_generate(batches, engine, prompt_column="q"))  # doctest: +SKIP

    Args:
        batches: an iterable of `pyarrow.RecordBatch`.
        engine_factory: zero-arg callable returning an engine (``list[str]`` →
            sequence of strings); called once per worker so the model loads once.
        prompt_column: the text column to send (ignored if `template` is set, which
            builds prompts from any columns).
        output_column: name of the appended generated column.
        template: optional ``str.format`` template over the row's columns.
        image_column: optional image column (raw bytes, or a decoded ``(H, W, 3)``
            tensor) for **vision-language** models. Each request becomes
            ``{"prompt": text, "image": PIL.Image}``; the engine must be vision-capable
            (`vllm_engine` on a multimodal model handles it).
        adapter_column: optional column naming the **LoRA adapter** to use per row
            (multi-adapter serving). The engine routes each row to that adapter; a null
            uses the base model. Pair with ``vllm_engine(lora_paths={name: path})``.
        max_tokens_column: optional per-row token budget; a null uses the engine default.
        temperature_column: optional per-row sampling temperature; a null uses the
            engine default.
        few_shot: fixed ``(input, output)`` demonstration pairs prepended to every prompt.
        parse_json: parse each output as JSON into a struct column (guided/structured
            decoding); on a parse error the row's value is null.
        usage: also append integer ``prompt_tokens`` and ``completion_tokens`` columns
            (the per-row token counts the engine reported — `vllm_engine` and
            `http_engine` do). Aggregate them to track cost (tokens * price) or
            throughput. Null for an engine that does not report usage.
        finish_reason: also append a string ``finish_reason`` column (``"stop"`` when the
            model finished, ``"length"`` when it was cut off at ``max_tokens``). Without
            it a truncated generation is indistinguishable from a complete one, and it
            silently corrupts a downstream `parse_json`. Null for an engine that does not
            report one.
        logprobs: also append a float ``logprob`` column (the generation's cumulative
            log-probability). Null for an engine that does not report one.
        dedup: run each distinct prompt through the engine only once and copy its result to
            the rows that repeat it. A throughput win for deterministic decoding over a
            corpus with duplicate prompts; leave off for independent samples per row.
        skip_null_prompts: leave a row whose `prompt_column` is null out of the request
            and give it a null output, instead of sending it as ``""``. Off by default;
            turn it on to stop spending a decode slot (GPU engine) or a billed request
            (hosted engine) on a row that has no prompt. Ignored when `template` or
            `image_column` is set.
        request_id_column: give every request a stable id, sent to an engine that accepts
            one and recorded in this column (see `llm_udf`).
        request_id_key: column(s) folded into a derived request id.
        num_workers: how many engines to build **in this process** and run batches
            across. Leave at ``1`` for a GPU-resident engine: each worker calls
            `engine_factory` again, so ``2`` loads two full copies of the weights onto
            the same device. Raise it for a network-bound engine such as `http_engine`,
            where the workers are waiting on sockets rather than holding a model.
        target_batch_rows: re-chunk the stream to about this many rows per engine call,
            hill-climbing the size for throughput. Unset (the default) preserves the
            caller's batch boundaries. Setting it helps when the caller's batches are far
            smaller than the engine's scheduler can fill, and costs the memory of holding
            that many rows.

    Yields:
        Each input batch with `output_column` appended, in order. With
        `target_batch_rows` set the boundaries are the re-chunked ones instead.
    """
    worker_class = llm_udf(
        engine_factory,
        prompt_column=prompt_column,
        output_column=output_column,
        template=template,
        image_column=image_column,
        adapter_column=adapter_column,
        max_tokens_column=max_tokens_column,
        temperature_column=temperature_column,
        few_shot=few_shot,
        parse_json=parse_json,
        usage=usage,
        finish_reason=finish_reason,
        logprobs=logprobs,
        dedup=dedup,
        skip_null_prompts=skip_null_prompts,
        request_id_column=request_id_column,
        request_id_key=request_id_key,
    )
    if num_workers <= 1 and target_batch_rows is None:
        # The documented default: one engine, the caller's batches, in order. No pool,
        # because a pool here would re-chunk the stream and build a second engine — both
        # of which this function's contract says it does not do.
        worker = worker_class()
        for batch in batches:
            yield worker(batch)
        return
    yield from _pooled(batches, worker_class, num_workers, target_batch_rows)


def _pooled(
    batches: Iterable[pa.RecordBatch],
    worker_class: type,
    num_workers: int,
    target_batch_rows: int | None,
) -> Iterator[pa.RecordBatch]:
    """Run the same worker across an `InferencePool`, re-chunking toward throughput.

    Only reached when the caller explicitly asks for more than one worker or a target
    batch size, since both change the shape `llm_generate` otherwise promises.
    """
    from batcher.ml.inference import InferencePool

    pool = InferencePool(
        worker_class,
        num_workers=num_workers,
        target_batch_rows=target_batch_rows or 256,
        objective="throughput",
    )
    yield from pool.run(batches)


def _generate_batch(
    engine: Engine, batch: pa.RecordBatch, spec: GenerateSpec | None = None, **spec_kwargs: Any
) -> pa.RecordBatch:
    """One batch through the engine: build requests, generate, append the columns.

    The single place the columnar work lives, reached by both entry points, so the two
    cannot drift. Pass a `GenerateSpec`, or the spec's fields as keywords — the latter is
    the seam the engine tests drive, so a caller need not construct a spec to exercise
    one batch.

    Requests are dispatched **length-sorted** and the results un-permuted (see
    `_length_sorted_order`), so the appended columns line up with the caller's rows
    exactly as they did before.
    """
    from batcher.ml.tabular.features import append_columns

    if spec is None:
        spec = GenerateSpec(**spec_kwargs)

    from batcher.ml.llm.channels import finish_reason_sink, logprob_sink, usage_sink

    requests = _build_requests(spec, batch)
    # A row with no prompt at all never reaches the engine (see `_prompted_rows`). The
    # pipeline below runs on the prompted rows only and the results are scattered back, so
    # everything between here and the scatter is unchanged and unaware.
    prompted = _prompted_rows(spec, batch)
    live = requests if prompted is None else [requests[i] for i in prompted]

    if not live:
        outputs: list = [None] * len(requests)
        row_reported = _Reported(
            usage=[None] * len(requests) if spec.usage else None, reasons=None, logprobs=None
        )
    else:
        # Collapse identical prompts to distinct requests when asked (`dedup`); the engine then
        # runs each once and its result is copied to every row that shared it.
        uniques, inverse = _dedup_requests(live) if spec.dedup else (live, None)
        order = _length_sorted_order(uniques)
        with usage_sink().capture(), finish_reason_sink().capture(), logprob_sink().capture():
            generated = list(engine([uniques[i] for i in order]))
            reported = _Reported(
                usage=usage_sink().collected(),
                reasons=finish_reason_sink().collected(),
                logprobs=logprob_sink().collected(),
            )
        if len(generated) != len(order):
            raise _count_mismatch(engine, len(generated), len(order))
        # Undo the length-sort (dispatch → unique order), then fan uniques back out to rows.
        unique_outputs = _restore_order(generated, order)
        outputs = _fan_out(unique_outputs, inverse)
        row_reported = _row_reported(engine, reported, order, inverse, spec)
        if prompted is not None:
            n = len(requests)
            outputs = _scatter(outputs, prompted, n)
            row_reported = _Reported(
                usage=_scatter(row_reported.usage, prompted, n),
                reasons=_scatter(row_reported.reasons, prompted, n),
                logprobs=_scatter(row_reported.logprobs, prompted, n),
            )

    arrays = [_output_column(outputs, spec)]
    if spec.raw_column is not None:
        arrays.append(_text_column(outputs))
    # Everything is already in row order (order un-applied, uniques fanned out), so the
    # column builders un-permute nothing: pass order=None.
    arrays += _reported_columns(engine, outputs, None, row_reported, spec)
    appended = dict(zip(spec.appended_columns, arrays, strict=True))
    if spec.request_id_column is not None and spec.request_id_column not in batch.schema.names:
        # A derived id is recorded beside the output; a supplied one is already a column.
        appended[spec.request_id_column] = _text_column(
            [r.get("request_id") if isinstance(r, dict) else None for r in requests]
        )
    # `append_columns` **replaces** a name the batch already carries. Building the batch by
    # hand appended it instead, and Arrow permits duplicate field names — so re-generating
    # into the column you read, or a second pass over the default `response`, produced two
    # columns of one name that `to_pydict()` and every expression disagree about.
    return append_columns(batch, appended)


def _prompted_rows(spec: GenerateSpec, batch: pa.RecordBatch) -> list[int] | None:
    """Row indices that carry a prompt, or `None` when every row does (the common case).

    Empty unless `skip_null_prompts` is set. A null prompt cell renders as ``""`` and is
    dispatched — `requests._cell`'s documented behaviour, pinned end to end by
    `tests/unit/test_llm_template.py`, so it stays the default. This is the opt-out, for the
    two costs that behaviour carries; the first is the one that reaches an invoice:

    * the row **spent a generation**. On `vllm_engine` that is a decode slot; on the hosted
      engines it is a billed request per null row, for a prompt that was never there.
    * the answer came back indistinguishable from a real one. The engine returns *something*
      for an empty prompt, so `response` held a plausible generation and nothing downstream
      could separate "the model said this" from "there was nothing to ask".

    Skipping them makes the output null instead, which is what `_output_column` already
    documents for a row the engine could not generate for.

    Only the unambiguous case is claimed, even with the flag on. A `template` builds the
    prompt from other columns, so a null there is a null *field* and the `_cell` rendering
    stands; an `image_column` means the image is the input and the text is a caption that may
    legitimately be absent. Either one present, and every row is treated as prompted.

    Args:
        spec: The generation spec.
        batch: The batch about to be dispatched.

    Returns:
        The indices to dispatch, or `None` to dispatch every row unchanged.
    """
    if not spec.skip_null_prompts:
        return None
    if spec.template is not None or spec.image_column is not None:
        return None
    column = batch.column(spec.prompt_column)
    if column.null_count == 0:
        return None
    return [i for i, valid in enumerate(column.is_valid().to_pylist()) if valid]


def _scatter(values: list | None, positions: list[int], total: int) -> list | None:
    """`values` placed back at `positions` in a `total`-length row of nulls.

    The inverse of the `[requests[i] for i in prompted]` narrowing above. `None` in, `None`
    out, so a channel the spec never asked for stays absent rather than becoming a column of
    nulls.
    """
    if values is None:
        return None
    out: list = [None] * total
    for value, position in zip(values, positions, strict=True):
        out[position] = value
    return out


def _dedup_requests(requests: list) -> tuple[list, list[int]]:
    """Collapse identical requests → ``(uniques, inverse)`` with ``inverse[row]`` its index.

    Only plain-string requests are deduped. A dict request (per-row image, adapter, or
    sampling override) is treated as unique — two rows with the same prompt but different
    token budgets are genuinely different requests, and an image is not hashable anyway.
    The one exception is a dict carrying a ``request_id`` and no image: every field it
    sends, the id included, is then compared, so only rows sending the *same* request with
    the *same* id collapse, and the id the engine sent is the id each row records.
    """
    uniques: list = []
    inverse: list[int] = []
    seen: dict[object, int] = {}
    for request in requests:
        key = _dedup_key(request)
        if key is not None and key in seen:
            inverse.append(seen[key])
            continue
        position = len(uniques)
        if key is not None:
            seen[key] = position
        uniques.append(request)
        inverse.append(position)
    return uniques, inverse


def _dedup_key(request: object) -> object | None:
    """The identity `_dedup_requests` compares, or `None` for a request never collapsed."""
    if isinstance(request, str):
        return request
    if isinstance(request, dict) and "request_id" in request and "image" not in request:
        return tuple(sorted((k, repr(v)) for k, v in request.items()))
    return None


def _check_request_id(
    column: str | None, key: str | list[str] | None, output_column: str
) -> tuple[str, ...] | None:
    """Validate the request-id options and normalize `key` to a tuple."""
    from batcher._internal.errors import PlanError

    if column is None:
        if key is not None:
            raise PlanError(
                "generate(request_id_key=...) folds columns into a derived request id, so it "
                "needs request_id_column=... naming where the ids go"
            )
        return None
    if column == output_column:
        raise PlanError(
            f"generate(): request_id_column and output_column are both {column!r}; name them apart"
        )
    if key is None:
        return None
    return (key,) if isinstance(key, str) else tuple(key)


def _fan_out(values: list, inverse: list[int] | None) -> list:
    """Copy each unique value out to the rows that share it, or return it unchanged."""
    if inverse is None:
        return values
    return [values[i] for i in inverse]


def _row_reported(
    engine: Engine,
    reported: _Reported,
    order: list[int],
    inverse: list[int] | None,
    spec: GenerateSpec,
) -> _Reported:
    """`reported` (dispatch order over uniques) restored and fanned out to row order.

    Only the channels the spec asked for are resolved. Usage keeps the legacy
    ``engine.last_usage`` fallback, un-permuted and fanned out the same way, so an engine
    that reports usage only through that attribute still lines its counts up with the rows.
    """
    u = len(order)

    def resolve(values: list | None, *, fallback: list | None = None) -> list | None:
        chosen = values if values is not None else fallback
        if chosen is None or len(chosen) != u:
            return None
        return _fan_out(_restore_order(chosen, order), inverse)

    usage = reasons = logprobs = None
    if spec.usage:
        # A [None]*n list (not None) bypasses _usage_columns' own last_usage re-read, which
        # would see the shorter unique-length list and raise a spurious count mismatch.
        n = len(inverse) if inverse is not None else u
        usage = resolve(reported.usage, fallback=getattr(engine, "last_usage", None)) or [None] * n
    if spec.finish_reason:
        reasons = resolve(reported.reasons)
    if spec.logprobs:
        logprobs = resolve(reported.logprobs)
    return _Reported(usage=usage, reasons=reasons, logprobs=logprobs)


class _Reported:
    """What the engine pushed into the per-call channels, in dispatch order."""

    __slots__ = ("logprobs", "reasons", "usage")

    def __init__(self, usage: list | None, reasons: list | None, logprobs: list | None) -> None:
        self.usage = usage
        self.reasons = reasons
        self.logprobs = logprobs


def _output_column(outputs: list, spec: GenerateSpec) -> Any:
    """The generated column: parsed JSON structs, or plain strings."""
    import pyarrow as pa

    from batcher.ml.llm.columns import _safe_json

    if spec.parse_json:
        return pa.array([_safe_json(o) for o in outputs])
    return _text_column(outputs)


def _text_column(outputs: list) -> Any:
    """The outputs as a string column, a missing generation staying null."""
    import pyarrow as pa

    # A row the engine could not generate for stays **null**. `str(None)` renders the
    # four-letter word "None", which is a plausible-looking generation that no downstream
    # filter can tell from a real one — the same trap `requests._cell` guards on the input
    # side, and the reason `parse_json` and every reported column already null out.
    return pa.array([None if o is None else str(o) for o in outputs], type=pa.string())


def _reported_columns(
    engine: Engine, outputs: list, order: list[int], reported: _Reported, spec: GenerateSpec
) -> list:
    """The optional side-channel columns, in the order `GenerateSpec.appended_columns`
    names them — the one place that ordering is decided for both."""
    from batcher.ml.llm.columns import _finish_reason_column, _logprob_column

    n = len(outputs)
    arrays: list = []
    if spec.usage:
        arrays.extend(_usage_columns(engine, n, reported.usage, order))
    if spec.finish_reason:
        arrays.append(_finish_reason_column(reported.reasons, n, order))
    if spec.logprobs:
        arrays.append(_logprob_column(reported.logprobs, n, order))
    return arrays


def _check_raw_column(raw_column: str | None, *, parse_json: bool, output_column: str) -> None:
    """Refuse a `raw_column` that would duplicate or collide with the generated column."""
    if raw_column is None:
        return
    from batcher._internal.errors import PlanError

    if not parse_json:
        raise PlanError(
            "generate(raw_column=...) keeps the text a JSON parse replaces, so it needs "
            "parse_json=True; without it the output column already is the raw text"
        )
    if raw_column == output_column:
        raise PlanError(
            f"generate(): raw_column and output_column are both {raw_column!r}; name them apart"
        )


def _count_mismatch(engine: object, got: int, expected: int) -> Exception:
    from batcher._internal.errors import BackendError

    return BackendError(
        f"{type(engine).__name__} returned {got} generations for {expected} requests; "
        "an engine must return exactly one string per request, in request order."
    )
