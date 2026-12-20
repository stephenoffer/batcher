"""Sizing a vLLM context window from the data rather than from the model's maximum.

The KV cache is reserved from `max_model_len`, so a 128K default over a corpus of 2K-token
prompts spends nearly all of it on lengths the data never reaches — capacity that would
otherwise be concurrent sequences. The field guides put the gap at 2-10x throughput and
prescribe a manual procedure (sample the corpus, compute P95/P99, set the number).

The invariant every test here defends is that the sizing may only ever err **generous**. A
window smaller than a prompt truncates it, which degrades output silently — strictly worse
than an oversized cache. So the prompts are counted in the engine's own tokens, the same
reserve the truncation keeps for the generation is added, headroom applied, and the result
rounded up; if the tokens cannot be counted the model's own window is kept, and if the model
refuses the result, the run falls back to its own window rather than failing.

The count used to be half a token per character, called an upper bound. It is not: 2,048
characters of one emoji encode to 6,144 tokens under cl100k_base, and the 2,048-token window
it chose for them cut the prompt by three quarters (L1).

No vLLM and no GPU: the engine class is a fake, which is what lets the *wiring* be tested
and not just the arithmetic.
"""

from __future__ import annotations

import sys
import types
from typing import ClassVar

import pytest

from batcher.ml.llm.engines import vllm as vllm_engine_mod
from batcher.ml.llm.sizing import auto_max_model_len

pytestmark = pytest.mark.unit


# --- the arithmetic ------------------------------------------------------------------


def test_a_short_corpus_reclaims_most_of_a_long_default_window():
    """The whole point: 4,000-token prompts do not need a 128K window."""
    window = auto_max_model_len(4000, max_gen_tokens=256, model_default=131072)
    assert window is not None
    assert window < 131072 // 10


@pytest.mark.parametrize("gen", [0, 256, 2000])
def test_the_window_holds_the_longest_prompt_beside_the_reserve_truncation_keeps(gen):
    """The window must hold the prompt *and* everything generated from it, and it is the
    truncation's own window, `prompt_window`, that has to hold the prompt. The sizing added
    256 generated tokens while the truncation reserved 512, so a prompt that fit the one did
    not fit the other."""
    from batcher.ml.llm.sizing import prompt_window

    tokens = 8000
    window = auto_max_model_len(tokens, max_gen_tokens=gen, model_default=131072)
    assert prompt_window(None, {"max_model_len": window}, gen) >= tokens


def test_headroom_covers_prompts_the_sample_never_saw():
    """The sample is one batch of a corpus; the true maximum can exceed it."""
    tokens = 8000
    window = auto_max_model_len(tokens, model_default=131072)
    assert window >= tokens * 1.5


def test_no_proposal_when_there_is_nothing_to_reclaim():
    """A proposal at or above the model's own window saves no cache, so the default is left
    alone rather than pinned to a number that only looks deliberate."""
    assert auto_max_model_len(4000, max_gen_tokens=256, model_default=4096) is None
    assert auto_max_model_len(1_000_000, model_default=8192) is None


def test_an_empty_sample_proposes_nothing():
    """Sizing from no observation would be a guess, and a guess here truncates prompts."""
    assert auto_max_model_len(0) is None


def test_windows_are_bucketed_so_small_drift_does_not_move_them():
    """A workload whose lengths wobble between runs should keep asking for the same window
    rather than rebuilding the cache each time."""
    a = auto_max_model_len(6000, model_default=131072)
    b = auto_max_model_len(6001, model_default=131072)
    assert a == b
    assert a % 1024 == 0


def test_the_window_grows_monotonically_with_prompt_length():
    lengths = [2000, 8000, 32000, 120000]
    windows = [auto_max_model_len(n, model_default=1_000_000) for n in lengths]
    assert windows == sorted(windows)


# --- the wiring ----------------------------------------------------------------------


class _FakeLLM:
    """Records how it was constructed; refuses a window above `max_supported`."""

    constructed: ClassVar[list[dict]] = []
    max_supported = 131072

    refuse_unsized = False

    def __init__(self, **kwargs):
        type(self).constructed.append(dict(kwargs))
        window = kwargs.get("max_model_len")
        if window is not None and window > type(self).max_supported:
            raise ValueError(f"max_model_len {window} exceeds model maximum")
        if window is None and type(self).refuse_unsized:
            raise RuntimeError("CUDA out of memory while loading the model")

    def generate(self, requests, *args, **kwargs):
        return [_FakeOutput() for _ in requests]

    def get_tokenizer(self):
        return None


class _FakeCompletion:
    text = ""
    token_ids: ClassVar[tuple] = ()
    finish_reason = "stop"
    cumulative_logprob = None


class _FakeOutput:
    """The shape `_generate_signals` reads: one completion, plus prompt token ids."""

    prompt_token_ids: ClassVar[tuple] = ()

    def __init__(self) -> None:
        self.outputs = [_FakeCompletion()]


class _Tokenizer:
    """Encodes 'a' at eight characters a token, 'b' at three, and the test tube at three tokens
    a character, so three 2,048-character prompts are 256, 683 and 6,144 tokens. Counts a BOS
    unless told not to, as a HuggingFace tokenizer does by default."""

    _TUBE = "\U0001f9ea"

    def __init__(self) -> None:
        self.encoded: list[tuple[str, dict]] = []
        self.rendered: list[dict] = []

    def encode(self, text: str, **kwargs) -> list[int]:
        self.encoded.append((text, kwargs))
        bos = 0 if kwargs.get("add_special_tokens") is False else 1
        body = -(-text.count("a") // 8) + -(-text.count("b") // 3) + 3 * text.count(self._TUBE)
        rest = len(text) - text.count("a") - text.count("b") - text.count(self._TUBE)
        return [0] * (bos + body + rest)

    def decode(self, ids: list[int]) -> str:
        return "x" * len(ids)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.rendered.append({"tokenize": tokenize, "add_generation_prompt": add_generation_prompt})
        turns = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return turns + ("<assistant>" if add_generation_prompt else "")


def _install_fake_vllm(monkeypatch, tokenizer=None):
    """Make `require("vllm", ...)` resolve to the fake engine and a trivial SamplingParams,
    and `vllm.transformers_utils.tokenizer.get_tokenizer` to `tokenizer` (a `_Tokenizer` when
    omitted), recording how it was asked for."""
    _FakeLLM.constructed = []
    _FakeLLM.max_supported = 131072
    _FakeLLM.refuse_unsized = False
    tokenizer = _Tokenizer() if tokenizer is None else tokenizer
    loads: list[tuple[tuple, dict]] = []

    class _SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def _require(module, name=None, **kwargs):
        return {"LLM": _FakeLLM, "SamplingParams": _SamplingParams}[name]

    def get_tokenizer(*args, **kwargs):
        loads.append((args, kwargs))
        if isinstance(tokenizer, Exception):
            raise tokenizer
        return tokenizer

    module = types.ModuleType("vllm.transformers_utils.tokenizer")
    module.get_tokenizer = get_tokenizer
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils", types.ModuleType("tu"))
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.tokenizer", module)
    monkeypatch.setattr("batcher._internal.optional.require", _require)
    _FakeLLM.tokenizer_loads = loads
    # The built engine's own tokenizer, which a failed load for the sizing does not affect.
    _FakeLLM.tokenizer = _Tokenizer() if isinstance(tokenizer, Exception) else tokenizer
    return _FakeLLM


def test_auto_defers_the_build_until_it_has_seen_a_batch(monkeypatch):
    """Sizing from the data means the engine cannot exist before the data does."""
    fake = _install_fake_vllm(monkeypatch)
    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto")()
    assert fake.constructed == [], "the engine was built before any prompt was seen"
    engine(["hello " * 200])
    assert len(fake.constructed) == 1
    assert fake.constructed[0]["max_model_len"] > 0


def test_an_explicit_window_still_builds_eagerly(monkeypatch):
    """Only the opt-in path changes construction timing; everything else is as before."""
    fake = _install_fake_vllm(monkeypatch)
    vllm_engine_mod.vllm_engine("m", max_model_len=8192)()
    assert len(fake.constructed) == 1
    assert fake.constructed[0]["max_model_len"] == 8192


def test_default_path_builds_eagerly_and_pins_no_window(monkeypatch):
    fake = _install_fake_vllm(monkeypatch)
    vllm_engine_mod.vllm_engine("m")()
    assert len(fake.constructed) == 1
    assert "max_model_len" not in fake.constructed[0]


def test_a_refused_window_falls_back_to_the_models_own(monkeypatch):
    """Auto sizing may cost throughput; it must never cost a run. The model's true maximum
    is not knowable before the engine exists, so the refusal is the signal."""
    fake = _install_fake_vllm(monkeypatch)
    fake.max_supported = 1024  # smaller than any window the sizer will propose
    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto")()
    with pytest.warns(UserWarning, match="max_model_len='auto'"):
        engine(["hello " * 500])
    assert len(fake.constructed) == 2, "expected one refused attempt then one fallback"
    assert "max_model_len" not in fake.constructed[1]


def test_the_generation_budget_is_reserved_not_assumed_to_fit(monkeypatch):
    fake = _install_fake_vllm(monkeypatch)
    prompts = ["x" * 4000]
    small = vllm_engine_mod.vllm_engine("m", max_model_len="auto")()
    small(prompts)
    big = vllm_engine_mod.vllm_engine("m", max_model_len="auto", sampling={"max_tokens": 8000})()
    big(prompts)
    assert fake.constructed[1]["max_model_len"] > fake.constructed[0]["max_model_len"]


def test_the_engine_is_built_once_across_many_batches(monkeypatch):
    """Deferring the build must not turn a load-once model into a load-per-batch one — the
    exact antipattern the class-UDF shape exists to prevent."""
    fake = _install_fake_vllm(monkeypatch)
    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto")()
    for _ in range(5):
        engine(["hello"])
    assert len(fake.constructed) == 1


def test_a_dict_request_is_measured_by_its_prompt_text(monkeypatch):
    """A request can be a dict (an adapter tag, a per-row budget); sizing must read its text,
    not the dict's repr, which would inflate the window it asks for. A dict that carries an
    image is not priced from its text at all (L2): see the image tests below."""
    fake = _install_fake_vllm(monkeypatch)
    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto")()
    engine([{"prompt": "hi", "adapter": "a" * 4000}])
    assert fake.constructed[0]["max_model_len"] == 2048  # the floor, not an inflated window


# --- counting in the engine's own tokens (L1) ------------------------------------------


class _ServingLLM(_FakeLLM):
    """A fake engine that serves the tokenizer, declares an 8,192-token model, and records the
    prompts it was asked to generate from."""

    served: ClassVar[list] = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        config = types.SimpleNamespace(max_model_len=kwargs.get("max_model_len") or 8192)
        self.llm_engine = types.SimpleNamespace(model_config=config)
        # What had been encoded when the engine was built: the sizing's count, and nothing of
        # the truncation, which runs on the built engine's own tokenizer afterwards.
        type(self).before_build = list(type(self).tokenizer.encoded)

    def get_tokenizer(self):
        return type(self).tokenizer

    def generate(self, requests, *args, **kwargs):
        type(self).served.extend(requests)
        return super().generate(requests, *args, **kwargs)


def _serving(monkeypatch, tokenizer=None):
    _install_fake_vllm(monkeypatch, tokenizer)
    _ServingLLM.constructed = _FakeLLM.constructed
    _ServingLLM.served = []
    monkeypatch.setattr(
        "batcher._internal.optional.require",
        lambda module, name=None, **kw: {
            "LLM": _ServingLLM,
            "SamplingParams": lambda **k: types.SimpleNamespace(kwargs=k),
        }[name],
    )
    monkeypatch.setattr(vllm_engine_mod, "declared_context", lambda model: 8192)
    return _ServingLLM


def test_a_6144_token_prompt_fits_an_8192_token_model_uncut(monkeypatch, recwarn):
    # The audit's fixture: equal-length prompts of 2,048 characters that encode to 256, 683
    # and 6,144 tokens. Half a token a character sized all three as 1,024, chose a 2,048-token
    # window, kept 1,536 of it for the prompt, and cut the last by three quarters.
    llm = _serving(monkeypatch)
    prompts = ["a" * 2048, "b" * 2048, _Tokenizer._TUBE * 2048]
    assert [len(llm.tokenizer.encode(p)) - 1 for p in prompts] == [256, 683, 6144]

    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto", sampling={"max_tokens": 256})()
    engine(prompts)

    assert llm.served == prompts, "a prompt reached the engine shortened"
    assert not [w for w in recwarn if "truncated" in str(w.message)]
    window = llm.constructed[0].get("max_model_len")
    assert window is None or window >= 6145 + 512, window


def test_the_tokenizer_is_loaded_as_the_engine_will_load_it(monkeypatch):
    llm = _serving(monkeypatch)
    options = {"tokenizer": "org/tok", "tokenizer_mode": "slow", "trust_remote_code": True}
    engine = vllm_engine_mod.vllm_engine(
        "org/model", max_model_len="auto", revision="r1", tokenizer_revision="t2", **options
    )()
    engine(["a" * 64])
    assert llm.tokenizer_loads == [
        (("org/tok",), {"tokenizer_mode": "slow", "trust_remote_code": True, "revision": "t2"})
    ]

    llm = _serving(monkeypatch)
    vllm_engine_mod.vllm_engine("org/model", max_model_len="auto", revision="r1")()(["a"])
    # With no tokenizer named, vLLM loads the model's own at the model's revision.
    assert llm.tokenizer_loads == [
        (("org/model",), {"tokenizer_mode": "auto", "trust_remote_code": False, "revision": "r1"})
    ]


def test_a_completion_is_counted_with_the_tokenizers_own_special_tokens(monkeypatch):
    # vLLM passes no `add_special_tokens` for a text prompt, so the tokenizer's default (a BOS
    # here) is part of what it runs, and part of what the sizing must count.
    llm = _serving(monkeypatch)
    vllm_engine_mod.vllm_engine("m", max_model_len="auto")()(["a" * 64])
    assert llm.before_build == [("a" * 64, {})], llm.before_build


def test_a_chat_request_is_counted_through_its_template_and_system_turn(monkeypatch):
    llm = _serving(monkeypatch)
    llm.chat = lambda self, requests, *a, **k: [_FakeOutput() for _ in requests]
    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto", chat=True, system="Be brief.")()
    engine(["b" * 30])
    assert llm.tokenizer.rendered[0] == {"tokenize": False, "add_generation_prompt": True}
    assert [text for text, _ in llm.before_build] == [
        "<system>Be brief.<user>" + "b" * 30 + "<assistant>"
    ]


def test_without_the_engines_tokenizer_auto_keeps_the_models_window(monkeypatch):
    # A guess is what cut the prompt; with no tokenizer to count by, the sizing declines.
    llm = _serving(monkeypatch, OSError("no tokenizer files"))
    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto")()
    with pytest.warns(UserWarning, match="model's own window"):
        engine(["a" * 64])
    assert "max_model_len" not in llm.constructed[0]


# --- a request longer than the first batch's, after the engine is built (L2) -------------


def _auto(monkeypatch, **options):
    """An auto-sized engine whose first batch was short, so its window is the 2,048 floor."""
    llm = _serving(monkeypatch)
    engine = vllm_engine_mod.vllm_engine(
        "m", max_model_len="auto", sampling={"max_tokens": 256}, **options
    )()
    engine(["a" * 64])
    assert llm.constructed[-1]["max_model_len"] == 2048
    return llm, engine


def _cut(record) -> list[str]:
    return [str(w.message) for w in record if "truncated" in str(w.message)]


def test_a_long_prompt_after_a_short_first_batch_is_served_whole(monkeypatch):
    # The window was sized for the first batch; a later 6,144-token prompt fits the model,
    # so it is the sizing that was short, and the user never asked for a cut.
    llm, engine = _auto(monkeypatch)
    long = _Tokenizer._TUBE * 2048
    with pytest.warns(UserWarning, match="rebuilt") as record:
        engine([long, "a" * 8])
    assert llm.served[-2:] == [long, "a" * 8]
    assert not _cut(record)
    assert "max_model_len" not in llm.constructed[-1], "not rebuilt at the model's window"
    # Once at the model's own window, a later long prompt needs no second rebuild.
    engine([long])
    assert len(llm.constructed) == 2


def test_a_chat_request_is_priced_with_its_template_before_it_is_sent(monkeypatch):
    # 1,500 characters fit the 1,536-token prompt window as raw text; rendered with the system
    # turn and the template's markers they do not, and that is what the engine would run.
    llm, engine = _auto(monkeypatch, chat=True, system="Answer in one word, please.")
    llm.chat = lambda self, requests, *a, **k: [_FakeOutput() for _ in requests]
    with pytest.warns(UserWarning, match="rebuilt"):
        engine(["x" * 1500])
    assert len(llm.constructed) == 2
    assert "max_model_len" not in llm.constructed[-1]


def test_an_image_request_is_not_priced_by_its_text_alone(monkeypatch):
    # An image's tokens are counted by the model's processor, which the sizing does not have,
    # so a window sized from text cannot be known to hold one.
    llm, engine = _auto(monkeypatch)
    with pytest.warns(UserWarning, match="rebuilt"):
        engine([{"prompt": "describe it", "image": object()}])
    assert "max_model_len" not in llm.constructed[-1]


def test_a_first_batch_with_an_image_keeps_the_models_window(monkeypatch):
    llm = _serving(monkeypatch)
    engine = vllm_engine_mod.vllm_engine("m", max_model_len="auto")()
    with pytest.warns(UserWarning, match="model's own window"):
        engine([{"prompt": "describe it", "image": object()}])
    assert "max_model_len" not in llm.constructed[0]


def test_past_the_models_own_window_the_truncation_policy_still_decides(monkeypatch):
    llm, engine = _auto(monkeypatch)
    too_long = "b" * 30_000  # 10,000 tokens against an 8,192-token model
    with pytest.warns(UserWarning) as record:
        engine([too_long])
    assert _cut(record), "a prompt the model cannot hold was neither cut nor refused"
    assert len(llm.served[-1]) < len(too_long)


def test_an_explicit_window_keeps_its_truncation_and_is_never_rebuilt(monkeypatch):
    llm = _serving(monkeypatch)
    engine = vllm_engine_mod.vllm_engine("m", max_model_len=2048)()
    with pytest.warns(UserWarning) as record:
        engine([_Tokenizer._TUBE * 2048])
    assert _cut(record)
    assert len(llm.constructed) == 1


def test_a_failed_rebuild_names_the_rows_that_needed_it(monkeypatch):
    from batcher._internal.errors import ExecutionError

    llm, engine = _auto(monkeypatch)
    llm.max_supported = 0  # the model's own window cannot be built either
    llm.refuse_unsized = True
    with pytest.raises(ExecutionError, match=r"rows \[1\]"):
        engine(["a" * 8, _Tokenizer._TUBE * 2048])
