# Prompts and conversations

This page covers the text on either side of a generation call: building prompts from row columns, keeping them inside the model's context window, handling rows with no prompt, and reading a stored conversation column back out. The column helpers on this page are expressions, so prompt assembly runs in the data plane with no per-row Python loop.

## Building prompts from columns

When the prompt is more than a single column, pass a `template`: a `str.format` string over the row's columns. Each row's prompt is then `template.format(**row)`, and `prompt_column` is ignored. A null in a referenced column renders as empty text rather than the word `None`.

```python
# docs: skip
from batcher.ml import llm_generate, vllm_engine

engine = vllm_engine("meta-llama/Llama-3-8B", sampling={"max_tokens": 128})
summaries = llm_generate(
    ds.iter_batches(),
    engine,
    prompt_column="text",  # required, and ignored once a template is set
    template="Summarize the following {category} review in one sentence:\n\n{text}",
    output_column="summary",
)
```

Put the fixed text first. A shared instruction prefix, whether a system prompt baked into the template or the same leading text on every row, is encoded once when prefix caching is on, and `vllm_engine` turns it on by default. A long fixed preamble then costs little across millions of rows.

To build the prompt column as its own expression before generation, {py:func}`bt.render_template <batcher.render_template>` fills
named `{placeholder}` slots from columns, {py:func}`bt.wrap_tag <batcher.wrap_tag>` surrounds a field in `<tag>...</tag>` for a
structured prompt, and {py:func}`bt.truncate_to_token_budget <batcher.truncate_to_token_budget>` trims a column to fit the context window. They
are row-wise string builders, so the assembled prompt is an ordinary column you can inspect before any generation runs.

```python
import batcher as bt

rows = bt.from_pydict({"topic": ["comets"], "doc": ["a very long document..."]})
built = rows.select(
    prompt=bt.render_template(
        "Summarize {t} using {d}",
        t=bt.col("topic"),
        d=bt.wrap_tag(bt.truncate_to_token_budget("doc", budget=1000), "doc"),
    )
)
print(built.to_pydict()["prompt"][0][:24])
# Summarize comets using <
```

{py:func}`bt.tagged_fields <batcher.tagged_fields>` is the multi-field form of {py:obj}`bt.wrap_tag <batcher.wrap_tag>`: one delimited block per column, so
a value containing punctuation or newlines cannot be mistaken for the next section.
{py:func}`bt.join_context <batcher.join_context>` is the step between retrieval and generation, folding a list column of
retrieved passages into one block and dropping the empty entries a short retrieval leaves.

```python
rag = bt.from_pydict(
    {"q": ["Why is the sky blue?"], "hits": [["Rayleigh scattering.", "", "Shorter wavelengths."]]}
)
print(
    rag.select(
        prompt=bt.tagged_fields(question=bt.col("q"), context=bt.join_context(bt.col("hits")))
    ).to_pydict()["prompt"][0]
)
```

For a completions endpoint or a local engine that wants a rendered string rather than a message
list, {py:func}`bt.chatml_prompt <batcher.chatml_prompt>` renders a user message, with an optional system message, in the ChatML format, and {py:func}`bt.instruction_prompt <batcher.instruction_prompt>`
renders an instruction and optional context in the Alpaca layout, ending at the response header. Check which template your model was trained on: a mismatch
degrades quality quietly rather than raising.

## Staying inside the context window

Overrunning a context window rarely raises. The serving stack truncates the prompt, or leaves
so few tokens that the answer stops mid-sentence, and the run finishes looking successful. You
find out from the outputs.

{py:func}`bt.prompt_token_estimate <batcher.prompt_token_estimate>` prices an assembled prompt from its parts before the concatenation
exists as a column, which is what you want to route long rows to a larger-window model or to
sort a batch by length so a continuous-batching engine packs it well. {py:func}`bt.fits_context <batcher.fits_context>` is the
filter, and its `reserve_output` is the part a bare length check misses: a prompt that fills the
window exactly cannot be answered at all.

```python
docs = bt.from_pydict({"sys": ["Be brief."], "body": ["a" * 4000]})
print(
    docs.select(
        tokens=bt.prompt_token_estimate(bt.col("sys"), bt.col("body")),
        ok=bt.fits_context("body", window=1000, reserve_output=256),
    ).to_pydict()
)
```

When a row does not fit, {py:obj}`bt.truncate_to_token_budget <batcher.truncate_to_token_budget>` cuts the tail and {py:func}`bt.truncate_middle <batcher.truncate_middle>`
keeps both ends, replacing the middle with a marker. Prefer the middle cut for a contract, a
transcript, or a log, where the last paragraph is often the one holding the answer.

```python
long_doc = bt.from_pydict({"body": ["START " + "x" * 200 + " END"]})
trimmed = long_doc.select(t=bt.truncate_middle("body", budget=8)).to_pydict()["t"][0]
print(trimmed.startswith("START"), trimmed.endswith("END"))
# True True
```

A row that still overflows reaches the engine, and {py:func}`vllm_engine <batcher.ml.vllm_engine>` applies its `truncation` policy with the worker's own tokenizer. `truncation="head"`, the default, keeps the first tokens and warns with the number of rows it cut. `"tail"` keeps the last tokens, for a long document followed by the question. `"error"` cuts nothing and raises `DataQualityError` naming how many prompts didn't fit, so no input is ever shortened without a visible policy. When no tokenizer is reachable the engine measures nothing, so neither the cut nor the `"error"` check happens. With `max_model_len="auto"`, a row too long for the window sized from the first batch but within the model's own isn't cut: the engine is rebuilt once at the model's own window, which reloads the model, and the policy applies only past that.

```python
# docs: skip
from batcher.ml import vllm_engine

engine = vllm_engine("meta-llama/Llama-3-8B-Instruct", chat=True, truncation="error")
```

## Rows with no prompt

A null in `prompt_column` renders as empty text and is sent to the engine like any other row.
That costs a decode slot on a GPU engine, and a billed request on a hosted one. Worse, the
answer that comes back is indistinguishable from a real one, because an engine given an empty
prompt still generates something.

Pass `skip_null_prompts=True` to leave those rows out of the request and give them a null
output instead:

```python
import batcher as bt


def echo():
    return lambda prompts: [p.upper() for p in prompts]


rows = bt.from_pydict({"prompt": ["summarize this", None]})
kept = rows.ml.generate(echo, prompt_column="prompt", skip_null_prompts=True)
print(kept.to_pydict()["response"])
# ['SUMMARIZE THIS', None]
```

Every appended column follows, so the token counts, the finish reason, and the
log-probabilities are null on that row too and a cost report sums only what was generated.

It is off by default, so an existing pipeline's output doesn't change. It applies to the prompt
column itself. With a `template` the prompt is built from other columns, so a null
*field* renders as empty text and the row is still sent: the row does have a prompt. Filtering
is always available and needs no flag:

```python
# docs: skip
answered = ds.filter(bt.col("question").is_not_null()).ml.generate(engine, prompt_column="question")
```

## Reading a conversation column

A chat log, a fine-tuning set, and an agent trace all arrive the same way: a list of
`{role, content}` structs per row. Every question you want to ask of that column looks like a
per-row loop. None of it is. A list of structs is a columnar value, and the
{py:class}`.list <batcher.plan.expr_ir.namespaces.collections._ListNamespace>` higher-order functions reach inside it.

{py:func}`bt.conversation_turns <batcher.conversation_turns>` counts messages, optionally for one role. Counting the assistant's
turns is the more useful form: a log full of user messages with no answers is a collection
failure, not a short conversation, and length alone cannot tell them apart.

{py:func}`bt.ends_with_role <batcher.ends_with_role>` is the completeness check for a fine-tuning corpus. A conversation
ending on a user turn was cut off, either because the export stopped mid-exchange or because the
reply failed and was never written, and training on it teaches the model to stop where an answer
should start. Those rows look identical to complete ones by every other measure.

```python
chats = bt.from_pydict(
    {
        "msgs": [
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
            [{"role": "user", "content": "hi"}],
        ]
    }
)
print(
    chats.select(
        turns=bt.conversation_turns("msgs"),
        replies=bt.conversation_turns("msgs", "assistant"),
        complete=bt.ends_with_role("msgs"),
    ).to_pydict()
)
# {'turns': [2, 1], 'replies': [1, 0], 'complete': [True, False]}
```

{py:func}`bt.last_message <batcher.last_message>` pulls one turn out. Without a role it is how the conversation ended. With
`"user"` it is the request the final answer responded to, and with `"assistant"` the answer
itself, which together are the pair every generation metric on
{doc}`/ml/retrieval/llm-evaluation` wants. A conversation with no message of that role yields
null rather than an empty string, so those rows stay countable instead of scoring as empty
answers.

{py:func}`bt.render_messages <batcher.render_messages>` flattens the whole exchange to text, one message per line prefixed by its
role, for a spot check or a lexical metric over the conversation rather than its last turn.

```python
print(chats.select(text=bt.render_messages("msgs")).to_pydict()["text"][0])
# user: hi
# assistant: hello
```

The `role` and `content` field names are parameters, because the convention is not universal
and renaming a struct field to fit a hard-coded assumption is a materialization nobody should
have to pay for.

## See also

- {doc}`calling`: the generation call these prompts feed.
- {doc}`engines`: which engine applies a chat template, and how the context window is sized.
- {doc}`/ml/retrieval/rag`: retrieval that produces the context {py:obj}`bt.join_context <batcher.join_context>` folds in.
- {doc}`/ml/retrieval/llm-evaluation`: the metrics the request and answer pairs feed.
- {doc}`/ml/preparing/tokenization`: exact token counts when the estimate isn't enough.
