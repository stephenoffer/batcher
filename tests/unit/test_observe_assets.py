"""The dashboard's front end: its files fit together, and its logic does what the page says.

The UI ships as plain files with no bundler, type checker or browser test runner, so nothing
else would notice a renamed export or a formatter that rounds a real measurement to zero. The
static half reads the shipped text; the rest executes the shipped modules (`dashboard_js.py`).
"""

from __future__ import annotations

import json
import re

import pytest
from dashboard_js import ASSETS, SCRIPTS, Modules, exports, imports

from batcher.observe.catalog import names
from batcher.observe.catalog.findings import RULES
from batcher.observe.server.routes import ROUTES
from batcher.plan.ir_tags import Op

pytestmark = pytest.mark.unit

HTML = (ASSETS / "index.html").read_text()
CSS = (ASSETS / "app.css").read_text()
SOURCE = {p.relative_to(ASSETS).as_posix(): p.read_text() for p in SCRIPTS}


# --- the files fit together ---------------------------------------------------------------------


def test_the_walk_found_the_scripts():
    assert {"js/app.js", "js/core/format.js", "js/plan/graph.js"} <= set(SOURCE)


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_every_import_names_a_file_that_exports_it(path):
    text = path.read_text()
    assert text.count("\nimport ") + text.startswith("import ") == len(imports(path)), (
        "an import is written in a way this check cannot read"
    )
    for what, where in imports(path):
        assert where.is_file(), f"{path.name} imports a missing file, {where.name}"
        if what.startswith("{"):
            wanted = {w.split(" as ")[0].strip() for w in what.strip("{} ").split(",")}
            assert wanted <= exports(where), f"{path.name}: {wanted - exports(where)}"


def test_every_script_is_reached_from_the_page():
    entry = (ASSETS / "js" / "app.js").resolve()
    seen, todo = set(), [entry]
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo += [where for _, where in imports(path)]
    assert seen == set(SCRIPTS)
    assert 'src="js/app.js"' in HTML


def test_every_other_asset_is_used_by_the_page():
    images = [p.relative_to(ASSETS).as_posix() for p in (ASSETS / "brand").iterdir()]
    assert images
    for name in [*images, "app.css"]:
        assert f'="{name}"' in HTML, f"{name} ships in the wheel and nothing shows it"


def test_every_page_in_the_menu_exists_and_can_be_opened():
    linked = set(re.findall(r'data-nav="(\w+)"', HTML))
    pages = {p.stem for p in SCRIPTS if p.parent.name == "pages"}
    assert linked
    assert linked <= pages
    for page in pages:
        assert {"wants", "mount", "draw"} <= exports(ASSETS / "js" / "pages" / f"{page}.js")


def test_every_address_the_page_fetches_is_served():
    used = {
        m.rstrip("/") for text in SOURCE.values() for m in re.findall(r"['\"`](/api/[a-z/]+)", text)
    }
    assert "/api/runs" in used
    assert used <= set(ROUTES) | {"/api/query", "/api/pipeline/meta", "/api/run/cancel"}


def test_ids_in_the_shell_are_unique():
    ids = re.findall(r'\bid="([^"]+)"', HTML)
    assert ids
    assert len(ids) == len(set(ids))


def test_nothing_is_loaded_from_another_host():
    for name, text in {**SOURCE, "index.html": HTML, "app.css": CSS}.items():
        outside = re.findall(r"https?://(?!www\.w3\.org/2000/svg)[^\s'\"`]+", text)
        assert not outside, f"{name} refers to {outside}"


def test_the_shell_works_under_its_own_script_policy():
    """`script-src 'self'` blocks inline scripts and handlers, so one would silently not run."""
    for name, text in {**SOURCE, "index.html": HTML}.items():
        assert not re.search(r"<script(?![^>]*\bsrc=)", text), name
        assert not re.search(r"\son(click|load|input|change|error)=[\"']", text), name


# --- style ----------------------------------------------------------------------------------------


def test_both_themes_define_the_same_colors_and_nothing_else_does():
    light = set(re.findall(r"(--\w+):", CSS.split("\n")[0]))
    dark = set(re.findall(r"(--\w+):", CSS.split("\n")[1]))
    assert light
    assert light == dark
    used = set(re.findall(r"var\((--\w+)\)", CSS + "".join(SOURCE.values())))
    assert used <= light, f"undefined: {used - light}"


def test_scripts_take_their_colors_from_the_theme():
    for name, text in SOURCE.items():
        bare = re.findall(r"(?<![&\w])#[0-9a-fA-F]{6}\b|\brgba?\(", text)
        assert not bare, f"{name} hard-codes {bare}"


def test_movement_stops_for_a_reader_who_asked_for_less_of_it():
    """The stylesheet switches its own off, and scripts can only move things through one file."""
    calm = CSS.split("@media(prefers-reduced-motion:reduce)")
    assert "@keyframes" in calm[0]
    assert "animation:none!important" in calm[1]
    assert "transition:none!important" in calm[1]
    moving = {n for n, t in SOURCE.items() if re.search(r"requestAnimationFrame|\.animate\(", t)}
    assert moving == {"js/look/motion.js"}


def test_every_animation_named_in_the_stylesheet_exists():
    named = set(re.findall(r"animation:(?!none)(\w+)", CSS))
    assert "along" in named
    assert named == set(re.findall(r"@keyframes (\w+)", CSS))


def test_the_hidden_attribute_always_hides():
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important", CSS)


# --- text ----------------------------------------------------------------------------------------


def test_nothing_debugging_is_shipped():
    for name, text in SOURCE.items():
        assert not re.search(r"console\.(log|debug)|debugger|TODO|FIXME", text), name


def test_every_step_a_plan_can_hold_is_named_and_explained():
    """A step the page cannot explain is a dead end exactly when a newcomer selects it."""
    js = Modules("core/steps.js", "core/words.js")
    tags = {v for k, v in vars(Op).items() if k.isupper()} | {"map_batches"}
    assert "hash_join" in tags
    assert tags <= set(js("Object.keys(steps.STEPS)"))
    for tag in sorted(tags | {"MapBatches", "HashJoin", "top_n"}):
        assert js(f"words.kind({tag!r})") == names.step_words(tag), tag


def test_the_help_page_gives_every_term_a_definition():
    terms = Modules("core/words.js")("words.TERMS")
    assert {"Pipeline", "Run", "Step"} <= {t for t, _ in terms}
    assert all(len(text) > 30 for _, text in terms)


def test_every_warning_a_view_filters_by_is_one_that_can_be_raised():
    used = set(re.findall(r"warning:([\w-]+)", "".join(SOURCE.values())))
    assert "slower" in used
    assert used <= set(RULES) | {"none", "any", "info", "warning", "critical"}


# --- logic --------------------------------------------------------------------------------------


def test_text_from_a_query_cannot_become_markup():
    js = Modules("core/format.js", "core/logs.js", "core/words.js", "core/search.js")
    bad = '<img src=x onerror="alert(1)">'
    quoted = json.dumps(bad)
    assert "<" not in js(f"format.esc({quoted})")
    line = json.dumps(
        {"level": "INFO", "logger": bad, "message": bad, "wall": 1, "fields": {"a": bad}}
    )
    read = json.dumps({"terms": [{"raw": bad, "label": bad}], "errors": [bad]})
    assert "<img" not in js(f"logs.logRows([{line}], true)")
    assert "<img" not in js(f"words.status({quoted})")
    assert "<img" not in js(f"search.chips({read})")


def test_a_plan_with_markup_in_it_renders_as_text():
    js = Modules("plan/steps.js")
    op = {"op_id": 1, "kind": "<b>x</b>", "detail": "<img src=x>", "algorithm": "<i>"}
    op = json.dumps({**op, "measured": True, "rows_in": 1, "rows_out": 1, "elapsed_ms": 1})
    html = js(f"steps.stepPanel({op}, {{cpu: 1, sources: []}})")
    assert "Algorithm" in html
    assert not re.search(r"<(img|i>|b>x)", html)


def test_addresses_survive_a_round_trip():
    js = Modules("core/ui.js")
    link = "ui.href('run', 'a/b %', {tab: 'plan', q: 'label:\"x y\"', step: 0, none: ''})"
    got = js(f"ui.route({link})")
    assert got == {
        "page": "run",
        "id": "a/b %",
        "params": {"tab": "plan", "q": 'label:"x y"', "step": "0"},
    }
    assert js("ui.route('')")["page"] == "home"
    assert js("ui.route('#/run/%E0%A4%A').id") == "%E0%A4%A"  # a mangled link still opens


def test_exported_text_cannot_run_as_a_spreadsheet_formula():
    js = Modules("core/table.js")
    rows = "[{a: '=HYPERLINK(1)', b: -5}, {a: 'x,\"y\"', b: null}]"
    columns = "[{id: 'a', label: 'A'}, {id: 'b', label: 'B', unit: 'ms'}]"
    assert js(f"table.toCSV({rows}, {columns})") == 'A,B (ms)\r\n\'=HYPERLINK(1),-5\r\n"x,""y""",'


def test_a_header_sorts_the_useful_way_first_and_then_reverses():
    js = Modules("core/table.js")
    assert js("table.nextSort('-last', 'median', '1')") == "-median"
    assert js("table.nextSort('-median', 'median', '1')") == "median"
    assert js("table.nextSort('-median', 'name', '')") == "name"


def test_the_page_number_becomes_an_offset():
    js = Modules("core/table.js")
    assert js("table.listQuery({q: 'a b', page: '3'})") == "q=a%20b&offset=200&limit=100"
    assert js("table.listQuery({page: 'x'})") == "limit=100"


def test_the_search_box_suggests_fields_then_their_values():
    js = Modules("core/search.js")
    fields = json.dumps(
        [
            {"name": "status", "label": "Status", "values": ["failed", "done"], "hint": ""},
            {"name": "duration", "label": "Duration", "values": [], "hint": ">1s"},
        ]
    )
    assert js(f"search.suggest('st', {fields})") == [["status:", "Status"]]
    assert js(f"search.suggest('-status:f', {fields})") == [["status:failed", ""]]
    assert js(f"search.suggest('duration:', {fields})") == [["duration:>1s", "for example"]]
    assert js(f"search.suggest('nope:', {fields})") == []
    assert js("search.removeTerm('a status:failed b', 'status:failed')") == "a b"


def test_layout_follows_the_data_from_sources_to_result_without_overlap():
    js = Modules("plan/layout.js")
    edges = [(1, 0), (2, 1), (3, 1), (4, 2), (4, 3)]
    graph = json.dumps(
        {
            "nodes": [{"op_id": i} for i in range(5)],
            "edges": [{"from": a, "to": b} for a, b in edges],
        }
    )
    plan = js(f"layout.layout({graph})")
    at = {n["id"]: (n["x"], n["y"]) for n in plan["nodes"]}
    assert at[0][1] > at[1][1] > at[2][1] == at[3][1] > at[4][1]
    assert len(set(at.values())) == 5
    sideways = {n["id"]: n["x"] for n in js(f"layout.layout({graph}, {{across: true}})")["nodes"]}
    assert sideways[4] < sideways[2] == sideways[3] < sideways[1] < sideways[0]
    folded = js(f"layout.layout({graph}, {{collapsed: new Set([1])}})")
    assert {n["id"] for n in folded["nodes"]} == {0, 1}
    # The walkthrough reads every input before the step that needs it.
    order = js(f"layout.flow(layout.layout({graph}).nodes)")
    assert sorted(order) == list(range(5))
    assert all(order.index(a) < order.index(b) for a, b in edges)


def test_tracing_a_step_marks_what_it_depends_on_and_what_depends_on_it():
    js = Modules("plan/layout.js")
    edges = "[{from: 1, to: 0}, {from: 2, to: 1}, {from: 3, to: 1}, {from: 4, to: 2}]"
    assert sorted(js(f"[...layout.lineage({edges}, 2)]")) == [0, 1, 2, 4]
    assert sorted(js(f"[...layout.lineage({edges}, 1)]")) == [0, 1, 2, 3, 4]
    assert js("[...layout.lineage([], 7)]") == [7]


def test_one_page_is_never_handed_the_rows_of_another():
    """Runs and Pipelines both call their data `list`, and their rows have different fields."""
    js = Modules("core/api.js")
    assert js("api.alike('/api/runs?q=a', '/api/runs?q=b')")
    assert js("api.alike('/api/query/1', '/api/query/2')")
    assert not js("api.alike('/api/runs?q=a', '/api/catalog?q=a')")


def test_every_icon_is_drawn_and_every_step_has_one():
    js = Modules("look/icons.js", "core/steps.js")
    drawn = set(js("icons.ICONS"))
    assert set(re.findall(r"icon\('(\w+)'", "".join(SOURCE.values()))) <= drawn
    assert set(re.findall(r'data-nav="(\w+)"', HTML)) <= drawn
    for tag in js("Object.keys(steps.STEPS)"):
        assert js(f"icons.look({tag!r}).name") in drawn - {"dots"}, tag


def test_steps_pair_by_what_they_do_even_when_repeated():
    js = Modules("pages/compare.js")
    a = "[{kind: 'scan', detail: 'a', op_id: 1}, {kind: 'scan', detail: 'a', op_id: 2}]"
    b = "[{kind: 'scan', detail: 'a', op_id: 9}, {kind: 'sort', detail: 'k', op_id: 8}]"
    pairs = js(f"compare.pairSteps({a}, {b}).map(p => p.map(o => o && o.op_id))")
    assert pairs == [[1, 9], [2, None], [None, 8]]


def test_a_step_reads_the_table_by_name_when_it_is_known():
    js = Modules("core/words.js")
    assert (
        js("words.detail({detail: 'source 1 · x'}, ['', 's3://b/orders.parquet'])")
        == "orders.parquet, x"
    )
    assert js("words.detail({detail: 'source 0'}, [''])") == "input 1"


def test_a_missed_estimate_is_judged_the_same_way_on_both_sides():
    from batcher.observe.catalog.findings import estimate_miss

    js = Modules("core/words.js")
    for op in (
        {"measured": True, "est_rows": 10, "rows_out": 1000},
        {"measured": True, "est_rows": 1000, "rows_out": 0},
        {"measured": True, "est_rows": None, "rows_out": 5},
        {"measured": False, "est_rows": 1, "rows_out": 5},
    ):
        assert js(f"words.miss({json.dumps(op)})") == pytest.approx(estimate_miss(op))
