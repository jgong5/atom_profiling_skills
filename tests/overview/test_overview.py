import json
import os
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import pytest

import overview
from atomprof import findings_block

# What a page may hold so that it loads nothing.
SVG_CHILDREN = {"rect", "line", "polyline", "circle", "text", "title"}
SVG_ATTRS = {"class", "x", "y", "width", "height", "x1", "y1", "x2", "y2", "points", "cx", "cy", "r"}
STYLE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \t\n#.,:;{}%-_>*[]=")


class Page(HTMLParser):
    """Elements, `data-t` texts, sections, SVG children and `<style>` text of a page."""

    def __init__(self, out):
        super().__init__()
        self.elements, self.texts, self.svgs, self.style = [], [], [], ""
        self._t = self._svg = self._in_style = None
        self.feed((out / "overview.html").read_text())

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.elements.append((tag, a))
        if self._svg is not None:
            self._svg.append((tag, a))
        if tag == "svg":
            self._svg = []
            self.svgs.append(self._svg)
        if "data-t" in a:
            self._t = [a["data-t"], ""]
        self._in_style = tag == "style"

    def handle_endtag(self, tag):
        if tag == "svg":
            self._svg = None
        if self._t:
            self.texts.append(tuple(self._t))
            self._t = None
        self._in_style = False

    def handle_data(self, data):
        if self._t:
            self._t[1] += data
        if self._in_style:
            self.style += data

    def attr(self, tag, name):
        return [a[name] for t, a in self.elements if t == tag and name in a]

    def result(self):
        return [a["data-result"] for _, a in self.elements if a.get("id") == "same-analysis"]


def generate(out, dirs, lang="en"):
    assert overview.main(["--lang", lang, "--out", str(out), *map(str, dirs)]) == 0
    return Page(out)


def pick(runs, *names):
    """Run dirs by name: l1, l2a, l2b, l3."""
    named = {"l1": runs["l1"][0], "l2a": runs["l2"][0], "l2b": runs["l2"][1], "l3": runs["l3"][0]}
    return [named[n] for n in names]


def rewrite(run, edit):
    block = findings_block(run)
    edit(block)
    (run / "findings.md").write_text(f"# findings\n\n```json\n{json.dumps(block)}\n```\n")


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_page_in_each_language_covers_every_run(overview_runs, tmp_path, lang):
    out = tmp_path / "overview-x"
    page = generate(out, pick(overview_runs, "l3", "l2b", "l1", "l2a"), lang)
    rels = ["../atomprof_runs/l1-a", "../atomprof_runs/l2-a", "../atomprof_runs/l2-b",
            "../atomprof_runs/l3-a"]
    assert json.loads((out / "inputs.json").read_text()) == {"lang": lang, "runs": rels}
    assert page.attr("html", "lang") == [lang]
    assert page.texts and all(text == overview.STRINGS[key][lang] for key, text in page.texts)
    assert {"title", "not_recorded", "status_unchecked", "result_partial"} <= {k for k, _ in page.texts}
    sections = [(a["data-run"], a["data-layer"]) for t, a in page.elements if t == "section"
                and "data-run" in a]
    assert sections == list(zip(rels, ["l1", "l2", "l2", "l3"]))


def test_page_loads_nothing_and_links_relative(overview_runs, tmp_path):
    out = tmp_path / "o"
    page = generate(out, pick(overview_runs, "l1", "l2a", "l3"))
    assert page.svgs and all(tag in SVG_CHILDREN and set(a) <= SVG_ATTRS
                             for svg in page.svgs for tag, a in svg)
    assert not [(t, k) for t, a in page.elements for k in a
                if k == "style" or k.startswith("on") or (k == "href" and t != "a")]
    assert "script" not in {t for t, _ in page.elements}
    assert page.style and set(page.style) <= STYLE_CHARS
    hrefs = page.attr("a", "href")
    assert hrefs and not [h for h in hrefs if h.startswith("/") or re.match(r"[A-Za-z][\w+.-]*:", h)]
    findings = [h for h in hrefs if h.endswith("findings.md")]
    # three runs, the L3 copy and the L2 it was compared with
    assert len(findings) == 5 and all((out / unquote(h)).is_file() for h in findings)


@pytest.mark.parametrize("names, result", [
    (("l1", "l2a", "l3"), "one"),
    (("l1", "l2a", "l2b", "l3"), "partial"),  # l2b holds no L1 baseline
    (("l1", "l3"), "one"),  # the L3 copy of l2a's findings holds the L1 baseline
    (("l2b", "l3"), "mismatch"),
    (("l1",), "none"),
])
def test_same_analysis(overview_runs, tmp_path, names, result):
    dirs = pick(overview_runs, *names)
    assert overview.same_analysis(dirs)[0] == result
    assert generate(tmp_path / "o", dirs).result() == [result]


def test_an_l2_of_another_l1_run_is_a_mismatch_with_both_values(overview_runs, tmp_path):
    l1, l2b = pick(overview_runs, "l1", "l2b")
    rewrite(l2b, lambda b: b["capture"].update(l1_baseline_forward_ms=20.9))
    page = generate(tmp_path / "o", [l1, l2b])
    assert page.result() == ["mismatch"]
    row = re.search(r"<tr><td>\.\./atomprof_runs/l2-b</td>.*?</tr>",
                    (tmp_path / "o" / "overview.html").read_text())[0]
    assert "<td>20.9</td>" in row and ": 20.903859027413233</td>" in row
    assert ("status_mismatch", "mismatch") in page.texts


def test_an_l3_without_the_l2_copy_is_not_checked(overview_runs, tmp_path):
    l1, l2a, l3 = pick(overview_runs, "l1", "l2a", "l3")
    (l3 / "inputs" / "l2_findings.md").unlink()
    for dirs in ([l1, l2a, l3], [l1, l3]):
        result, pairs = overview.same_analysis(dirs)
        assert result == "partial" and pairs[-1]["status"] == "unchecked"


def test_the_same_runs_in_two_orders_give_equal_bytes(overview_runs, tmp_path):
    dirs = pick(overview_runs, "l1", "l2a", "l2b", "l3")
    generate(tmp_path / "a", dirs)
    generate(tmp_path / "b", dirs[::-1])
    for name in ("overview.html", "inputs.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_each_time_series_chart_shades_every_anomaly(overview_runs, tmp_path):
    l1 = overview_runs["l1"][0]
    rewrite(l1, lambda b: b["anomalies"].append(dict(b["anomalies"][0], start_us=b["anomalies"][0]["end_us"],
                                                     end_us=b["anomalies"][0]["end_us"] + 5e6)))
    page = generate(tmp_path / "o", [l1])
    charts = [svg for svg in page.svgs if any(a.get("class") == "band" for _, a in svg)]
    # decode_itl, decode_batch_size and standalone_gpu_forward; api_ttft is not plotted
    assert [sum(a.get("class") == "band" for _, a in svg) for svg in charts] == [2, 2, 2]
    assert [sum(t == "polyline" for t, _ in svg) for svg in charts] == [1, 1, 2]


def test_blocks_lacking_optional_keys_still_render(overview_runs, tmp_path):
    l1, l2a, l3 = pick(overview_runs, "l1", "l2a", "l3")
    for run, block in ((l1, {"layer": "l1"}), (l2a, {"layer": "l2"}),
                       (l3, {"layer": "l3", "run": {"venue": "standalone"}})):
        (run / "findings.md").write_text(f"```json\n{json.dumps(block)}\n```\n")
    (l3 / "inputs" / "l2_findings.md").unlink()
    page = generate(tmp_path / "o", [l1, l2a, l3])
    assert page.result() == ["partial"]
    assert sum(k == "not_recorded" for k, _ in page.texts) > 20


def test_the_rank_table_shows_the_recorded_mean_step(overview_runs, tmp_path):
    generate(tmp_path / "o", pick(overview_runs, "l2a"))
    html = (tmp_path / "o" / "overview.html").read_text()
    # the rows' step_ms [19.0, 21.0] average to 20.0000; the block records 20.0003
    assert html.count("<td>20.0003</td>") == 2
    assert "<th>step_ms</th>" not in html


def test_a_standalone_l3_shows_its_phase_totals(overview_runs, tmp_path):
    l3 = overview_runs["l3"][0]
    summary = {"phases": {"load_sum": {"total_ns": 38520.0}, "normalize_store": {"total_ns": 745840.0}}}
    (l3 / "artifacts").mkdir()
    (l3 / "artifacts" / "ktrace_summary.json").write_text(json.dumps(summary))
    rewrite(l3, lambda b: (b["run"].update(venue="standalone"),
                           b["pipeline"].update(ktrace_summary="artifacts/ktrace_summary.json")))
    html = (tmp_path / "o" / "overview.html")
    generate(tmp_path / "o", [l3])
    assert "<title>normalize_store: 745840.0 ns</title>" in html.read_text()


def test_bad_runs_stop_the_generator_with_one_line_each(overview_runs, tmp_path, capsys):
    empty, l4, prose = (tmp_path / n for n in ("empty", "l4", "prose"))
    empty.mkdir()
    l4.mkdir()
    (l4 / "findings.md").write_text('```json\n{"layer": "l4"}\n```\n')
    prose.mkdir()
    (prose / "findings.md").write_text("no block\n")
    out = tmp_path / "o"
    assert overview.main(["--lang", "en", "--out", str(out), str(overview_runs["l1"][0]),
                          str(empty), str(l4), str(prose)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"{empty / 'findings.md'}: No such file or directory",
        f"{l4 / 'findings.md'}: layer: expected one of ['l1', 'l2', 'l3']",
        f"{prose / 'findings.md'}: no fenced json block"]
    assert not out.exists()


def test_a_sysprof_run_stops_the_generator(overview_runs, tmp_path, capsys):
    sp = tmp_path / "sysprof"
    sp.mkdir()
    (sp / "findings.md").write_text('```json\n{"layer": "sysprof"}\n```\n')
    out = tmp_path / "o"
    assert overview.main(["--lang", "en", "--out", str(out), str(overview_runs["l1"][0]), str(sp)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"{sp / 'findings.md'}: layer: expected one of ['l1', 'l2', 'l3']"]
    assert not out.exists()


def standalone(l3):
    """Make the L3 run standalone, its ktrace summary at artifacts/ktrace_summary.json."""
    summary = {"phases": {"load_sum": {"total_ns": 38520.0}, "normalize_store": {"total_ns": 745840.0}}}
    (l3 / "artifacts").mkdir()
    (l3 / "artifacts" / "ktrace_summary.json").write_text(json.dumps(summary))
    rewrite(l3, lambda b: (b["run"].update(venue="standalone"),
                           b["pipeline"].update(ktrace_summary="artifacts/ktrace_summary.json")))


def truncate(text):
    return text[:len(text) // 2]


@pytest.mark.parametrize("names, file, edit", [
    (("l1",), "inputs/report-data.json", truncate),
    (("l1",), "inputs/report-data.json", lambda text: "[]"),
    (("l3",), "artifacts/ktrace_summary.json", truncate),
    (("l3",), "artifacts/ktrace_summary.json", lambda text: "[]"),
    (("l1", "l3"), "inputs/l2_findings.md", lambda text: text[:text.rindex("```json")]),
])
def test_an_unreadable_side_input_stops_the_generator_naming_it(overview_runs, tmp_path, capsys,
                                                               names, file, edit):
    dirs = pick(overview_runs, *names)
    standalone(overview_runs["l3"][0])
    bad = dirs[-1] / file
    bad.write_text(edit(bad.read_text()))
    out = tmp_path / "o"
    assert overview.main(["--lang", "en", "--out", str(out), *map(str, dirs)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith(f"{bad}: ")
    assert not out.exists()


def test_a_missing_side_input_is_not_recorded(overview_runs, tmp_path):
    l1, l3 = pick(overview_runs, "l1", "l3")
    standalone(l3)
    for path in (l1 / "inputs" / "report-data.json", l3 / "artifacts" / "ktrace_summary.json"):
        path.unlink()
    generate(tmp_path / "o", [l1, l3])
    html = (tmp_path / "o" / "overview.html").read_text()
    for source in ("inputs/report-data.json", "pipeline.ktrace_summary"):
        assert f'<code>{source}</code></h3><span data-t="not_recorded">' in html


def ktrace(l3, venue):
    """Give the L3 run a two-rank panorama KTRACE block in `venue`, with its summary, traces and views."""
    (l3 / "artifacts" / "ktrace").mkdir(parents=True)
    summary = {"phases": {"load_sum": {"count": 4, "total_ns": 38520.0},
                          "normalize_store": {"count": 8, "total_ns": 745840.0}}}
    (l3 / "artifacts" / "ktrace" / "rank0_summary.json").write_text(json.dumps(summary))
    ranks = [{"rank": r, "pid": 100 + r, "ordinals": [3], "launches": 1, "waves": 4,
              "trace": f"artifacts/ktrace/rank{r}.pftrace.gz", "view": f"artifacts/ktrace/rank{r}_view.pftrace.gz"}
             for r in (0, 1)]
    for x in ranks:
        for key in ("trace", "view"):
            (l3 / x[key]).write_bytes(b"")
    phases = [{"name": "load_sum", "class": "memory", "source": "kernels/rmsnorm.py:load_sum", "payload": "row"},
              {"name": "normalize_store", "class": "compute", "source": "kernels/rmsnorm.py:store",
               "payload": "row"}]
    direction = {"text": "vectorize the store", "confidence": "medium", "location": "kernels/rmsnorm.py:store",
                 "change": "dwordx4 stores", "status": "proposed"}
    rewrite(l3, lambda b: (
        b["run"].update(venue=venue, perturbation={"traced_ratio": 1.37, "build_switch_ratio": 1.01}),
        b["pipeline"].update(ktrace={"mode": "panorama", "phases": phases, "ranks": ranks},
                             ktrace_summary="artifacts/ktrace/rank0_summary.json"),
        b.update(directions=[direction])))


@pytest.mark.parametrize("venue", ["in_situ", "standalone"])
def test_a_ktrace_l3_has_the_ktrace_part_with_every_rank_link(overview_runs, tmp_path, venue):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import accept

    l3 = overview_runs["l3"][0]
    ktrace(l3, venue)
    out = tmp_path / "o"
    generate(out, [l3])
    assert accept.check_overview(out) == []
    html = (out / "overview.html").read_text()
    part = re.findall(r'<details open class="ktrace">.*?</details>', html)
    assert len(part) == 1
    part = part[0]
    # mean per-wave time: 745840 ns over 8 waves, labelled with the phase's class
    assert "<title>normalize_store (compute): 93230.0 ns</title>" in part
    assert "<title>normalize_store: 745840.0 ns</title>" in part
    assert "<td>kernels/rmsnorm.py:store</td>" in part and "<td>1.37</td>" in part
    assert "<td>dwordx4 stores</td>" in part and "<td>proposed</td>" in part
    links = [unquote(h) for h in re.findall(r'href="([^"]*)"', part)]
    assert links == [f"../atomprof_runs/l3-a/artifacts/ktrace/rank{r}{s}.pftrace.gz"
                     for r in (0, 1) for s in ("", "_view")]
    assert all((out / h).is_file() for h in links)
    # perturbation and directions show once, inside the part
    assert html.count('data-t="perturbation"') == 1 and 'data-t="directions"' not in html


def test_an_l3_without_ktrace_has_no_ktrace_part(overview_runs, tmp_path):
    generate(tmp_path / "o", pick(overview_runs, "l3"))
    html = (tmp_path / "o" / "overview.html").read_text()
    assert 'class="ktrace"' not in html
    assert html.count('data-t="perturbation"') == html.count('data-t="directions"') == 1


def test_import_loads_no_atom_module():
    code = ("import sys; import overview; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('atom', 'aiperf_to_chrome_trace')))")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONPATH": str(Path(overview.__file__).parent)})
    assert proc.stdout == "[]\n"
