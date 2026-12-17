# Copyright Axelera AI, 2026
"""inference.py --multi-res-layout: a click selects a primary stream, and a click on a
secondary stream swaps the two, as on the OpenGL renderer, where the renderer takes input."""

from types import SimpleNamespace

import pytest

from axelera.app import display
import inference


class _Outline:
    def __init__(self, stream_id):
        self.stream_id = stream_id
        self.shown = True

    def hide(self):
        self.shown = False

    def show(self):
        self.shown = True


class _Window:
    """A window whose panes are columns 100 pixels wide, stream 0 leftmost, and a gap."""

    def __init__(self, streams):
        self.streams = list(streams)
        self.swaps = []
        self.outlines = []

    def locate(self, xy):
        column = int(xy[0] // 100)
        if column >= len(self.streams):
            return None
        return SimpleNamespace(stream_id=self.streams[column], xy=(xy[0] % 100, xy[1]))

    def swap_panes(self, a, b):
        self.swaps.append((a, b))
        i, j = self.streams.index(a), self.streams.index(b)
        self.streams[i], self.streams[j] = b, a

    def rectangle(self, position, bottom_right, *, color, stream_id):
        assert (position, bottom_right, color) == ('0%, 0%', '100%, 100%', (255, 200, 0, 255))
        outline = _Outline(stream_id)
        self.outlines.append(outline)
        return outline

    def shown(self):
        return [o.stream_id for o in self.outlines if o.shown]


def _args(multi_res_layout):
    return SimpleNamespace(multi_res_layout=multi_res_layout, window_size=(640, 480))


@pytest.mark.skipif(not display.HAVE_RUNTIME2, reason='axelera.runtime2 is not installed')
def test_the_window_has_a_layout_only_when_asked_for_and_the_renderer_takes_one():
    stream = SimpleNamespace(sources={2: 'c', 0: 'a', 1: 'b'})
    layout = inference.multi_res_layout(_args(True), stream, {'layout'})
    assert isinstance(layout, display.Layout)
    assert sorted(layout.panes) == [0, 1, 2]
    assert inference.multi_res_layout(_args(False), stream, {'layout'}) is None
    assert inference.multi_res_layout(_args(True), stream, set()) is None


def test_panes_swap_only_where_the_renderer_takes_input_and_there_are_secondaries():
    stream = SimpleNamespace(sources={2: 'c', 0: 'a', 1: 'b'})
    wnd = _Window([0, 1, 2])
    swap = inference.multi_res_panes(_args(True), stream, {'layout', 'input'}, wnd)
    assert isinstance(swap, inference.PaneSwap) and swap._primaries == [0, 1]
    assert inference.multi_res_panes(_args(True), stream, {'layout'}, wnd) is None
    assert inference.multi_res_panes(_args(False), stream, {'layout', 'input'}, wnd) is None
    two = SimpleNamespace(sources={0: 'a', 1: 'b'})
    assert inference.multi_res_panes(_args(True), two, {'layout', 'input'}, wnd) is None


def test_a_renderer_without_layouts_lays_the_panes_out_with_its_option():
    wnd = SimpleNamespace(options=lambda *a, **kw: wnd.calls.append((a, kw)), calls=[])
    swap = inference.multi_res_panes(_args(True), SimpleNamespace(sources={}), set(), wnd)
    assert swap is None and wnd.calls == [((-1,), {'multi_res_layout': True})]


def _click(swap, x, button='left', kind='pointer_down'):
    swap.take([SimpleNamespace(kind=kind, button=button, x=float(x), y=10.0)])


def test_a_click_on_a_primary_selects_it_and_another_click_deselects_it():
    wnd = _Window([0, 1, 2, 3])
    swap = inference.PaneSwap(wnd, [0, 1])
    _click(swap, 50)
    assert wnd.shown() == [0]
    _click(swap, 150)
    assert wnd.shown() == [1], 'the other primary is selected instead'
    _click(swap, 150)
    assert wnd.shown() == []
    _click(swap, 150)
    assert wnd.shown() == [1] and len(wnd.outlines) == 2, "each stream's outline is kept"
    assert wnd.swaps == []


def test_a_click_on_a_secondary_with_a_primary_selected_swaps_them():
    wnd = _Window([0, 1, 2, 3])
    swap = inference.PaneSwap(wnd, [0, 1])
    _click(swap, 350)
    assert wnd.swaps == [] and wnd.shown() == [], 'nothing selected to swap with'
    _click(swap, 50)
    _click(swap, 350)
    assert wnd.swaps == [(3, 0)] and wnd.shown() == []
    _click(swap, 50)
    assert wnd.shown() == [3], 'stream 3 is a primary now'
    _click(swap, 350)
    assert wnd.swaps == [(3, 0), (0, 3)]


def test_a_click_elsewhere_deselects_and_other_events_do_nothing():
    wnd = _Window([0, 1, 2])
    swap = inference.PaneSwap(wnd, [0, 1])
    _click(swap, 50)
    _click(swap, 50, button='right')
    _click(swap, 50, kind='pointer_up')
    assert wnd.shown() == [0]
    _click(swap, 950)
    assert wnd.shown() == [] and wnd.swaps == []


def test_run_acts_on_each_batch_of_events_until_the_window_closes():
    wnd = _Window([0, 1, 2])
    press = SimpleNamespace(kind='pointer_down', button='left', x=50.0, y=10.0)
    batches = [[press], [SimpleNamespace(kind='close', button=None, x=0.0, y=0.0)], []]
    wnd.events = lambda timeout: batches.pop(0)
    inference.PaneSwap(wnd, [0, 1]).run()
    assert wnd.shown() == [0] and batches == []
