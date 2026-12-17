# Copyright Axelera AI, 2026
"""inference.py holds its window on a single image until the user closes it, and lets a
video's window close when the video ends."""

from types import SimpleNamespace

import pytest

import inference


class _Stream:
    """Answers is_single_image() as InferenceStream does: from the pipelines still running,
    which an ended pipeline leaves."""

    def __init__(self, frames, single_image, interrupted=False, source_error=False):
        self._frames = frames
        self._source_error = source_error
        self._running_single_image = single_image
        self.is_interrupted = interrupted
        self.sources = {0: 'input'}

    def is_single_image(self):
        return self._running_single_image

    def with_events(self):
        if self._source_error:
            yield SimpleNamespace(result=None)  # the only source failed before its frame
        for i in range(self._frames):
            result = SimpleNamespace(image=f'frame{i}', meta=None, stream_id=0)
            yield SimpleNamespace(result=result)
        self._running_single_image = False


class _Window:
    def __init__(self, is_closed=False):
        self.is_closed = is_closed
        self.shown = []
        self.waited = False

    def options(self, stream_id, **options):
        pass

    def image(self, *args, **kwargs):
        return None

    def show(self, image, meta, stream_id):
        self.shown.append(image)

    def wait_for_close(self):
        self.waited = True


def _args(display):
    return SimpleNamespace(
        multi_res_layout=False,
        show_tiles=False,
        speedometer_smoothing=True,
        save_tracers=None,
        display=display,
    )


@pytest.mark.parametrize(
    'frames, single_image, display, waits',
    [
        (1, True, 'auto', True),  # a still image is held until the window is closed
        (300, False, 'auto', False),  # a finished video closes on its own
        (1, True, False, False),  # --no-display has no window to hold
    ],
)
def test_a_single_image_holds_the_window(frames, single_image, display, waits):
    wnd = _Window()
    stream = _Stream(frames, single_image)
    inference.inference_loop(_args(display), None, stream, None, wnd, tracers=[])
    assert len(wnd.shown) == frames
    assert wnd.waited is waits


def test_a_single_image_is_not_held_after_ctrl_c_or_once_its_window_has_closed():
    interrupted = _Stream(1, True, interrupted=True)  # Ctrl-C while the frame is shown
    wnd = _Window()
    inference.inference_loop(_args('auto'), None, interrupted, None, wnd, tracers=[])
    assert not wnd.waited
    wnd = _Window(is_closed=True)
    inference.inference_loop(_args('auto'), None, _Stream(1, True), None, wnd, tracers=[])
    assert not wnd.waited


def test_a_still_image_whose_source_failed_leaves_no_empty_window_up():
    wnd = _Window()
    failed = _Stream(0, True, source_error=True)
    inference.inference_loop(_args('auto'), None, failed, None, wnd, tracers=[])
    assert wnd.shown == []
    assert not wnd.waited
