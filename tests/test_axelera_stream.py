# Copyright Axelera AI, 2023
import gc
import queue
import signal
import threading
import time
import weakref
from unittest.mock import Mock, patch

import numpy as np
import pytest

from axelera.app import config, stream
from axelera.app.pipe import FrameEvent, FrameResult, PipeManager


@pytest.fixture
def mock_pipe_mgr():
    mock_pipe_mgr = Mock(spec=PipeManager)
    mock_pipe_mgr.hardware_caps = Mock()
    mock_pipe_mgr.number_of_frames = 100
    mock_pipe_mgr.is_single_image.return_value = False
    mock_pipe_mgr.evaluator = None
    mock_pipe_mgr.eval_mode = False
    mock_pipe_mgr.sources = {0: 'rtsp://localhost:8554/test'}
    return mock_pipe_mgr


MOCK_EVENT = FrameEvent.from_result(FrameResult(None, [], {'some': 'results'}))
# A wait that has not ended by then has hung; this suite has no pytest-timeout cap.
_HANG = 600


def _create_inference_stream(mock_pipe_mgr, **kwargs):
    with patch.object(stream, '_create_manager', return_value=mock_pipe_mgr):
        return stream.create_inference_stream(
            network='wibble',
            sources=[config.Source('rtsp://wobble')],
            **kwargs,
        )


@pytest.fixture
def inference_stream(mock_pipe_mgr):
    return _create_inference_stream(mock_pipe_mgr)


def test_inference_stream_initialization(mock_pipe_mgr):
    s = _create_inference_stream(mock_pipe_mgr)
    assert s.timeout == 5
    assert s.manager is mock_pipe_mgr
    mock_pipe_mgr.setup_callback.assert_called_once()


# Test cases start here
@pytest.mark.parametrize(
    'stream_frames, requested_frames, exp_len',
    [
        (0, 10, 10),
        (10, 10, 10),
        (20, 10, 10),
        (0, 0, 0),
        (10, 0, 10),
    ],
)
def test_inference_stream_len(mock_pipe_mgr, stream_frames, requested_frames, exp_len):
    mock_pipe_mgr.number_of_frames = stream_frames
    s = _create_inference_stream(mock_pipe_mgr, frames=requested_frames)
    assert len(s) == exp_len


def test_inference_stream_one_result(inference_stream, mock_pipe_mgr):
    inference_stream._feed_result(mock_pipe_mgr, MOCK_EVENT)
    inference_stream.stop()
    assert list(inference_stream) == []


def test_inference_stream_one_result_with_multiple_stops(inference_stream, mock_pipe_mgr):
    inference_stream._feed_result(mock_pipe_mgr, MOCK_EVENT)
    inference_stream.stop()
    inference_stream.stop()
    assert list(inference_stream) == []


def test_inference_stream_no_results(inference_stream):
    inference_stream.stop()
    assert list(inference_stream) == []


def test_inference_stream_timeout(mock_pipe_mgr):
    inference_stream = _create_inference_stream(mock_pipe_mgr, timeout=0.1)  # 0.1 second timeout
    # Put item in queue after 0.2s
    threading.Timer(0.2, inference_stream._feed_result, (mock_pipe_mgr, MOCK_EVENT)).start()
    threading.Timer(0.4, inference_stream.stop, ()).start()
    with pytest.raises(RuntimeError, match='Timeout for querying an inference'):
        list(inference_stream)


def test_inference_stream_is_single_image(inference_stream, mock_pipe_mgr):
    assert inference_stream.is_single_image() == mock_pipe_mgr.is_single_image()


def test_inference_stream_collects_evaluation(inference_stream, mock_pipe_mgr):
    frame_result = FrameResult(np.zeros((16, 10, 3), np.uint8), None, 'prediction_metadata')
    event = FrameEvent.from_result(frame_result)
    eop = FrameEvent.from_end_of_pipeline(0, 'End of pipeline')
    mock_pipe_mgr.evaluator = Mock()
    inference_stream._feed_result(mock_pipe_mgr, event)
    inference_stream._feed_result(mock_pipe_mgr, eop)
    assert [frame_result] == list(inference_stream)
    mock_pipe_mgr.evaluator.append_new_sample.assert_called_with(frame_result.meta)


@patch('io.StringIO')
@patch('axelera.app.stream.LOG')
def test_inference_stream_report_summary(
    mock_log, mock_string_io, inference_stream, mock_pipe_mgr
):
    mock_log.info = Mock()
    mock_pipe_mgr.evaluator = Mock()
    inference_stream._pipelines = [mock_pipe_mgr]
    mock_output = mock_string_io.return_value
    mock_output.getvalue.return_value = 'line1\nline2\nline3\n'
    inference_stream._report_summary(mock_pipe_mgr.evaluator)

    mock_pipe_mgr.evaluator.write_metrics.assert_called_once_with(mock_output)
    mock_log.info.assert_called_once_with('line1\nline2\nline3')


def test_interrupt_handler_exits_loop(mock_pipe_mgr, monkeypatch):
    s = _create_inference_stream(mock_pipe_mgr)
    s.stop()

    # Start the stream in a separate thread to simulate real operation
    thread = threading.Thread(target=lambda: list(s))
    thread.start()
    thread.join(timeout=1)

    assert s._interrupt_raised is True
    # Ensure the thread has exited, indicating the loop has been exited
    assert not thread.is_alive()


def _off_main_thread(fn):
    # Run fn where the handler installs no signal handlers, and report whether it returned.
    thread = threading.Thread(target=fn, daemon=True)
    thread.start()
    thread.join(timeout=5)
    return not thread.is_alive()


def test_interrupt_handler_returns_while_the_queue_lock_is_held():
    # The signal can land while the main thread is inside queue.get(), holding the queue's
    # mutex. stop() puts on that queue, so it must not run on the interrupted thread.
    q = queue.Queue()
    mock_stream = Mock()
    mock_stream.stop.side_effect = lambda: q.put('stopped', timeout=0)

    def signal_during_get():
        handler = stream.InterruptHandler(mock_stream)
        with q.mutex:
            handler()
        assert handler.is_interrupted()

    assert _off_main_thread(signal_during_get)
    assert q.get(timeout=5) == 'stopped'


def test_interrupt_handler_handles_a_signal_during_a_slow_stop():
    release = threading.Event()
    mock_stream = Mock()
    mock_stream.stop.side_effect = lambda: release.wait(5)

    def two_signals():
        handler = stream.InterruptHandler(mock_stream)
        handler()
        handler()

    try:
        with patch.object(stream, 'LOG') as mock_log:
            assert _off_main_thread(two_signals)
            for _ in range(50):
                if mock_stream.stop.call_count == 2:
                    break
                time.sleep(0.1)
            assert mock_stream.stop.call_count == 2
            mock_log.info.assert_any_call(
                "Interrupting the inference stream again, active threads:"
            )
    finally:
        release.set()


def test_ctrl_c_after_the_stream_has_ended_raises_keyboard_interrupt(mock_pipe_mgr):
    eop = FrameEvent.from_end_of_pipeline(0, 'End of pipeline')
    raised = []

    def run_then_interrupt():
        s = _create_inference_stream(mock_pipe_mgr)
        s._feed_result(mock_pipe_mgr, MOCK_EVENT)
        s._feed_result(mock_pipe_mgr, eop)
        assert len(list(s)) == 1
        try:
            s._interrupt_handler(signal.SIGINT, None)
        except KeyboardInterrupt:
            raised.append(True)

    assert _off_main_thread(run_then_interrupt)
    assert raised == [True]
    mock_pipe_mgr.stop_pipe.assert_not_called()


def test_sigterm_after_the_stream_has_ended_exits_through_cleanup():
    mock_stream = Mock()
    exits = []

    def end_then_terminate():
        handler = stream.InterruptHandler(mock_stream)
        handler.end()
        try:
            handler(signal.SIGTERM, None)
        except SystemExit as e:
            exits.append(e.code)

    assert _off_main_thread(end_then_terminate)
    assert exits == [128 + signal.SIGTERM]
    mock_stream.stop.assert_not_called()


@pytest.fixture
def restored_signals():
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for s, handler in saved.items():
        signal.signal(s, handler)


def test_a_later_stream_hands_ended_signals_past_an_ended_one(restored_signals):
    def previous(signum, frame):
        raise LookupError(signum)

    signal.signal(signal.SIGINT, previous)
    earlier = stream.InterruptHandler(Mock())
    earlier.end()
    released = weakref.ref(earlier)
    del earlier
    later = stream.InterruptHandler(Mock())
    later.end()
    with pytest.raises(LookupError):
        later(signal.SIGINT, None)
    gc.collect()
    assert released() is None, 'a later stream keeps no ended one alive'


def test_ctrl_c_after_the_stream_has_ended_raises_where_sigint_had_no_handler(restored_signals):
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    handler = stream.InterruptHandler(Mock())
    handler.end()
    with pytest.raises(KeyboardInterrupt):
        handler(signal.SIGINT, None)


def test_a_later_stream_hands_ended_signals_to_a_running_one(restored_signals):
    stopped = threading.Event()
    running = Mock()
    running.stop.side_effect = stopped.set
    first = stream.InterruptHandler(running)
    later = stream.InterruptHandler(Mock())
    later.end()
    later(signal.SIGINT, None)
    first.join(_HANG)  # the thread the passed-on signal started to stop the running stream
    assert stopped.is_set()


def _slow_teardown(mock_pipe_mgr):
    # Like GstStream.stop(): drop the pipeline first, so a second stop() returns at once, then
    # spend a while reaching NULL.
    torn_down = threading.Event()
    state = {'pipeline': object()}

    def stop_pipe():
        if state['pipeline'] is None:
            return
        state['pipeline'] = None
        time.sleep(0.5)
        torn_down.set()

    mock_pipe_mgr.stop_pipe.side_effect = stop_pipe
    return torn_down


def test_stop_waits_for_a_teardown_the_interrupt_handler_started(mock_pipe_mgr):
    torn_down = _slow_teardown(mock_pipe_mgr)
    s = _create_inference_stream(mock_pipe_mgr)
    s._interrupt_handler()
    for _ in range(50):
        if mock_pipe_mgr.stop_pipe.called:
            break
        time.sleep(0.01)
    s.stop()
    assert torn_down.is_set()


def test_iteration_ends_after_the_interrupt_handler_teardown(mock_pipe_mgr):
    # A caller that leaves the loop on is_interrupted and never calls stop() still exits
    # with the pipelines down.
    torn_down = _slow_teardown(mock_pipe_mgr)
    s = _create_inference_stream(mock_pipe_mgr)
    s._interrupt_handler()
    assert list(s) == []
    assert torn_down.is_set()


def _leave_early(s, mock_pipe_mgr):
    # The consumer leaves with the pipelines still running, as when the window closes.
    s._feed_result(mock_pipe_mgr, MOCK_EVENT)
    events = s._iter()
    next(events)
    events.close()


def _fail_mid_stream(s, mock_pipe_mgr):
    s.timeout = 0.01
    with pytest.raises(RuntimeError, match='Timeout'):
        list(s)


def _stop_only(s, mock_pipe_mgr):
    pass


@pytest.mark.parametrize('leave', [_leave_early, _fail_mid_stream, _stop_only])
def test_ctrl_c_during_the_teardown_lets_it_finish_then_raises(mock_pipe_mgr, leave):
    outcome = []

    def leave_then_stop():
        s = _create_inference_stream(mock_pipe_mgr)
        signalled = []

        def stop_pipe():
            if not signalled:
                signalled.append(True)
                s._interrupt_handler(signal.SIGINT, None)  # lands while stop() tears down
                outcome.append('torn down')

        mock_pipe_mgr.stop_pipe.side_effect = stop_pipe
        leave(s, mock_pipe_mgr)
        s.stop()
        try:
            s._interrupt_handler(signal.SIGINT, None)
        except KeyboardInterrupt:
            outcome.append('raised after')
        s._interrupt_handler.join(None)  # the stop the mid-teardown signal started

    #  Off the main thread, where the handler installs no signal handlers.
    thread = threading.Thread(target=leave_then_stop, daemon=True)
    thread.start()
    thread.join(_HANG)
    assert not thread.is_alive()
    assert outcome == ['torn down', 'raised after']


def test_ctrl_c_after_the_frame_limit_raises_keyboard_interrupt(mock_pipe_mgr):
    raised = []

    def run_then_interrupt():
        s = _create_inference_stream(mock_pipe_mgr, frames=1)
        s._feed_result(mock_pipe_mgr, MOCK_EVENT)
        assert len(list(s)) == 1
        try:
            s._interrupt_handler(signal.SIGINT, None)
        except KeyboardInterrupt:
            raised.append(True)

    assert _off_main_thread(run_then_interrupt)
    assert raised == [True]


def test_handing_over_between_overlapping_streams_frees_the_earlier_ones(restored_signals):
    streams = [Mock() for _ in range(4)]
    refs = [weakref.ref(s) for s in streams]
    handler = stream.InterruptHandler(streams[0])
    for s in streams[1:]:
        later = stream.InterruptHandler(s)  # built while the earlier stream still runs
        handler.end()
        handler = later
    del streams, s, later
    gc.collect()
    assert [r() is None for r in refs] == [True, True, True, False]
