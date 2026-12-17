#!/usr/bin/env python
# Copyright Axelera AI, 2023

import argparse
import os
import sys
import threading
import time

try:
    from axelera.app import (
        config,
        create_inference_stream,
        display,
        inf_tracers,
        logging_utils,
        statistics,
        yaml_parser,
    )
except ImportError as e:
    sys.exit(
        f"Please activate the Axelera environment with source venv/bin/activate and run again: {e}"
    )

from tqdm import tqdm

try:
    import gi

    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
except ImportError:
    Gst = None

LOG = logging_utils.getLogger(__name__)
PBAR = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"

LOGO1 = os.path.join(config.env.framework, "axelera/app/render_assets/voyager-sdk-logo-white.png")
LOGO2 = os.path.join(config.env.framework, "axelera/app/render_assets/axelera-ai-logo.png")
LOGO_POS = '95%, 95%'


def multi_res_layout(args, stream, features):
    """Return the window's layout for --multi-res-layout, where the renderer's ``features``
    include one."""
    if not args.multi_res_layout or 'layout' not in features:
        return None
    size = args.window_size
    if size == display.FULL_SCREEN:
        size = display.get_primary_screen_resolution()
    return display.Layout.primary_secondary(sorted(stream.sources), size)


def multi_res_panes(args, stream, features, wnd):
    """Set --multi-res-layout up on ``wnd``; return a PaneSwap where clicks reach the window
    and there are secondary streams to swap."""
    if not args.multi_res_layout:
        return None
    if 'layout' not in features:
        wnd.options(-1, multi_res_layout=True)
        return None
    if 'input' not in features or len(stream.sources) <= 2:
        return None
    return PaneSwap(wnd, sorted(stream.sources)[:2])


class PaneSwap:
    """Swap streams between the panes of --multi-res-layout by clicking, as on OpenGL.

    A click on a primary stream selects it, outlined, and another click on it deselects
    it; a click on a secondary stream while a primary is selected swaps the two; a click
    anywhere else deselects.
    """

    OUTLINE = (255, 200, 0, 255)

    def __init__(self, wnd, primaries):
        self._wnd = wnd
        self._primaries = list(primaries)
        self._selected = None
        self._outlines = {}

    def run(self):
        """Act on the window's clicks as they come, until it closes."""
        while events := self._wnd.events(timeout=None):
            self.take(events)

    def take(self, events):
        """Act on the window's ``events``: each press of the left button."""
        for ev in events:
            if ev.kind == 'pointer_down' and ev.button == 'left':
                self._press(ev.x, ev.y)

    def _press(self, x, y):
        at = self._wnd.locate((x, y))
        stream_id = None if at is None else at.stream_id
        if stream_id in self._primaries:
            self._select(None if stream_id == self._selected else stream_id)
        elif stream_id is not None and self._selected is not None:
            self._wnd.swap_panes(stream_id, self._selected)
            self._primaries[self._primaries.index(self._selected)] = stream_id
            self._select(None)
        else:
            self._select(None)

    def _select(self, stream_id):
        if self._selected is not None:
            self._outlines[self._selected].hide()
        self._selected = stream_id
        if stream_id is None:
            return
        outline = self._outlines.get(stream_id)
        if outline is None:
            self._outlines[stream_id] = self._wnd.rectangle(
                '0%, 0%', '100%, 100%', color=self.OUTLINE, stream_id=stream_id
            )
        else:
            outline.show()


def inference_loop(args, log_file_path, stream, app, wnd, tracers=None):
    # Asked before the loop starts the stream: an ended pipeline leaves the stream's answer.
    single_image = stream.is_single_image()
    if len(stream.sources) > 1:
        for sid, source in stream.sources.items():
            # The small panes of the multi-resolution layout have room for the id only.
            title = f"#{sid}" if args.multi_res_layout else f"#{sid} - {source}"
            wnd.options(sid, title=title)
            wnd.options(sid, show_tiles=args.show_tiles)
    else:
        wnd.options(0, show_tiles=args.show_tiles)
    wnd.options(-1, speedometer_smoothing=args.speedometer_smoothing)
    logo1 = wnd.image(LOGO_POS, LOGO1, anchor_x='right', anchor_y='bottom', scale=0.3)
    logo2 = wnd.image(
        LOGO_POS, LOGO2, anchor_x='right', anchor_y='bottom', scale=0.3, fadeout_from=0.0
    )
    supported = logo1 and logo2
    logo_start = save_start = time.time()
    logo_period = 10.0

    savef, save_period = None, 10.0  # don't save until we have enough data to be meaningful
    shown = False  # a source that fails shows nothing, and leaves no image to hold

    for event in tqdm(
        stream.with_events(),
        desc=f"Detecting... {' ':>30}",
        unit='frames',
        leave=False,
        bar_format=PBAR,
        disable=None,
    ):
        if not event.result:
            LOG.warning(f"Unknown event received: {event!r}")
            continue
        frame_result = event.result

        now = time.time()
        if supported and ((now - logo_start) > logo_period):
            logo1.hide(now, 1.0)
            logo2.show(now, 1.0)
            logo1, logo2 = logo2, logo1
            logo_start = now

        if args.save_tracers and ((now - save_start) > save_period):
            metrics = sorted(stream.get_all_metrics().items())
            if not savef:
                path = args.save_tracers.lstrip('+')
                append = args.save_tracers.startswith('+')
                savef = open(path, 'a' if append else 'w')
                if not append:
                    savef.write("timestamp," + ",".join(m[0] for m in metrics) + "\n")
                LOG.info(f"Saving tracer data to {path}")
            save_start = now
            save_period = 1.0
            savef.write(f"{now:.3f},{','.join('%.1f' % (m[1].value,) for m in metrics)}\n")

        image, meta = frame_result.image, frame_result.meta
        if image is None and meta is None:
            if wnd.is_closed:
                break
            continue

        if image:
            wnd.show(image, meta, frame_result.stream_id)
            shown = True

        if wnd.is_closed:
            break
    if single_image and shown and args.display and not stream.is_interrupted and not wnd.is_closed:
        wnd.wait_for_close()  # tells the user how to exit

    if log_file_path:
        print(statistics.format_table(log_file_path, tracers))
    inf_tracers.display_tracers(tracers)
    if savef:
        savef.close()
        LOG.info(f"Tracer data saved to {savef.name}")


if __name__ == "__main__":
    network_yaml_info = yaml_parser.get_network_yaml_info()
    parser = config.create_inference_argparser(
        network_yaml_info, description='Perform inference on an Axelera platform'
    )
    parser.add_argument(
        '--save-tracers',
        type=str,
        default=None,
        help="Save tracer data to a file as CSV, prefix with `+` to append to an existing file",
    )
    # Internal, unstable: number of inference loops to run (0 = infinite).
    # Hidden from --help (argparse.SUPPRESS); not a customer-facing flag.
    parser.add_argument(
        '--loops',
        type=int,
        default=1,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    # early exit if the network is a LLM
    if network_yaml_info.has_llm(args.network):
        raise ValueError("inference.py currently supports vision models only")

    for loop in range(args.loops) if args.loops > 0 else iter(int, 1):
        tracers = inf_tracers.create_tracers_from_args(args)
        try:
            log_file, log_file_path = None, None
            if args.show_stats:
                log_file, log_file_path = statistics.initialise_logging()
            stream = create_inference_stream(
                config.SystemConfig.from_parsed_args(args),
                config.InferenceStreamConfig.from_parsed_args(args),
                config.PipelineConfig.from_parsed_args(args),
                config.LoggingConfig.from_parsed_args(args),
                config.DeployConfig.from_parsed_args(args),
                tracers=tracers,
            )

            with display.App(
                renderer=args.display,
                opengl=stream.hardware_caps.opengl,
                buffering=not stream.is_single_image(),
            ) as app:
                features = app.capabilities().features
                wnd = app.create_window(
                    'Inference demo',
                    size=args.window_size,
                    layout=multi_res_layout(args, stream, features),
                )
                swap = multi_res_panes(args, stream, features, wnd)
                if swap is not None:
                    threading.Thread(target=swap.run, name='PaneSwap', daemon=True).start()
                app.start_thread(
                    inference_loop,
                    (args, log_file_path, stream, app, wnd, tracers),
                    name='InferenceThread',
                )
                app.run()
        except KeyboardInterrupt:
            LOG.exit_with_error_log()
        except logging_utils.UserError as e:
            LOG.exit_with_error_log(e.format())
        except Exception as e:
            LOG.exit_with_error_log(e)
        finally:
            if 'stream' in locals():
                stream.stop()

        if Gst and Gst.is_initialized():
            Gst.deinit()
