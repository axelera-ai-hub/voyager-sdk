// Copyright Axelera AI, 2026
#pragma once
// ---------------------------------------------------------------------------
// [tracy] Axelera <-> Tracy profiler instrumentation shim for the operators.
//
// The operators own this copy, so they can be instrumented against a runtime that
// ships no Tracy at all. It keeps the macros, categories, colours and thread order
// bands of the runtime's own Tracy shim (axruntime/ax_tracy.hpp), so the zones of
// both read as one capture when the runtime is instrumented too. The Tracy client
// comes from operators/CMakeLists.txt (AX_ENABLE_TRACY).
//
// Call sites use AX_ZONE(<CATEGORY>, "name") and never include Tracy directly:
//
//   AX_ZONE(DISPATCH, "axr_run_model_instance");
//
// Properties this gives:
//
//   1. Without AX_ENABLE_TRACY defined (the default) every macro expands to
//      nothing, no Tracy header is pulled in, and the linker drops the Tracy
//      dependency entirely. A non-instrumented build is unchanged.
//   2. Categories are compile-time booleans, so a category can be switched off
//      without touching call sites:  -DAX_TRACY_CAT_DISPATCH=false
//   3. Each category carries a colour, so layers are visually separable in the
//      timeline.
//
// With AX_ENABLE_TRACY undefined this header is pure no-op macros and pulls in
// nothing. A target that defines it must link Tracy::TracyClient.
//
// Zone names must be string literals - Tracy stores the pointer, not a copy.
//
// --- ZONE NAMING CONVENTION -------------------------------------------------
// Every zone name begins with a layer tag in square brackets, so a capture is
// readable without knowing which library emitted a given zone, and so zones can
// be filtered by layer in the profiler's search box:
//
//     "[tag] symbol_or_phase"
//
//   [app]  application layer / voyager-sdk (Python)
//   [gst]  GStreamer elements and the axstreamer operators. Operator zones carry a
//          SECOND tag naming the pipeline phase, because on a shared GStreamer
//          streaming thread the thread name cannot identify what is running:
//            "[gst][pre] transform_resize"   pre-processing
//            "[gst][post] decode_yolov5"     post-processing
//            "[gst][?] transform_x"          phase not knowable at that call site
//          "?" is deliberate, never a guess: the phase comes from the config
//          (preprocess<N>_* vs postprocess<N>_*) and the standalone GStreamer
//          elements never receive it, while the operator's library name is not a
//          usable proxy (transform_resize is pre, transform_dequantize is post).
//   [rt2]  runtime2 (axelera_runtime2), which includes this header through its own
//          AxRuntime2Tracy.hpp: "[rt2] <operator>" for its Python operators and
//          scheduler stages (python/axelera/runtime2/_tracing.py), and
//          "[rt2][cpp] <function>" for its native kernels
//   [axr]  axruntime host runtime: C ABI entry points, executors, host phases
//          (only in a runtime built with Tracy)
//   [llm]  LLM token loop (prefill / decode)
//   [dev]  device-derived timings (e.g. megakernel cycles) - NOT host-measured
//
// Examples:
//     AX_ZONE(DISPATCH, "[axr] axr_run_model_instance");
//     AX_ZONE(WAIT,     "[gst][post] collect (wait for device)");
//
// Rules of thumb:
//   * name the function or the phase, not what it means - "[axr] memcpy_inputs"
//     not "[axr] copy input data to the device";
//   * if a zone measures only part of an operation, say so in the name, e.g.
//     "(submit)" for an async submit that does not cover completion;
//   * one zone per kernel. A call site that picks one of several kernels opens a
//     zone in each branch, named after the kernel it runs, and one that runs
//     several in turn opens a zone around each, so a zone name always has one
//     cost and its statistics and CSV rows do not mix two. Only a fused kernel,
//     one call doing several steps, gets one zone;
//   * [dev] zones are derived, not measured on the host: never present them as
//     host-timed.
// ---------------------------------------------------------------------------

// --- Categories -----------------------------------------------------------
// Each is a compile-time boolean; override on the command line to disable one.
#if !defined(AX_TRACY_CAT_RUNTIME)
#define AX_TRACY_CAT_RUNTIME true // runtime entry points, load/prepare/teardown
#endif
#if !defined(AX_TRACY_CAT_DISPATCH)
#define AX_TRACY_CAT_DISPATCH true // submit / execute / completion paths
#endif
#if !defined(AX_TRACY_CAT_PIPELINE)
#define AX_TRACY_CAT_PIPELINE true // GStreamer element / pipeline stage work
#endif
#if !defined(AX_TRACY_CAT_DEVICE)
#define AX_TRACY_CAT_DEVICE true // device-facing calls (driver boundary)
#endif
#if !defined(AX_TRACY_CAT_WAIT)
// A BUBBLE, not work: the thread is blocked on a queue, either starved by the stage
// upstream or held back by the stage downstream. Separate category purely so it gets
// its own colour - at a glance, coloured area = work, grey = the pipeline stalling.
#define AX_TRACY_CAT_WAIT true
#endif

// --- Per-category colours (0xRRGGBB) --------------------------------------
#define AX_TRACY_COL_RUNTIME 0x4A90D9 // blue
#define AX_TRACY_COL_DISPATCH 0xD98A4A // orange
#define AX_TRACY_COL_PIPELINE 0x5FBF5F // green
#define AX_TRACY_COL_DEVICE 0xB05FD9 // purple
#define AX_TRACY_COL_WAIT 0x8C8C8C // grey - blocked, doing nothing

// Thread order on the timeline.
// The profiler places a new thread row before the first row with a larger group
// hint. Unnamed threads and the main thread carry hint 0, so a negative hint
// puts a named thread above all of them. The bands follow the pipeline. Add an
// index inside a band to order its threads, for example the operator position.
// Each band holds AX_TRACY_THREAD_BAND_ROWS rows; AX_TRACY_THREAD_ORDER_IN_BAND
// keeps an index past the last on the last row instead of spilling into the
// next band. Two preconditions come from Tracy: the profiler asks for a
// thread's name and hint once, when it first sees the thread, so name a thread
// as the first statement of its body. The thread that loaded the client library
// is always shown as "Main thread" with hint 0, so a name set on it is ignored.
#define AX_TRACY_THREAD_ORDER_ORCHESTRATOR \
  (-500) // pipeline entry, frame source
#define AX_TRACY_THREAD_ORDER_PRE (-400) // pre-processing stages
#define AX_TRACY_THREAD_ORDER_RUNTIME (-300) // runtime and device dispatch
#define AX_TRACY_THREAD_ORDER_POST (-200) // post-processing stages
#define AX_TRACY_THREAD_ORDER_CLOSING (-100) // collect, deliver, logs
#define AX_TRACY_THREAD_BAND_ROWS 100

#if defined(AX_ENABLE_TRACY)

// The static source location of every zone gets an empty file and function
// name, so a capture carries no source file or function name; the zone names
// and the line numbers remain. Tracy defines these two only when they are
// undefined, and they expand where a zone is opened, so replacing them works
// whether or not a Tracy header came first (runtime2's tracy_bindings.cpp).
#undef TracyFile
#undef TracyFunction
#define TracyFile ""
#define TracyFunction ""
#include <tracy/Tracy.hpp>

// Tracy's own macros (ZoneNamedNC and friends) expand to NOTHING unless
// TRACY_ENABLE is defined, so AX_ENABLE_TRACY on its own would compile every zone
// away and emit nothing at all: a silent, total failure. The exported
// Tracy::TracyClient target propagates TRACY_ENABLE, so linking it is the
// supported route; defining AX_ENABLE_TRACY by hand is not.
#if !defined(TRACY_ENABLE)
#error "AX_ENABLE_TRACY is defined but TRACY_ENABLE is not. No zones would be emitted. Link Tracy::TracyClient (it propagates TRACY_ENABLE) instead of defining AX_ENABLE_TRACY manually."
#endif

#include <atomic>
#include <cstdint>
#include <string>
#include <type_traits>

// One macro for every category. Uses Tracy's own conditional-zone form, whose
// third argument is a compile-time-constant "active" flag, so a disabled
// category costs nothing after optimisation.
#define AX_ZONE(cat, name) \
  ZoneNamedNC(ax_tracy_zone_, name, AX_TRACY_COL_##cat, AX_TRACY_CAT_##cat)

// Variant for when two zones must coexist in one scope: pass a unique tag.
#define AX_ZONE_TAGGED(tag, cat, name) \
  ZoneNamedNC(ax_tracy_zone_##tag##_, name, AX_TRACY_COL_##cat, AX_TRACY_CAT_##cat)

// Zone whose NAME is decided at run time. Use it where one call site serves many
// different operations and the thread does not identify which, e.g. a plugin
// dispatch shared by several operators on one GStreamer streaming thread.
//
// This allocates a SOURCE LOCATION per call rather than merely renaming a static
// one, which matters for more than the timeline: Tracy groups the Statistics /
// Find-Zone views, and everything tracy-csvexport exports, by SOURCE LOCATION.
// A static zone that is merely renamed (ScopedZone::Name) shows the right label on
// the timeline but collapses every operator into ONE row everywhere else, so
// per-operator cost cannot be read offline at all. A dynamic source location gives
// one row per distinct name, and the server deduplicates them by content.
//
// Cost is one tracy_malloc per call - exactly what ScopedZone::Name already cost,
// so this buys the attribution for free. `name` must stay valid only for the call.
#define AX_ZONE_DYNAMIC(cat, name) \
  ZoneTransientNC(ax_tracy_zone_, name, AX_TRACY_COL_##cat, AX_TRACY_CAT_##cat)

// Attach a NUMBER to the enclosing AX_ZONE / AX_ZONE_DYNAMIC, typically a
// frame or batch id, so the same unit of work can be followed across threads.
//
// Use the value, NOT the name, for anything that changes every iteration: a
// name creates a distinct source location, and Tracy's dynamic-source-location
// budget is 32767, so a per-frame name exhausts it on a long run. A value costs
// nothing, is shown in the zone tooltip, and IS exported by tracy-csvexport
// (the `value` column), so frames can be matched up offline as well as by eye.
// Do not add zone text on top of a value: tracy-csvexport -u writes both into
// that one column, joined by a newline, which splits the CSV row.
#define AX_ZONE_VALUE(v) ax_tracy_zone_.Value(v)

// The frame the calling thread is working on, for zones that sit below a caller
// that knows it but get no frame themselves: the operator's subplugin call in
// the Loaded* wrappers (AxStreamerUtils.hpp) runs inside "[gst] execute", which
// has the frame, while the wrapper only gets the buffers.
//
// AX_TRACY_FRAME_SCOPE(id) sets it until the end of the enclosing scope and
// then restores the previous one. AX_ZONE_VALUE_CURRENT_FRAME() attaches it to
// the enclosing zone, and nothing when no scope is open, as on the GStreamer
// elements' own threads, which have no frame id.
namespace Ax::tracy_detail
{
inline constexpr uint64_t no_frame = UINT64_MAX;
inline thread_local uint64_t current_frame = no_frame;
struct FrameScope {
  explicit FrameScope(uint64_t id)
      : previous(current_frame)
  {
    current_frame = id;
  }
  ~FrameScope()
  {
    current_frame = previous;
  }
  FrameScope(const FrameScope &) = delete;
  FrameScope &operator=(const FrameScope &) = delete;
  uint64_t previous;
};
} // namespace Ax::tracy_detail

#define AX_TRACY_FRAME_SCOPE(id)                       \
  ::Ax::tracy_detail::FrameScope ax_tracy_frame_scope_ \
  {                                                    \
    static_cast<uint64_t>(id)                          \
  }
// The value a zone of frame `number` of stream `stream` carries: the stream in
// the high 32 bits and the frame in the low ones, as runtime2's [rt2] zones
// carry it (python/axelera/runtime2/_tracing.py, frame_id), so frame 42 of two
// streams differ. Stream 0's values are its plain frame numbers.
#define AX_TRACY_FRAME_VALUE(stream, number)                    \
  ((static_cast<uint64_t>(static_cast<uint32_t>(stream)) << 32) \
      | static_cast<uint64_t>(static_cast<uint32_t>(number)))
#define AX_ZONE_VALUE_CURRENT_FRAME()                                        \
  do {                                                                       \
    if (::Ax::tracy_detail::current_frame != ::Ax::tracy_detail::no_frame) { \
      AX_ZONE_VALUE(::Ax::tracy_detail::current_frame);                      \
    }                                                                        \
  } while (0)

// --- Sections: one labelled span for a logical item, ACROSS threads -----------
// A section is entered and left by ID, not by scope, so the two calls may happen on
// DIFFERENT threads, which is what makes it the only practical way to mark "this
// is frame 42's whole journey" through a multi-threaded pipeline. The wire item
// carries no thread id and the server buffers a leave that arrives before its enter.
//
// Why this and not the alternatives, all checked against the manual:
//   * fibers WOULD give frame 42 its own timeline row fed by several threads, but
//     TRACY_FIBERS moves EVERY zone in the process onto a global mutex-protected
//     serial queue and changes the GetProfiler symbol mangling, so every TU and
//     shared library must agree or the link fails (tracy.md:408,1747);
//   * a discontinuous frame set (FrameMarkStart/End) cannot express a PIPELINE:
//     frame N+1 starts before frame N ends, and overlapping start/end pairs on one
//     frame set are illegal (tracy.md:1096-1100);
//   * sections may overlap by design (tracy.md:1386).
//
// In the UI: middle-click a section zooms the timeline to it; RIGHT-click sets the
// time-range limit, which restricts Find Zone / Statistics / Flame graph to exactly
// that item's span (tracy.md:3773). Caveat: there is a SINGLE lane for all sections
// (tracy.md:3547), so with N items in flight they stack.
//
// Returns an id that MUST be passed to AX_TRACY_SECTION_LEAVE. Zero means "no
// section" (also what the disabled build returns), so guard the leave on it.
#define AX_TRACY_SECTION_ENTER(fmt, ...) TracySectionEnter(fmt, ##__VA_ARGS__)
#define AX_TRACY_SECTION_LEAVE(id) TracySectionLeave(id)

// --- Frame marks: GLOBAL, not per-thread ----------------------------------
// A frame set is a single global timeline. Tracy's SendFrameMark writes to the
// SERIAL queue carrying only a name pointer and a timestamp, with NO thread id
// (tracy/public/client/TracyProfiler.hpp:350). So if N threads mark the same
// frame set, each "frame" is the gap between two consecutive calls from ANY
// thread - the interleaving of N independent cadences, not a frame time. The
// resulting histogram is meaningless and looks like threads mixed together.
//
// Only use the two raw macros below from a loop that is genuinely single
// threaded (one application cadence source). From anything reachable on more
// than one thread - which includes every axruntime C ABI entry point - use
// AX_TRACY_FRAME_MARK_OWNER_THREAD instead.
#define AX_TRACY_FRAME_MARK() FrameMark
#define AX_TRACY_FRAME_MARK_NAMED(name) FrameMarkNamed(name)

// Safe frame mark for code that may run on several threads: the first thread to
// reach this call site claims the frame set, every other thread is a no-op. The
// frame set then measures one thread's cadence, which is a real quantity - so
// say so in the name, because the name is what the profiler's frame selector
// shows. Per-call-site state, so two call sites do not interfere.
#define AX_TRACY_FRAME_MARK_OWNER_THREAD(name)                       \
  do {                                                               \
    static std::atomic<bool> ax_fm_claimed_{ false };                \
    static thread_local const bool ax_fm_owner_                      \
        = !ax_fm_claimed_.exchange(true, std::memory_order_relaxed); \
    if (ax_fm_owner_) {                                              \
      FrameMarkNamed(name);                                          \
    }                                                                \
  } while (0)

#define AX_TRACY_MESSAGE(text) TracyMessageL(text)
// Plots are global too (same serial queue, no thread id), but for a value
// series interleaving is harmless - you see every value, just not its thread.
#define AX_TRACY_PLOT(name, value) TracyPlot(name, value)
// The name is copied by Tracy, so a temporary string is safe. The order is one
// of the AX_TRACY_THREAD_ORDER_* bands, plus an index inside the band.
#define AX_TRACY_THREAD_NAME(name, order) \
  tracy::SetThreadNameWithHint(name, order)

// The order of row `index` of `band`, one of the AX_TRACY_THREAD_ORDER_*
// values, kept inside the band: an index past the last row shares it.
namespace Ax::tracy_detail
{
template <typename Index>
constexpr int
thread_order_in_band(int band, Index index)
{
  if constexpr (std::is_signed_v<Index>) {
    if (index < 0) {
      return band;
    }
  }
  return band
         + (index >= Index{ AX_TRACY_THREAD_BAND_ROWS - 1 } ?
                 AX_TRACY_THREAD_BAND_ROWS - 1 :
                 static_cast<int>(index));
}
} // namespace Ax::tracy_detail
#define AX_TRACY_THREAD_ORDER_IN_BAND(band, index) \
  ::Ax::tracy_detail::thread_order_in_band(band, index)

// Lock instrumentation. Declaring a mutex with AX_TRACY_LOCKABLE makes Tracy
// show its hold time, the wait time of every blocked thread, and contention
// between threads - which is what identifies serialisation points.
//
// IMPORTANT: this changes the declared TYPE of the mutex when enabled
// (tracy::Lockable<std::mutex> instead of std::mutex), so every lock_guard /
// unique_lock over it must use deduction - `std::lock_guard lock(m)` - and not
// name the type explicitly as `std::lock_guard<std::mutex>`.
#define AX_TRACY_LOCKABLE(type, name) TracyLockable(type, name)
#define AX_TRACY_LOCKABLE_N(type, name, desc) TracyLockableN(type, name, desc)

#else // !AX_ENABLE_TRACY

#define AX_ZONE(cat, name)
#define AX_ZONE_TAGGED(tag, cat, name)
#define AX_ZONE_DYNAMIC(cat, name)
#define AX_ZONE_VALUE(v) \
  do {                   \
  } while (0)
#define AX_TRACY_FRAME_SCOPE(id)
#define AX_TRACY_FRAME_VALUE(stream, number) 0u
#define AX_ZONE_VALUE_CURRENT_FRAME() \
  do {                                \
  } while (0)
#define AX_TRACY_SECTION_ENTER(fmt, ...) 0u
#define AX_TRACY_SECTION_LEAVE(id) \
  do {                             \
  } while (0)
#define AX_TRACY_FRAME_MARK()
#define AX_TRACY_FRAME_MARK_NAMED(name)
#define AX_TRACY_FRAME_MARK_OWNER_THREAD(name) \
  do {                                         \
  } while (0)
#define AX_TRACY_MESSAGE(text)
#define AX_TRACY_PLOT(name, value)
#define AX_TRACY_THREAD_NAME(name, order)
// Disabled: the mutex keeps its plain type, so nothing else changes.
#define AX_TRACY_LOCKABLE(type, name) type name
#define AX_TRACY_LOCKABLE_N(type, name, desc) type name

#endif // AX_ENABLE_TRACY
