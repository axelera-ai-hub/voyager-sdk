---
title: "axelera.runtime.op.tracker"
---
# `axelera.runtime.op.tracker`


Tracker operator wrapping C++ multi-object trackers (ByteTrack, OC-SORT, SORT, TrackTrack).

## Summary

| Name | Description |
|------|-------------|
| [Tracker](#tracker) | Multi-object tracker operator wrapping C++ implementations. |

---

### Tracker

**Alias:** `tracker`

Multi-object tracker operator wrapping C++ implementations.

Tracks detected objects across video frames, maintaining persistent identity over time.
Select the algorithm via the `algo` parameter; all other parameters are algorithm-specific.

**Args:**

- **algo**: Algorithm name: 'bytetrack' (default), 'oc-sort', 'sort', or 'tracktrack'.
- **return_all_states**: If False (default), only return active tracks. If True, also return lost/removed tracks for visualization. WARNING: Enabling adds ~7% overhead and breaks MOT metrics.
- **reid**: Re-ID model whose embeddings oc-sort and tracktrack use for appearance-based association: a .axe path, an op.seq pipeline, or a callable (default: None). Every detection is embedded, whatever its class. The re-ID models in the model zoo (OSNet x1_0, SBS50) are trained on people only (Market-1501): for other classes, such as vehicles, their embeddings do not reliably tell objects apart. To track other classes by appearance, pass a re-ID model trained on those classes.
- **report_embedding**: If True, each TrackedObject carries the track's averaged re-ID embedding in `embedding` (oc-sort with `reid` only). Off by default because it costs host time on every frame. Requires `reid`.
- **ByteTrack parameters**: (Zhang et al., 2022, https://arxiv.org/abs/2110.06864)
- **frame_rate**: Video frame rate used to compute track buffer duration (default: 30).
- **track_buffer**: Number of frames to keep a lost track alive (default: 30).
- **SORT parameters**: (Bewley et al., 2016, https://arxiv.org/abs/1602.00763)
- **max_age**: Max frames a track can be lost before removal (default: 30).
- **min_hits**: Minimum detections before a track is confirmed (default: 3).
- **iou_threshold**: IoU threshold for matching detections to tracks (default: 0.3).
- **OC-SORT parameters**: (Cao et al., 2022, https://arxiv.org/abs/2203.14360). Extends SORT with observation-centric re-update and virtual trajectory.
- **det_thresh**: Minimum detection confidence (default: 0.0).
- **max_age**: Max frames a track can be lost before removal (default: 30).
- **min_hits**: Minimum detections before a track is confirmed (default: 3).
- **iou_threshold**: IoU threshold for matching (default: 0.3).
- **delta**: Frames used for velocity direction estimation (default: 3).
- **inertia**: Weight of motion inertia in association (default: 0.2).
- **w_assoc_emb**: Appearance embedding weight in cost matrix (default: 0.75).
- **alpha_fixed_emb**: EMA coefficient for embedding updates (default: 0.95).
- **emb_maturity_hits**: Hits over which a track's EMA coefficient ramps from `alpha_young_emb` up to `alpha_fixed_emb`, so a young track sheds the poor first views it is usually born on (default: 0, no ramp).
- **alpha_young_emb**: EMA coefficient of a track on its first hit when `emb_maturity_hits` is set (default: 0.7).
- **max_id**: Max track ID before counter resets (0 = no reset, default: 0).
- **aw_enabled**: Enable adaptive appearance weighting (default: False).
- **aw_param**: Adaptive weight scaling parameter (default: 0.5).
- **cmc_enabled**: Enable camera motion compensation (default: False).
- **enable_id_recovery**: Enable boundary-based track ID recovery (default: False).
- **rec_image_rect_margin**: Pixel margin defining the boundary zone (default: 20).
- **rec_track_min_time_since_update_at_boundary**: Min lost frames at boundary for recovery (default: 6).
- **rec_track_min_time_since_update_inside**: Min lost frames inside image for recovery (default: 300).
- **rec_track_min_age**: A track must be older than this many frames to qualify for recovery (default: 30). Age counts every frame since the track was created, including the frames it coasted while lost; use rec_track_min_hits to require frames actually seen.
- **rec_track_merge_lap_thresh**: LAP cost threshold for merging recovered tracks (default: 0.09).
- **rec_track_memory_capacity**: Max number of tracks stored in recovery memory (default: 1000).
- **rec_track_memory_max_age**: Max frames a track stays in recovery memory (default: 54000).
- **rec_track_min_hits**: Minimum frames a track was matched in to qualify for recovery (default: 0, no minimum). The detection that created the track is not a match, so N needs N + 1 detections. A track never confirmed (reported under the min_hits rule) is never stored; return_all_states also outputs unconfirmed tracks, and they are not stored either.
- **rec_merge_keep_most_hits_id**: When a new track is recognized as a stored one, keep the id of whichever was matched in more frames (the stored one on a tie), instead of always recovering the stored id. Stops a briefly seen fragment in recovery memory from renaming a long-running track (default: False). An object lost inside the image then usually keeps its new id: its old track is stored only after rec_track_min_time_since_update_inside frames, and by then the object's new track has been matched in about that many frames, more than most old tracks.
- **class_aware**: If True, a detection continues, and a banked track recovers, only a track of its own class or of its class group (default: False: any class links to any other).
- **class_groups**: Class ids that may share an identity when `class_aware` is True: groups separated by '|' of ids separated by ',', for example '2,3,5,7' to let COCO car, motorcycle, bus and truck link while every other class stays separate. A class in no group links only to itself (default: '').
- **TrackTrack parameters**: (internal tracker with appearance-based association)
- **det_thr**: Detection confidence threshold for high-confidence detections (default: 0.6).
- **init_thr**: Score threshold for initializing new tracks (default: 0.6).
- **match_thr**: IoU threshold for first-stage association (default: 0.8).
- **tai_thr**: Track appearance index threshold for second-stage association (default: 0.55).
- **penalty_p**: Penalty parameter p in motion cost function (default: 0.20).
- **penalty_q**: Penalty parameter q in motion cost function (default: 0.40).
- **reduce_step**: Confidence reduction per lost frame (default: 0.05).
- **max_time_lost**: Max frames before a lost track is removed (default: 30).
- **min_len**: Minimum track length (frames) before outputting (default: 3).
- **min_box_area**: Minimum bounding box area in pixels to keep a track (default: 100).
- **alpha**: EMA smoothing factor for track state updates (default: 0.95).
- **use_cmc**: Enable camera motion compensation (default: True).
- **use_aflink**: Enable AFLink appearance feature linking (default: False, not implemented).
- **aflink_model**: Path to AFLink model file (default: '', not implemented).
- **dataset_type**: Evaluation dataset format ('MOT' or 'dance') (default: 'MOT').

**Note:**

TrackTrack deleted detection recovery is disabled (requires pre-NMS detections).
TrackTrack AFLink is not implemented (raises error in C++ if use_aflink=True).

**Examples:**

```python
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
    op.tracker(),  # Default: ByteTrack
)

# Or use TrackTrack:
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
    op.tracker(algo='tracktrack'),
)
```

**Constructor:**

```python
__init__(algo: str = 'bytetrack', frame_rate: int = 30, track_buffer: int = 30, det_thresh: float = 0.0, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3, delta: int = 3, inertia: float = 0.2, w_assoc_emb: float = 0.75, alpha_fixed_emb: float = 0.95, emb_maturity_hits: int = 0, alpha_young_emb: float = 0.7, max_id: int = 0, aw_enabled: bool = False, aw_param: float = 0.5, cmc_enabled: bool = False, enable_id_recovery: bool = False, rec_image_rect_margin: int = 20, rec_track_min_time_since_update_at_boundary: int = 6, rec_track_min_time_since_update_inside: int = 300, rec_track_min_age: int = 30, rec_track_merge_lap_thresh: float = 0.09, rec_track_memory_capacity: int = 1000, rec_track_memory_max_age: int = 54000, rec_track_min_hits: int = 0, rec_merge_keep_most_hits_id: bool = False, class_aware: bool = False, class_groups: str = '', det_thr: float = 0.6, init_thr: float = 0.6, match_thr: float = 0.8, tai_thr: float = 0.55, penalty_p: float = 0.2, penalty_q: float = 0.4, reduce_step: float = 0.05, max_time_lost: int = 30, min_len: int = 3, min_box_area: int = 100, alpha: float = 0.95, use_cmc: bool = True, use_aflink: bool = False, aflink_model: str = '', dataset_type: str = 'MOT', return_all_states: bool = False, reid: Any = None, report_embedding: bool = False, tracker: Any = field(default=None, init=False, repr=False))
```
