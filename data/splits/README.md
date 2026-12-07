# Session registry

`sessions.json` records the source session and split of each prepared clip. All paths are relative to the repository root.

| Session | Split | Clips |
|---|---|---|
| `helicopter_demo_01` | demo | The helicopter recording (`IMG_0535`, also `video01_candidates`) |
| `night_drive_dev_01` | development | The five pilot road frames and `video02`–`video06_candidates` |

- **Why one road session:** the road clips were recorded close together in time, so they are conservatively treated as one development session. They are not claimed to be independent recordings.
- **No held-out test:** there is no held-out test session for the self-collected data. ACDC val106 serves as the held-out evaluation.
- **Candidate pool:** `video01_candidates`–`video06_candidates` are the 1 fps candidate frames from the six full-length videos. Clips 01 and 03–06 match the earlier recordings by SHA-256. Clip 02 was confirmed visually to be road footage.
- **Local data:** `prepared_dir` points to local, Git-ignored preprocessing output.

To add a video:

1. Run `python -m sam3_baseline prepare`.
2. Add an entry with `clip_id`, `session_id`, `scene_type`, `split` and `prepared_dir`.

Never split a single recording session across development and test. Confirm `scene_type` from the images, not from the file name.
