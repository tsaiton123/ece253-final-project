# Self-collected dataset releases

## self_collected57_v1

- [Download ZIP from Google Drive](https://drive.google.com/file/d/1kWxLyeO0ofshBCZj-BhNFgM9hCiT9Etl/view?usp=drivesdk).
- [Release receipt](self_collected57_v1.release.json): 46,751,162 bytes; SHA-256
  `1846b615b2aaf366bbedd1a3f55530926f803e8536c2ba563d304d4c08ff20c2`.
- 57 original PNGs, 524 polygon annotations, five classes including tree.
- 41 road/development and 16 helicopter/demo images.
- COCO annotation SHA-256:
  `1907f0f4837e5f232b895d5dcab5ab66778301d98aa2e7ce8568bad205298cf8`.

The ZIP was verified after extraction to an unrelated directory, without access
to the original data folders. Its uploaded filename and byte count were checked
through Drive metadata. Gary's individual Drive permission has not been tested.

Extract the folder to `data/external/self_collected57_v1/`, then run from the
repository root with Python 3.11+:

```bash
python3 data/external/self_collected57_v1/dataset_package.py verify
```

Full instructions: [data sharing and experiment pipeline](../../../mutual/DATA_SHARING_PIPELINE.md).
The packaged README and verifier are frozen with v1; this repository may contain
newer documentation. Keep the dataset unchanged and save predictions separately.
