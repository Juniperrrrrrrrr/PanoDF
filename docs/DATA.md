# Data access and layout

## Publication status

The [public Google Drive release](https://drive.google.com/drive/folders/1kkDo2mJehD4JOgET2g6ZGry2O7sSH7kn)
contains **four author-created
scenes: City, Balloons, Park and Building**. The original eight OmniLocalRF scenes
are **not rehosted**: a separate permission to redistribute their images/geometry
was not verified, and the author selected official upstream links instead.

All four scene ZIPs and the metadata/README/index/checksum files have been
uploaded, with **anyone-with-link viewer** access and downloads enabled. They total
**1,915,385,168 bytes across the five ZIPs**, plus the small text/index files.
The release
is a four-scene subset, not a complete ready-to-run archive of all twelve scenes.

Verification on 2026-12-16 used a new anonymous session without account/browser
credentials. All eight files were publicly listed with exact original byte sizes.
README, index, SHA256SUMS, `metadata.zip` and the full `building.zip` were downloaded
and SHA-256 matched. City/Balloons/Park were checked through their anonymous
binary download response, exact Content-Length and a matching 64 KiB prefix;
a full remote SHA download of those three large packages is **not** claimed.
The Drive RELEASE_INDEX.json retains its packaging-time status; current hosting
verification is recorded here. Package IDs, sizes, SHA-256 values and scope are in
[DATA_PACKAGES.json](DATA_PACKAGES.json).

| Paper name | Data ID | Train/test | Input source and current access |
| --- | --- | --- | --- |
| Pavillion | `pavillion_on` | 112/13 | [Official OmniLocalRF data](https://drive.google.com/drive/folders/1VmXVly1o5skg4JZsEKLQ3sGIxBjXczEG); not rehosted |
| Lone Monk | `lone_monk_on` | 112/13 | Same official source; not rehosted |
| City | `modern_city_people` | 180/20 | Author-created paired UE5 renders; public release above |
| Balloons | `emerald_crossing_balloon_groups` | 180/20 | Author-created paired UE5 renders; public release above |
| Library | `library` | 112/13 | Official OmniLocalRF data; not rehosted |
| Dormitory | `dormitory` | 112/13 | Official OmniLocalRF data; not rehosted |
| Temple | `temple` | 112/13 | Official OmniLocalRF data; not rehosted |
| Yongsil | `yongsil` | 112/13 | Official OmniLocalRF data; not rehosted |
| Rocket | `rocket` | 112/13 | Official OmniLocalRF data; not rehosted |
| Red Building | `red_building` | 112/13 | Official OmniLocalRF data; not rehosted |
| Park | `park` | 90/10 | Author capture; public release above |
| Building | `building` | 77/9 | Author capture, archived 0.1-scale geometry; public release above |

The [OmniLocalRF repository](https://github.com/KAIST-VCLAB/OmniLocalRF) links its
original data and describes upstream preprocessing. That original download is a
**source**, not a promise that it contains the exact PanoDF initialization,
selected frame encoding, or reconstructed evaluation pseudo-references.
`prepare_run.py` checks the archived geometry SHA values in `manifests/`.
PanoDF's paper-specific eight-scene geometry/reference bundle remains unavailable
for redistribution; do not rebuild or rescale geometry and call it the archived
paper input. An author-supplied verified standard bundle can be used directly.

## Archive contents

Extract `metadata.zip` and the selected scene ZIPs into one directory:

```text
paper_bundle/
  DATASET_CATALOG.json
  FILES_SHA256.json
  PAPER_GROUPS.json
  DATA_RIGHTS.md
  datasets/SCENE/
    scene.json
    observations/images/       # original disturbed RGB and names, 2880x1440
    initialization/            # exact reconstruction.json/.ply, split_manifest
    splits/                    # reconstruction and CNN fit/validation lists
    evaluation/clean_gt/       # paired clean RGB, or real-scene pseudo-reference
    evaluation/mask/           # locked test masks, 0/255
```

The catalog binds each original `scene.json` hash. Those scene manifests bind
input RGB, initialization, and the precise test GT/mask mapping. The publication
catalog is a four-scene subset; original scene manifests and their existing
hashes are not rewritten. Historical `source` and `method_version` fields record
data-audit provenance; the current training policy comes from `configs/main/`,
not those historical fields. Camera poses, point-cloud coordinates/scale, frame
membership and RGB bytes are preserved.

Download the small package index and checksum list as well. On Linux:

```bash
sha256sum --ignore-missing -c SHA256SUMS
mkdir -p /path/to/paper_bundle
unzip metadata.zip -d /path/to/paper_bundle
unzip emerald_crossing_balloon_groups.zip -d /path/to/paper_bundle
python tools/verify_dataset.py --bundle-root /path/to/paper_bundle \
  --scene emerald_crossing_balloon_groups
```

Extract any other available scene ZIP in the same location. On macOS,
`shasum -a 256 -c SHA256SUMS` checks the complete downloaded ZIP set. For partial
downloads, compare `shasum -a 256 metadata.zip SCENE.zip` with the matching lines
in SHA256SUMS. Linux `--ignore-missing` checks only available files. Select a scene
with `--scene` when only some scene archives have been extracted.

Only core files used by the published export/preparation/evaluation entry points
are included. Editable UE projects, original source meshes/textures, native raw
captures/depth sequences, environments, feature caches, training checkpoints and
raw video are omitted. No image is resized or re-encoded to reduce upload size.
The already archived initial clouds preserve the actual paper initialization;
raw clean RGB/depth are not needed to rebuild them.

## Reference and mask semantics

Synthetic evaluation uses paired clean test RGB. Balloons masks mark the dynamic
balloon bodies; their shadows remain in RGB and are not included in that scene's
body-only evaluation mask. City uses the archived moving-person/qualifying-shadow
mask and retains static people in the background. Masks are evaluation labels,
not training mask targets.

All eight real scenes use the archived SPaGS reconstruction **pseudo-references**;
these are not independently captured clean photographs. The six public real
scenes use their archived OmniLocalRF evaluation masks, while Park/Building use
their own locked test masks. Test masks/reference RGB do not enter reconstruction
or CNN pretraining. Initialization geometry is a separate, preserved input.

Final paper means use the complete four-scene synthetic and eight-scene real
memberships in `PAPER_GROUPS.json`, with equal weight per scene. A partial public
data subset must not be reported as a complete paper group mean. Historical
`group` labels in individual scene manifests are provenance labels, not a
replacement for these paper memberships.

## Attribution and data terms

The code MIT license does not license the datasets. Preserve the attribution
records shipped in `licenses/` and the scene-specific terms in `DATA_RIGHTS.md`.

- Balloons uses NVIDIA Emerald Square, Nicholas Hull, Kate Anderson and Nir Benty,
  ORCA 2017, under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/),
  and CC0 balloon assets. Rendered research derivatives retain attribution,
  noncommercial and share-alike conditions. Source meshes/textures are not included.
- City uses OTOY360studios' Modern City Environment under the
  [Fab Standard License](https://www.fab.com/listings/6e72d76b-9cf9-4391-aa38-69772d666ac4),
  plus Survival Character/Manny animation assets from the author-provided UE
  project. The release supplies generated data, not those source assets; their
  original terms remain applicable.
- Park and Building are author-captured data released for PanoDF reproduction.
  No dataset-wide MIT or other blanket relicensing is asserted.
- OmniLocalRF's eight original scenes remain at the official source. Its code
  MIT notice is not treated as a separate data-redistribution grant.
