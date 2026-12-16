# Validation performed for this release

Completed on macOS, 2026-12-16:

- Recovered the scientific framework/CUDA sources by SHA-256 comparison with
  the actual frozen native-2880 white cos-weighted run. All retained scientific
  files match. Archived Balloons/Temple ablation source hashes match the main
  fusion implementation.
- Parsed all twelve main and four ablation configurations; checked white
  background, 2880 input policy, 30,000 reconstruction steps, seed 42 and
  densification 10,000–20,000.
- Checked exact frame membership and disjoint CNN fit/validation/test sets for
  all sixteen configs; no split was regenerated.
- Imported the fusion and loss-reduction modules on CPU; checked 27,009 CNN
  parameters, 8-channel positional encoding, archived rotation matrices,
  orientation-softmax normalization and full-grid cosine reduction.
- Executed the README input-export and guarded metric-manifest validation
  commands against the retained Lone Monk bundle (all test references/masks).
  Checked configuration instantiation using a clearly marked temporary path
  fixture for the unavailable SAM 2 checkpoint; no model was loaded from it.
- Compiled all Python files for syntax and checked documented CLI help.
- Ran the unchanged evaluation kernel on one existing archived Lone Monk test
  frame in a separate temporary verification directory. Input/render/GT/mask
  hashes matched the archived frame, and all six regional/full PSNR/SSIM values
  matched its existing result exactly (maximum absolute difference 0). This did
  not change or publish a new paper result.

CPU validation used the installed Mac Python 3.13.9 / PyTorch 2.14.1 runtime,
not the Linux CUDA paper runtime. It is a packaging/math check, not a replacement
runtime claim.

Not performed in this release:

- Building or importing the CUDA extensions on this Mac.
- CUDA SAM 2 forward/backward, fusion training, reconstruction, or checkpoint
  rendering from a freshly installed Linux environment.
- A complete paper metric rerun or reproduction of all training results.

These steps require the documented Linux/CUDA environment and external data/base
weights. The exact historical SAM 2 and fused-ssim upstream revisions remain
unrecovered. Scene checkpoints are not distributed; data availability is
tracked separately in DATA.md. Do not interpret the CPU checks as proof
that an arbitrary newer dependency revision is compatible.

## Repository/data completion checks (2026-12-16)

The completion pass started from public `main` commit `2f57063`, preserving the
MIT license and the author's third-party notice updates.

- Located the physical standard archive and compared all twelve scene input names
  and recorded image checksums with the previously SHA-verified server archive.
  All archived initialization files also match this repository's paper manifests,
  including Building's required geometry. No new geometry/splits were generated.
- Read and checked every selected core source file: 2,045 files, 1,586 disturbed
  observations, 163 test references and 163 test masks across the twelve scenes.
  Verified SHA-256, native 2880×1440 image dimensions, binary masks and exact
  reconstruction/CNN fit/validation/test membership. Source files were not modified.
- Prepared per-scene ZIP files and verified their CRCs/SHA-256. The core is
  4,644,053,918 bytes before ZIP packaging. Native depth/raw capture and caches
  were omitted because the documented entry points use the preserved initial clouds.
- Following the author's publication decision, selected City/Balloons/Park/Building
  for public upload and retained the other eight verified packages locally.
  The four-scene public core contains 749 files, 586 observations, 59 test
  references and 59 masks. Actually extracted its ZIPs into a clean directory and
  verified the extracted data with `tools/verify_dataset.py`.
- Ran physical input export and `prepare_run.py` for Balloons using output paths
  containing spaces. All 200 image copies, archived geometry and 180/20 split
  passed. The base-checkpoint path was an explicit temporary fixture only;
  no checkpoint was loaded and no training was started.
- Exercised `make_metric_manifest.py` and `evaluate_guarded.py --validate-only`
  against all four extracted public scenes and their existing paper render sets.
  Exact test membership and render/GT/mask hashes/dimensions passed. This was
  input validation; no new numerical metrics or experiment results were published.
- Re-ran `tests/check_release.py`. Frozen scientific sources/kernel, sixteen
  configurations/splits, architecture, rotation matrices and area reductions pass.
  Added a nontrivial singleton-branch test: PE changes score values, while the
  fused output remains identical and gate gradients are zero. No learned model
  was retrained or changed.
- Checked documented CLI help, all Python syntax, installation shell syntax and
  README shell blocks. CPU used Python 3.13.9/PyTorch 2.14.1 on macOS, with no CUDA.

The saved server file inventory lists `sam_2-1.0.dist-info` and
`fused_ssim-1.0.0.dist-info` in the preserved paper runtime. A read-only attempt to
retrieve their installation provenance through the stopped-space web file API
was blocked by a browser automation timeout. No source `.git` record for these
packages was found in the retained inventory. These facts do not establish their
historical upstream commit IDs; the source revision gap in INSTALL.md remains.
No paid compute space was reopened to change the environment or rerun training.

Upload and anonymous-access verification are separate from these local checks;
current public availability is stated in DATA.md. Do not infer successful public
hosting from local ZIP/data validation.

## Public hosting checks (2026-12-16)

All four author-created scene ZIPs, metadata, README, index and checksum list
were actually uploaded to the dedicated Drive folder with anyone-with-link
viewer access. A new empty-cookie session listed all eight files anonymously
and confirmed their exact original byte sizes. README, index, SHA256SUMS,
metadata and the complete Building ZIP were anonymously downloaded and
SHA-256 matched. For City/Balloons/Park, the public download Content-Length and
a 64 KiB prefix matched; a full remote SHA download of these three is not claimed.
The verified IDs, package hashes, byte sizes and scope are in DATA_PACKAGES.json.
No permission on another Drive directory was changed.
