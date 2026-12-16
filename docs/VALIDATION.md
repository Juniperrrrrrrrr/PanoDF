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
weights. The exact historical SAM 2 and fused-ssim upstream revisions and public
data/model URLs remain to be supplied. Do not interpret the CPU checks as proof
that an arbitrary newer dependency revision is compatible.
