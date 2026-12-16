# Provenance and limits

The scientific sources were recovered by SHA-256 matching against the frozen
native-2880 white-background, cosine-weighted experiment snapshot. The main
six scientific files and every retained framework/CUDA source are unchanged.
See `scientific_source_sha256.json` and `run_provenance.json`. The archived
Balloons/Temple ablation Fusion, Features, Robust, Trainer and CosineLosses
sources match the main source hashes.

Release-only changes are portable CLI/path handling, configuration instantiation,
input export and validation, documentation, and CPU verification. The training
wrapper accepts `--run-dir` and validates the archived 1/3/10-direction setting
instead of assuming three directions. It retains the original callback loop,
CUDA synchronization and timing exclusions. Configuration placeholders replace
machine paths; numeric/scientific fields and exact archived frame membership
are preserved. No learning rule or experimental result was changed.

`code/tools/train_fusion.py` deliberately retains its historical max-height=960
argument default. The paper command explicitly supplies **--max-height 1440**;
omitting that flag is not the final paper configuration.

The evaluation kernel is byte-identical to the implementation named in the
archived main-result records:
`de1ed5d4d5194688b96309596838b4fc6cf9d6481c920c9aa8a492a4951851db`.
It requires both mask regions to be nonempty. Its existing finite-PSNR assertion
also rejects perfect-image infinite PSNR; no epsilon or replacement metric has
been introduced. The guard does not silently repair or resize inputs.

Historical GUI imports may print that the GUI is unavailable. The archived
headless configuration disables GUI callbacks; this message by itself is not
training failure.

The original author/runtime lock did not record immutable commits for all
external Python packages. In particular, SAM 2 and fused-ssim upstream revision
IDs remain to be recovered. The archived fused-ssim Python interface is retained
as `SSIM_RUNTIME_SOURCE.py` for compatibility inspection; it is not an alternative
CUDA implementation or an instruction to overwrite the installed package.

CUDA builds/training/rendering have not been rerun on this Mac. See
`VALIDATION.md` for checks actually completed in this release. Packaging/CPU
checks do not constitute reproduction of the paper's metrics.

## Repository completion

The follow-up pass preserves the MIT/third-party updates on public `main`,
adds installation/data/ablation documentation and a read-only standard-bundle
verifier, and simplifies the homepage around the current pipeline. Scientific
sources, existing configuration values, frame lists and the numerical kernel
remain unchanged. Public data scope is the four author-created scenes; original
OmniLocalRF data remain at their official source. See DATA.md for actual access
status and VALIDATION.md for the checks performed.
