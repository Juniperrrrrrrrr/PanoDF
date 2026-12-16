# Direction ablations

The archived scene pair is Balloons (`emerald_crossing_balloon_groups`) and Temple
(`temple`). The repository contains one- and ten-direction configurations for each;
its main configurations provide the three-direction reference. These runs reuse
exactly the same scene inputs, initialization and reconstruction/CNN split lists.
No separate copy of the input images is needed for each direction count.

`Fusion.rotations()` uses identity, Rx(90°) and Rz(90°) for three directions. Ten
uses the archived ordered sequence: the three base matrices composed with yaw
angles 0, pi/4, pi/8 and 3pi/8, then truncated to ten. Thus its first three matrices
are exactly the three-direction set. This is a fixed stored construction, not a
new random sampling of ten directions.

## One direction and position encoding

Both archived one-direction YAML files set `PANO_POSITION_ENCODING: true`.
The score network still receives the eight-channel encoding. However, with a
single branch its orientation softmax is

`w_1 = exp(a_1) / exp(a_1) = 1`.

Consequently, the fused output is the normalized single aligned feature; changing
the score or PE values cannot change that output for finite scores. The derivative
of this singleton softmax with respect to its score is zero. This is **functional
PE invariance at the fused output**, not an archived experiment with the PE flag
switched off. The configurations and reported results have not been changed.

If a manuscript labels the row “1 (without PE)”, it should clarify this functional
meaning, or describe it as “1 direction”. It should not claim that the archived
configuration explicitly disabled the encoding. The authoritative latest
manuscript is not part of this code repository; that exact sentence remains for
the authors to check in their submission copy.

`tests/check_release.py` checks the archived orientation membership and the
singleton-branch invariance. These are CPU mathematical checks, not new training
experiments or replacements for the paper results.
