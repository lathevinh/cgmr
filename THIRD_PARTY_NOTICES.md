# Third-party provenance and use

## FLARE enhancement modules and weights

Source: <https://github.com/Yu-Yy/FLARE_ENH>.
Frozen commit: `ee735b03669aa0d9e086b50c7d9b1771913a2ba4`.

The source is preserved in `third_party/flare`, including its unmodified
`LICENSE` (Apache 2.0), README, model code and configuration. The upstream README
also states **academic research and educational use only; commercial use is
prohibited**. This repository distributes the official enhancement checkpoints
for academic reproduction and preserves both notices. Do not interpret the
general Apache license as overriding the upstream research-use notice.

Official weight links and SHA-256 hashes are in `models/manifest.json`.
`Prior.ckpt` is required by PriorEnh; it is not an additional recognition arm.
No pose estimator, dense-descriptor checkpoint or full FLARE matching pipeline
is distributed or claimed to be reproduced here.

Our adapter `replication/flare_enhancement.py` adds explicit device selection
while preserving the original paper-run CUDA behavior. Files under
`third_party/flare` are unmodified.

Please cite:

> Pan, Z., Guan, X., Duan, Y., Feng, J., and Zhou, J. Fixed-Length Dense
> Fingerprint Representation With Alignment and Robust Enhancement.
> IEEE Transactions on Information Forensics and Security 21 (2026), 1751-1765.

## NBIS

NBIS 5.0.0: <https://www.nist.gov/services-resources/software/nist-biometric-image-software-nbis>.
The NIST source includes its public-domain and warranty notices; third-party
libraries bundled with NBIS retain their own notices. Download/build the official
archive locally rather than committing its files to this repository.

## Data

FVC, NIST SD302b, BID and MNIST are external inputs. Obtain each from its
publisher under the applicable terms. This repository contains no images,
minutiae templates, participant metadata, or pair-level recognition scores.
The FVC integrity receipt contains only whole-manifest/pair-list checksums,
not per-image records, fingerprint pixels or minutiae.
