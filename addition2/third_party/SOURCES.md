# Source provenance

The source lists in `configs/integer.json` specify the retained integer designs. Source checksums are recorded in `configs/sources.sha256.json`. `configs/mx.json` records the exact source selection and parameters used in the hardware replay. Original notices and upstream licenses are retained where present; no blanket license is assigned to third-party designs.

| Component | Provenance |
|---|---|
| LHAM1 / LHAM2 | Independent reconstruction corresponding to the selected paper configurations; not official author RTL |
| FABM | Yi Guo et al., signed approximate multiplier implementation; native signed core, original notices retained |
| MX | https://github.com/accl-kaust/mx-systolic-fpga ; original Exact/BF16 cores with external wrappers |
| ApproxFlow / LeNet | https://github.com/FDU-ME-ARC/ApproxFlow ; pinned upstream source/data is carried in the bundled model archive under `weights/` |

The published source identity manifest distinguishes packaging/comment changes from the archived original source hashes. The original research directory and all measurements are archived outside this release directory.

The retained projects and their papers are in `third_party/lham`, `third_party/fabm` and `third_party/mx`.

Retained upstream revisions:

- FABM: `86d94d1286286d2ab7be2dc78910b02ec00feaeb`.
- MX: `aa176a3cf599d3af6bc278db9070c415aa506188`.
