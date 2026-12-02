# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/KERMT-LICENSE-Apache-2.0.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| KERMT (NVIDIA-Digital-Bio/KERMT) | Apache-2.0; `task/*.py` also carry a Tencent AI Lab MIT notice in their headers | https://github.com/NVIDIA-Digital-Bio/KERMT | vendored; licence text in `third_party/KERMT-LICENSE-Apache-2.0.txt` |
| NV-KERMT-70M-v2 weights (nvidia/NV-KERMT-70M-v2 @ 7df5eb31) | NVIDIA Open Model License | https://huggingface.co/nvidia/NV-KERMT-70M-v2 | not in this repository; the Dockerfile keeps the licence text beside the weights and writes a NOTICE saying "Licensed by NVIDIA Corporation under the NVIDIA Open Model License" |
