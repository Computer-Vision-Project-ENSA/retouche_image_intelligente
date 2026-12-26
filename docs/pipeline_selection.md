# Pipeline selection (CV-31)

**Choice: MobileSAM + LaMa.** If LaMa cannot load or runs out of memory, Telea takes
over. These are already the defaults in `ml/configs/pipeline.yaml`.

## Results

50 LVIS photos (`ml/benchmark/golden_set.json`), Tesla T4 GPU. LPIPS: test B, where the
true background is known, lower is better. Human score: test A with a box, 1 to 5, one
rater who did not see the method names. Time: median per photo, with a box.

| Method | LPIPS, box | LPIPS, click | Human score | Time | GPU memory |
|---|---|---|---|---|---|
| Do nothing | 0.403 | 0.403 | not rated | - | - |
| MobileSAM + Telea | 0.280 | 0.307 | 1.78 | 0.08 s | 0.3 GB |
| **MobileSAM + LaMa** | **0.139** | 0.176 | 3.62 | 0.26 s | 0.5 GB |
| MobileSAM + Stable Diffusion 1.5 | 0.176 | 0.215 | 3.28 | 4.6 s | 3.2 GB |
| SAM 2 + LaMa | **0.139** | **0.174** | **3.74** | 0.34 s | 0.8 GB |

On a laptop CPU (Intel i5-10310U): Telea 1.8 s, MobileSAM + LaMa 6.1 s, SAM 2 + LaMa
6.8 s. Stable Diffusion was not run on CPU. All the averages are in
`results/evaluation_summary.csv`.

## The rule, fixed before the results

1. **At most 8 GB of GPU memory.** All methods pass.
2. **Best mean LPIPS on test B.** MobileSAM + LaMa with a box, SAM 2 + LaMa with a click.
   On the mean of both, SAM 2 + LaMa is first (0.1565 against 0.1574).
3. **A faster method wins if the difference is not significant** (paired Wilcoxon,
   p >= 0.05). MobileSAM + LaMa is faster than SAM 2 + LaMa, and p = 0.55 (box alone
   0.29, click alone 0.43). Telea is faster still, but clearly worse (p < 0.001).
4. **CPU fallback without weights: Telea.** This is only the inpainting step: MobileSAM
   still needs its 40 MB weight file to find the object.

The choice is the same with the box, the click or both. To check it:
`python ml/benchmark/select_pipeline.py` (needs the per-photo results, which are not in
the repo: run `run_benchmark.py` first).

## Results by object size

LPIPS with a box, by size of the pasted object. In brackets: human score, by size of the
real object.

| Size | Telea | LaMa | Stable Diffusion | SAM 2 + LaMa |
|---|---|---|---|---|
| Small (10) | 0.276 (1.9) | 0.142 (4.2) | 0.211 (3.4) | 0.146 (4.2) |
| Medium (20) | 0.268 (2.0) | 0.133 (3.8) | 0.174 (3.3) | 0.135 (4.0) |
| Large (20) | 0.294 (1.5) | 0.143 (3.2) | 0.163 (3.3) | 0.141 (3.3) |

The counts in brackets are for real objects. Large objects are the weak point of LaMa
for the human rater: there, Stable Diffusion is as good.

## Two examples

**Success: a cake.** The mask is complete and LaMa rebuilds the tray (human score 5).

![Cake removed](../results/gallery/A_box_377368.jpg)

**Failure: a skateboard.** MobileSAM misses the wheels and a part of the board, so they
stay in the photo (human score 2). The error comes from the mask, not from LaMa.

![Skateboard partly removed](../results/gallery/A_box_492362.jpg)

Photos: COCO 377368 (CC BY 2.0) and 492362 (CC BY-SA 2.0), modified. Authors: see
`flickr_url` in `golden_set.json`.

## Licences

Read on each project page on 26 December 2026.

| Model | Licence |
|---|---|
| [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) | Apache 2.0 |
| [SAM 2.1 tiny](https://github.com/facebookresearch/sam2) | Apache 2.0, weights included |
| [LaMa](https://github.com/advimman/lama), [file used](https://github.com/enesmsahin/simple-lama-inpainting) | Apache 2.0 for both repositories; no separate licence is given for the weights |
| [Stable Diffusion 1.5 inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | CreativeML OpenRAIL-M: some uses are forbidden |
| [Telea (OpenCV)](https://github.com/opencv/opencv) | Apache 2.0 |

## Limits

- Pasted objects (test B) have no shadow and sharper edges than real ones, so they are
  easier to find. Shadows of real objects are not removed by any method.
- "Not significant" does not mean "equal": 50 photos cannot show a small difference.
- **One person gave the human scores.** They agree that Telea is the worst. The gap
  between MobileSAM + LaMa and Stable Diffusion is not significant for them (p = 0.075),
  while it is for LPIPS (p < 0.001).
- With a click on real objects, SAM 2 finds better masks (IoU 0.738 against 0.680,
  p = 0.09). If most users click, test it again with more photos.
- One Stable Diffusion result of 200 was blocked by its safety filter and is not in the
  averages.
