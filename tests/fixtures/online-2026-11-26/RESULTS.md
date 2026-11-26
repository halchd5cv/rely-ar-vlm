# Recognition results

Run on 2026-11-26 with the current quantized CLIP ViT-B/32 model and the
thresholds in `product_vision.py`.

| File | Expected | Result | Outcome |
|---|---|---|---|
| `01-top.jpg` | `top` | rejected | Fail |
| `02-pants.jpg` | `pants` | `pants` | Pass |
| `03-shoe.jpg` | `shoe` | `shoe` | Pass |
| `04-earrings.jpg` | `earrings` | rejected | Fail |
| `05-necklace.jpg` | `necklace` | `necklace` | Pass |
| `06-ring.jpg` | `ring` | `ring` | Pass |
| `07-glasses.jpg` | `glasses` | `glasses` | Pass |
| `08-other-backpack.jpg` | `other` | rejected | Pass |
| `09-other-mug.jpg` | `other` | rejected | Pass |
| `10-other-banana.jpg` | `other` | rejected | Pass |

Accuracy was 8/10. All three unsupported products were rejected. The two
failures were false rejections rather than incorrect accepted categories.
The top sample is a white shirt on a nearly white background. The earrings
sample is an unusually tight museum photograph of one ornate drop earring.

The first model inference took about 949 ms after model initialization. Warm
inferences in this run took about 20-81 ms per image. This small curated set is
useful for regression testing and failure discovery, but it is not large or
independent enough to estimate production accuracy.

Run again with:

```powershell
.venv\Scripts\python.exe tests\evaluate_online_samples.py
```
