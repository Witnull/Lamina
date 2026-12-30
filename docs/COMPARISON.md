# Lamina and llama.cpp on one PC

Every model Lamina runs, on the PC it is developed on: an RTX 3090, an RTX 5070 Ti and a second RTX 3090. Both engines were
measured on 28 to 30 December 2026 with the same requests, Lamina at 8aec9361e (some models at d300846b7, whose code for them
is the same) and mainline llama.cpp at build 13729 (a7309679f, 2026-12-27). An [older comparison with Strata](#strata), the
engine Lamina grew from, is at the end of Flash-Next's section.

## In short

Lamina's speed over llama.cpp's, each request against the faster of llama.cpp's runs with and without drafts. Answers are
code, thinking and those after long prompts, edits quote their prompt, long prompts have 16K to 131K tokens.

<!-- matrix:summary -->
| Model | GPUs | Answers | Edits | Long prompts |
|---|---|---|---|---|
| Qwen3.8-Flash-Next IQ3_S | three | 1.8-2.5x | 3.3x | 1.5-2.5x |
|  | RTX 3090 | 3.1-4.5x | 4.9x | 3.1-3.2x |
| Qwen3.8-Flash-Next UD-Q4_K_XL | three | 2.9-3.5x | 4.1x | 3.0-4.3x |
|  | RTX 3090 | 3.4-4.2x | 4.9x | 2.6-2.7x |
| Qwen4-35B-A3B UD-Q4_K_XL | three | 1.4-1.6x | 1.8x | 1.1-1.6x |
| Qwen3.6-35B-A3B UD-Q4_K_XL | two | 1.6-1.9x | 2.6x | 0.8-0.9x |
|  | RTX 3090 | 1.5-1.7x | 2.3x | 1.2x |
| Qwen3.8-27B UD-Q6_K_M | two | 1.4-1.7x | 1.5x | 1.0x |
| Hy4-flash Q4_K_M | three | 5.0-5.6x | 6.5x | 5.1-10.3x |
| Hy4.1-flash Q4_K_M | three | 2.6-3.5x | 3.6x | 3.5-3.7x |
| Inkling 2 Mini UD-IQ4_XS | RTX 3090 | 1.4-2.0x | 2.1x | 1.5-1.7x |
| Gemma 4 E2B QAT | RTX 3090 | 1.3-1.6x | 2.1x | 0.6x |
| Gemma 4 E4B QAT | RTX 3090 | 1.2-1.3x | 2.2x | 0.7-0.8x |
| Gemma 4 12B QAT | RTX 3090 | 1.2-1.4x | 1.9x | 1.1x |
| Gemma 4 26B-A4B QAT | RTX 3090 | 1.3-1.4x | 2.0x | 1.3x |
| Gemma 4 31B QAT | RTX 3090 | 1.2-1.4x | 1.7x | 1.1x |
| Mistral 5 Nano MXFP4_MOE | three | 2.3-2.5x | 4.1x | 3.1-3.6x |
| Mistral 5 Nano GSQ-RCO IQ3_S | three | 2.4-2.5x | 3.8x | 2.9-3.5x |
<!-- /matrix:summary -->

- The lead is largest where experts lie in RAM (Flash-Next's UD-Q4_K_XL, Hy4-flash and Hy4.1-flash) and on edits, by prompt
  lookup. llama.cpp reads prompts faster on Gemma 4 E2B and E4B and, without drafts, on Qwen3.6-35B-A3B over two GPUs.
- The prompt of a follow-up turn after 16K tokens takes 0.06-0.22 s in Lamina, 0.10-0.63 s in llama.cpp and 3-5 s on
  Hy4.1-flash.
- Sampled at the configs' settings Lamina is up to 10% slower than greedy, because fewer drafts pass.
- Both engines rank the same token first at 95-100% of the positions, about as often as llama.cpp's CPU and CUDA backends do.

## The PC, the engines and the requests

- **PC:** Ryzen 7 9700X (8 cores), 160 GB DDR5-5600 (2 x 32 + 2 x 48 GB), Windows 11. The main RTX 3090 (24 GB) is on PCIe 4.0
  x4, the RTX 5070 Ti (16 GB, it also draws the desktop) on PCIe 5.0 x16, the other RTX 3090 on PCIe 4.0 x4 through the
  chipset. Each card's power limit is 250 W.
- **Lamina** runs this PC's configs ([examples](../examples/README.md)), some of whose settings were measured for these cards
  and links: a prompt's stages over two GPUs (`--prompt-split`), the experts' places in the RAM (`--arena-place`), clock
  locks. On another machine they need [measuring again](PARAMETERS.md#prompts).
- **llama.cpp** runs on the same cards with flash attention and, model by model, the placement that was fastest here: every
  layer on the cards where they fit, else `--fit`'s placement or its cache of experts in VRAM (`--moe-cache-fit`). The
  micro-batch is 2,048 tokens unless a section says otherwise. Three settings matter more than the rest:
  - The order of the cards. The first computes the prompts' experts that lie in RAM: with the RTX 5070 Ti there, on the
    fastest link, Flash-Next's UD-Q4_K_XL reads prompts 2.4 times as fast as with the RTX 3090. Only Qwen3.6 runs with the
    RTX 3090 first.
  - A drafter in a file of its own is on the last card alone (`--device-draft`), the main RTX 3090, where it drafts 1.1 to 4
    times as fast as spread over the cards, the default.
  - Experts at fixed places in RAM are pinned (`--load-mode none`). Mapped from the file, the default, Hy4-flash's 16K prompt
    takes 1.5 to 2.5 times as long. The cache of experts pins them itself.
- **Drafts**: both engines draft with the model's MTP block or the drafter named, llama.cpp up to 3 tokens a pass unless a
  section says otherwise. Lamina also looks up repeated text in the prompt and the answer (prompt lookup), which its columns
  without drafts keep.
- **Engram tables** (Flash-Next, Qwen4, Hy4) lie on the NVMe drive. Lamina reads their rows from it while it runs. llama.cpp
  does so for Hy4.1 and holds Flash-Next's and Qwen4's in RAM, where it is faster.
- **Requests**: greedy, one at a time, through each server's OpenAI API. Prompts are read whole: the prompt caches are off,
  but for the follow-up turn. Each figure is one run, except that Lamina's for Flash-Next and Qwen4 are medians of three
  starts: they read experts from RAM, whose speed differs from start to start.
  - Code: a function that parses an INI file, up to 300 tokens, the first request after a start. llama.cpp's speed on it
    varies by up to 45% from run to run.
  - Thinking: an LRU cache with tests, thinking on, up to 3,000 tokens.
  - Edit: a Python module returned with a class renamed, 2,400 tokens that mostly quote the prompt.
  - Long prompts: llama.cpp's sources and a question, up to 400 tokens of answer.
  - Follow-up turn: the 16K prompt, its answer and a new question of about 30 tokens.
- **Their order**: Flash-Next, Qwen4 and the 27B get the long prompts in a row, then thinking and the edit. The other models
  get another request between two long prompts. Where some experts stay in RAM the order matters, because Lamina keeps the
  ones the last requests used on the cards: UD-Q4_K_XL answers its 131K prompt at 148 tokens per second after the other long
  prompts, at 108-115 right after the edit.

**All speeds are tokens per second.** The engines write their own texts, which part at the first near tie, so an answer's
speed varies by about 5% from its text alone, and more with drafts. Single runs do not settle a difference of a few percent.
Memory is what the server took with a short conversation open. llama.cpp maps the model file where it does not pin experts,
and its RAM then includes the pages it has read.

## Qwen3.8-Flash-Next

ISTA-DASLab's GSQ-RCO **IQ3_S** (46.8 GiB of experts) and unsloth's **UD-Q4_K_XL** (71.7 GiB), each with a 28.8 GB n-gram
table. Lamina drafts with [its own layer](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP), llama.cpp with
unsloth's Q8_0 MTP head. K and V are 8-bit in both, 4-bit values in Lamina's IQ3_S config. llama.cpp's context is 135,168
tokens, Lamina's 262,144. llama.cpp places IQ3_S over the three GPUs with `--fit` and a micro-batch of 1,024. UD-Q4_K_XL, and
both files on one GPU, run faster on its cache of experts, half of the missing ones computed by the CPU
(`--moe-cache-cpu-share 0.5`).

### IQ3_S

<!-- matrix:iq3_s -->
|  | llama.cpp | llama.cpp, drafts | Lamina | llama.cpp, one RTX 3090 | Lamina, one RTX 3090 |
|---|---|---|---|---|---|
| Code, 28-token prompt | 73.9 | 121.9 | 219.9 | 44.2 | 136.9 |
| Thinking, up to 3,000 tokens | 59.6 | 71.9 | 180.6 | 37.6 | 139.5 |
| Edit: 2.4K-token prompt / answer | 1,258 / 58.4 | 1,185 / 109.2 | 2,218 / 363.8 | 348 / 46.0 | 570 / 224.2 |
| 16K-token prompt / answer after it | 2,469 / 67.9 | 1,686 / 89.5 | 3,803 / 197.5 | 801 / 34.6 | 2,562 / 144.5 |
| 33K-token prompt / answer after it | 2,558 / 62.7 | 1,685 / 95.9 | 4,706 / 198.3 | 811 / 37.4 | 2,607 / 168.2 |
| 66K-token prompt / answer after it | 2,541 / 67.8 | 1,658 / 75.7 | 5,745 / 186.7 | 823 / 34.5 | 2,570 / 143.0 |
| 131K-token prompt / answer after it | 2,408 / 65.2 | 1,566 / 73.9 | 6,091 / 172.4 | 806 / 36.6 | 2,504 / 139.5 |
| Follow-up turn after the 16K prompt, prompt time | 0.26 s | 0.28 s | 0.09 s | - | - |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.6 / 2.6 / 4.0 | 3.5 / 2.4 / 7.5 | 3.7 / 2.6 / 4.0 | 3.5 / 2.2 / 7.5 |
| Start to the API (s) | 41 | 56 | 23 | 54 | 22 |
| VRAM in use: RTX 3090 / RTX 5070 Ti / other RTX 3090 (GiB) | 21.4 / 13.8 / 21.8 | 22.6 / 14.3 / 22.4 | 22.5 / 13.8 / 22.5 | 22.4 / 0.4 / 0.0 | 22.4 / 0.4 / 0.0 |
| RAM taken (GB) | 35 | 38 | 55 | 87 | 52 |
<!-- /matrix:iq3_s -->

### UD-Q4_K_XL

<!-- matrix:ud-q4_k_xl -->
|  | llama.cpp | llama.cpp, drafts | Lamina | llama.cpp, one RTX 3090 | Lamina, one RTX 3090 |
|---|---|---|---|---|---|
| Code, 28-token prompt | 32.7 | 53.7 | 186.2 | 26.6 | 90.6 |
| Thinking, up to 3,000 tokens | 28.1 | 50.1 | 148.3 | 20.1 | 85.2 |
| Edit: 2.4K-token prompt / answer | 745 / 26.7 | 689 / 69.4 | 1,792 / 287.8 | 237 / 26.5 | 306 / 128.8 |
| 16K-token prompt / answer after it | 1,353 / 30.5 | 1,286 / 51.4 | 4,009 / 172.8 | 576 / 20.4 | 1,547 / 77.2 |
| 33K-token prompt / answer after it | 1,381 / 31.1 | 1,308 / 55.4 | 4,772 / 162.6 | 587 / 22.7 | 1,582 / 90.4 |
| 66K-token prompt / answer after it | 1,389 / 30.8 | 1,315 / 47.8 | 5,413 / 152.3 | 594 / 19.7 | 1,553 / 80.7 |
| 131K-token prompt / answer after it | 1,344 / 29.8 | 1,274 / 48.1 | 5,728 / 147.8 | 587 / 18.2 | 1,526 / 74.2 |
| Follow-up turn after the 16K prompt, prompt time | 0.63 s | 0.53 s | 0.10 s | - | - |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.6 / 2.4 / 4.0 | 3.5 / 2.2 / 7.5 | 3.7 / 2.3 / 4.0 | 3.5 / 2.2 / 7.5 |
| Start to the API (s) | 51 | 69 | 30 | 63 | 29 |
| VRAM in use: RTX 3090 / RTX 5070 Ti / other RTX 3090 (GiB) | 19.1 / 14.3 / 19.2 | 22.4 / 13.8 / 18.3 | 22.5 / 13.8 / 22.5 | 22.4 / 0.4 / 0.0 | 22.4 / 0.4 / 0.0 |
| RAM taken (GB) | 115 | 117 | 82 | 114 | 79 |
<!-- /matrix:ud-q4_k_xl -->

Against llama.cpp's faster run of each request, Lamina on three GPUs writes IQ3_S's answers 1.8-2.5x as fast, the edit 3.3x,
and reads the 16K to 131K prompts 1.5-2.5x as fast. With UD-Q4_K_XL, whose experts the cards do not hold, answers come
2.9-3.5x, the edit 4.1x and prompts 3.0-4.3x as fast. On one RTX 3090, with drafts in both, answers come 3.1-4.9x as fast
with either file, prompts 3.1-3.2x with IQ3_S and 2.6-2.7x with UD-Q4_K_XL. llama.cpp's drafts slow its prompts, by a third
on IQ3_S.

### The Gyro files

Agention's Gyro files hold their experts as trellis codes: 24.0 GiB in Gyro-S, 29.9 in Gyro-M and 45.1 in Gyro-L (here Huihui's
abliterated build). Mainline llama.cpp cannot read them. Gyro-S runs on two of the three GPUs, which hold all its experts, and
the others on three. Lamina with this PC's configs:

<!-- matrix:flash-next-files -->
|  | Gyro-S | Gyro-M | Gyro-L | IQ3_S | UD-Q4_K_XL |
|---|---|---|---|---|---|
| Code, 28-token prompt | 213.4 | 208.1 | 202.9 | 219.9 | 186.2 |
| Thinking, up to 3,000 tokens | 153.4 | 153.2 | 153.4 | 180.6 | 148.3 |
| Edit: 2.4K-token prompt / answer | 1,863 / 346.3 | 1,950 / 331.4 | 1,733 / 320.7 | 2,218 / 363.8 | 1,792 / 287.8 |
| 16K-token prompt / answer after it | 4,009 / 184.6 | 4,070 / 168.9 | 3,627 / 178.4 | 3,803 / 197.5 | 4,009 / 172.8 |
| 33K-token prompt / answer after it | 4,346 / 181.1 | 4,590 / 170.3 | 4,432 / 164.4 | 4,706 / 198.3 | 4,772 / 162.6 |
| 66K-token prompt / answer after it | 5,399 / 175.5 | 5,519 / 159.1 | 5,427 / 155.8 | 5,745 / 186.7 | 5,413 / 152.3 |
| 131K-token prompt / answer after it | 5,719 / 160.1 | 5,849 / 166.2 | 5,732 / 151.2 | 6,091 / 172.4 | 5,728 / 147.8 |
| Follow-up turn after the 16K prompt, prompt time | 0.10 s | 0.10 s | 0.10 s | 0.09 s | 0.10 s |
| Tokens a pass: code / thinking / edit | 3.6 / 2.1 / 7.5 | 3.5 / 2.2 / 7.5 | 3.4 / 2.3 / 7.5 | 3.5 / 2.4 / 7.5 | 3.5 / 2.2 / 7.5 |
| Start to the API (s) | 14 | 16 | 20 | 23 | 30 |
| VRAM in use: RTX 3090 / RTX 5070 Ti / other RTX 3090 (GiB) | 22.5 / 13.8 / 0.0 | 22.5 / 13.8 / 22.5 | 22.5 / 13.8 / 22.4 | 22.5 / 13.8 / 22.5 | 22.5 / 13.8 / 22.5 |
| RAM taken (GB) | 29 | 36 | 53 | 55 | 82 |
<!-- /matrix:flash-next-files -->

Generation along each model's reference text, where runs and builds compare on the same tokens, two runs averaged:

<!-- matrix:fixed -->
| Text | Gyro-S (tokens a pass) | Gyro-M (tokens a pass) | Gyro-L (tokens a pass) | IQ3_S (tokens a pass) | UD-Q4_K_XL (tokens a pass) |
|---|---|---|---|---|---|
| code (400 tokens) | 246.1 (4.08) | 209.4 (3.29) | 227.1 (4.04) | 257.5 (4.08) | 185.4 (3.80) |
| thinking (1,200) | 146.9 (1.96) | 139.4 (1.94) | 156.5 (2.25) | 180.7 (2.42) | 146.7 (2.05) |
| after the 16K prompt (400) | 186.0 (2.92) | 170.0 (2.74) | 180.3 (3.05) | 192.0 (2.84) | 161.3 (2.81) |
| edit (2,397) | 360.5 (7.54) | 338.7 (7.54) | 323.5 (7.54) | 374.6 (7.54) | 281.4 (7.54) |
<!-- /matrix:fixed -->

The draft layer was trained on the output of IQ3_S and UD-Q4_K_XL, so on thinking text fewer drafts pass on Gyro-S and Gyro-M.

### The files

llama.cpp's perplexity (build 11116) over 28 chunks of 4,096 tokens of llama.cpp's docs, C++ and Python sources, lower is
better: UD-Q4_K_XL 1.8849, IQ3_S 1.8946.

Each file against UD-Q4_K_XL in Lamina along fixed human text: argmax agreement, KL over the 64 likeliest tokens and the text's
perplexity.

| Text | IQ3_S | Gyro-L, abliterated |
|---|---|---|
| Code, docs, English, mixed languages, an agent's session (4,960 tokens) | 86.7%, 0.150, x1.004 | 88.2%, 0.120, x0.974 |
| Wikipedia in Polish, Finnish, Czech, Hungarian, Turkish, Ukrainian, Korean (6,944) | 88.5%, 0.103, x1.030 | 90.1%, 0.078, x1.019 |

These are distances from another quantization, not from the original weights. Agention's table against Q8_0, on another corpus,
gives UD-Q4_K_XL 0.078, Gyro-L 0.146 (abliterated 0.164), Gyro-M 0.249 and Gyro-S 0.339.

### Strata

[Strata](https://github.com/Niko1221/Strata) 0.1.43.1 (a0116b27) and Lamina, both in October 2026 on the RTX 3090 and the RTX
5070 Ti, before the second RTX 3090. Both have changed since, so compare these columns with each other alone.

| | IQ3_S: Strata, 3090 | both GPUs | Lamina, 3090 | both GPUs | UD-Q4_K_XL: Strata, 3090 | both GPUs | Lamina, 3090 | both GPUs |
|---|---|---|---|---|---|---|---|---|
| Code | 93.0 | 117.1 | 132.6 | 198.7 | 49.3 | 65.5 | 87.5 | 133.3 |
| Thinking | 82.0 | 117.8 | 137.2 | 171.6 | 39.5 | 54.4 | 83.3 | 121.3 |
| Edit | 115.8 | 148.3 | 218.0 | 316.2 | 68.1 | 85.3 | 129.0 | 177.9 |
| 16K-token prompt / answer | 1,172 / 84.3 | 2,308 / 117.6 | 2,160 / 137.3 | 3,119 / 178.7 | 558 / 44.1 | 828 / 58.6 | 1,491 / 79.8 | 3,381 / 141.9 |
| 64K-token prompt / answer | 1,232 / 80.5 | 3,250 / 122.3 | 2,256 / 125.1 | 5,536 / 165.8 | 750 / 42.4 | 1,484 / 63.7 | 1,465 / 73.6 | 5,343 / 126.0 |
| 128K-token prompt / answer | 1,203 / 84.4 | 3,371 / 113.9 | 2,246 / 122.7 | 5,781 / 147.9 | 743 / 41.8 | 1,519 / 59.2 | 1,467 / 72.2 | 5,735 / 127.6 |

Strata skips a missed expert that every token of a window ranks 7th or lower, its default on CUDA. Lamina computes every routed
expert.

## Qwen4-35B-A3B

unsloth's Dynamic v3.5 **UD-Q4_K_XL** (25.1 GB and an 11.5 GB Engram table), with the file's MTP block or
RadixArk's DFlash2 drafter (Q8_0). Lamina's config holds every expert on the three GPUs. llama.cpp runs on the RTX 5070 Ti,
named first, and one RTX 3090, which hold the model, and drafts up to 7 tokens with DFlash2. K and V are 8-bit in both.
llama.cpp needs a DFlash2 file that names the rows it reads (`dflash.target_feature_tap`), so it was given a copy of the
drafter with that key added.

<!-- matrix:qwen4 -->
|  | llama.cpp | llama.cpp, MTP | llama.cpp, DFlash2 | Lamina, MTP | Lamina, DFlash2 |
|---|---|---|---|---|---|
| Code, 39-token prompt | 122.1 | 153.9 | 210.1 | 266.1 | 318.9 |
| Thinking, up to 3,000 tokens | 118.9 | 135.7 | 159.8 | 222.1 | 230.2 |
| Edit: 2.4K-token prompt / answer | 2,958 / 122.4 | 2,934 / 196.2 | 2,846 / 270.6 | 2,218 / 468.0 | 2,796 / 499.7 |
| 16K-token prompt / answer after it | 6,407 / 120.2 | 4,601 / 153.7 | 4,752 / 162.9 | 7,262 / 243.9 | 7,062 / 243.8 |
| 33K-token prompt / answer after it | 6,951 / 118.5 | 4,798 / 153.4 | 4,949 / 146.5 | 8,770 / 226.2 | 8,671 / 223.1 |
| 66K-token prompt / answer after it | 7,236 / 110.4 | 4,740 / 139.5 | 4,954 / 143.8 | 10,057 / 233.1 | 10,060 / 218.4 |
| 131K-token prompt / answer after it | 6,783 / 106.5 | 4,340 / 126.6 | 4,565 / 132.9 | 10,776 / 214.5 | 10,832 / 207.3 |
| Follow-up turn after the 16K prompt, prompt time | 0.14 s | 0.15 s | 0.16 s | 0.07 s | 0.07 s |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.3 / 2.7 / 4.0 | 4.4 / 3.2 / 5.9 | 3.3 / 2.5 / 7.6 | 4.1 / 2.6 / 7.6 |
| Start to the API (s) | 16 | 11 | 12 | 12 | 12 |
| VRAM in use: RTX 3090 / RTX 5070 Ti / other RTX 3090 (GiB) | 16.8 / 11.5 / 0.0 | 19.2 / 11.5 / 0.0 | 19.3 / 11.5 / 0.0 | 22.5 / 13.8 / 22.5 | 22.5 / 13.8 / 22.5 |
| RAM taken (GB) | 32 | 34 | 33 | 25 | 25 |
<!-- /matrix:qwen4 -->

With the faster drafter for each request in both, Lamina writes 1.4-1.8x as fast as llama.cpp. It reads the 16K to 131K prompts
1.1-1.6x as fast as llama.cpp without drafts and 1.5-2.4x as fast as with them. The edit's short prompt is llama.cpp's by 6%. No
drafter is ahead everywhere in Lamina: DFlash2 leads on code, thinking and the edit, the MTP block after the longer prompts.

**UD-IQ4_XS** (20.5 GB, the release before Dynamic v3.5) and **UD-Q8_K_XL** (Dynamic v3.5, 41.7 GB and a 21.8 GB table), with
the MTP block. llama.cpp runs UD-Q8_K_XL on three GPUs.

<!-- matrix:qwen4-files -->
|  | UD-IQ4_XS: llama.cpp | llama.cpp, drafts | Lamina | UD-Q8_K_XL: llama.cpp | llama.cpp, drafts | Lamina |
|---|---|---|---|---|---|---|
| Code, 39-token prompt | 121.8 | 162.3 | 289.8 | 49.8 | 90.8 | 172.4 |
| Thinking, up to 3,000 tokens | 130.6 | 138.9 | 244.2 | 65.3 | 82.5 | 157.3 |
| Edit: 2.4K-token prompt / answer | 2,897 / 127.9 | 2,375 / 199.0 | 3,376 / 531.4 | 1,841 / 76.4 | 1,699 / 119.8 | 3,137 / 299.8 |
| 16K-token prompt / answer after it | 6,192 / 127.8 | 4,633 / 152.2 | 7,317 / 250.2 | 4,772 / 83.6 | 3,510 / 107.4 | 6,440 / 161.8 |
| Follow-up turn after the 16K prompt, prompt time | 0.14 s | 0.16 s | 0.06 s | 0.20 s | 0.18 s | 0.10 s |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.2 / 2.7 / 4.0 | 3.2 / 2.4 / 7.6 | 1.0 / 1.0 / 1.0 | 3.1 / 2.8 / 4.0 | 3.2 / 2.6 / 7.6 |
| Start to the API (s) | 98 | 9 | 98 | 89 | 17 | 85 |
| VRAM in use: RTX 3090 / RTX 5070 Ti / other RTX 3090 (GiB) | 13.6 / 10.5 / 0.0 | 16.0 / 10.5 / 0.0 | 19.6 / 13.7 / 22.5 | 15.0 / 12.3 / 16.7 | 18.5 / 12.3 / 16.7 | 22.5 / 13.8 / 22.4 |
| RAM taken (GB) | 24 | 26 | 20 | 43 | 46 | 38 |
<!-- /matrix:qwen4-files -->

## Qwen3.6-35B-A3B

unsloth's **UD-Q4_K_XL** (22.9 GB) with its MTP block, a context of 65,536 tokens. Two GPUs, the RTX 3090 and the RTX 5070
Ti, hold every expert. On the RTX 3090 alone each engine computes some experts on the CPU. K and V are fp16 in Lamina, 8-bit
in llama.cpp.

<!-- matrix:qwen36 -->
|  | llama.cpp | llama.cpp, drafts | Lamina | llama.cpp, drafts, one RTX 3090 | Lamina, one RTX 3090 |
|---|---|---|---|---|---|
| Code, 28-token prompt | 143.8 | 220.4 | 427.0 | 188.3 | 276.0 |
| Thinking, up to 3,000 tokens | 174.1 | 238.6 | 390.3 | 207.5 | 302.6 |
| Edit: 2.4K-token prompt / answer | 6,225 / 170.1 | 5,726 / 284.9 | 6,648 / 745.5 | 3,640 / 235.3 | 5,266 / 537.4 |
| 16K-token prompt / answer after it | 7,725 / 151.3 | 6,250 / 212.4 | 6,947 / 361.9 | 4,318 / 174.7 | 5,145 / 270.4 |
| 33K-token prompt / answer after it | 7,347 / 135.7 | 5,637 / 185.6 | 6,026 / 326.1 | 3,912 / 155.8 | 4,817 / 264.1 |
| Follow-up turn after the 16K prompt, prompt time | 0.10 s | 0.12 s | 0.12 s | - | - |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.4 / 3.2 / 4.0 | 2.8 / 2.7 / 7.3 | 3.4 / 3.4 / 4.0 | 2.8 / 2.6 / 7.2 |
| Start to the API (s) | 13 | 9 | 15 | 13 | 16 |
| VRAM in use: RTX 3090 / RTX 5070 Ti (GiB) | 14.9 / 9.9 | 14.9 / 12.2 | 13.2 / 12.9 | 21.9 / 0.3 | 22.4 / 0.3 |
| RAM taken (GB) | 25 | 27 | 1 | 4 | 2 |
<!-- /matrix:qwen36 -->

On two GPUs Lamina's answers come 1.6-2.6x as fast as llama.cpp's. llama.cpp without drafts reads the long prompts 11-22%
faster than Lamina, with drafts 6-10% slower. On one RTX 3090, with drafts in both, Lamina's answers come 1.5-2.3x and its
prompts 1.2-1.4x as fast.

## Qwen3.8-27B

unsloth's **UD-Q6_K_M** (23.1 GB), a dense model, at its full 262,144 tokens with 8-bit K and V on the RTX 5070 Ti and the
RTX 3090. Both engines draft with its MTP block, Lamina up to 7 tokens while their joint probability stays above 0.3,
llama.cpp up to 8. llama.cpp splits the layers 2:3 over the RTX 5070 Ti and the RTX 3090, with a micro-batch of 1,024, or 256
with drafts.

<!-- matrix:qwen38-27b -->
|  | llama.cpp | llama.cpp, drafts | Lamina |
|---|---|---|---|
| Code, 28-token prompt | 35.4 | 89.4 | 126.8 |
| Thinking, up to 3,000 tokens | 35.2 | 48.3 | 68.7 |
| Edit: 2.4K-token prompt / answer | 1,503 / 34.8 | 1,609 / 141.8 | 2,016 / 215.2 |
| 16K-token prompt / answer after it | 2,009 / 32.9 | 1,692 / 70.0 | 2,039 / 95.6 |
| 33K-token prompt / answer after it | 1,921 / 30.7 | 1,557 / 61.2 | 1,881 / 88.6 |
| 66K-token prompt / answer after it | 1,664 / 25.9 | 1,320 / 49.5 | 1,632 / 82.7 |
| 131K-token prompt / answer after it | 1,288 / 20.6 | 1,007 / 37.3 | 1,270 / 65.0 |
| Follow-up turn after the 16K prompt, prompt time | 0.25 s | 0.27 s | 0.07 s |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 5.1 / 2.9 / 8.7 | 5.1 / 2.4 / 7.9 |
| Start to the API (s) | 49 | 8 | 49 |
| VRAM in use: RTX 3090 / RTX 5070 Ti (GiB) | 21.5 / 14.8 | 21.7 / 13.1 | 22.1 / 13.5 |
| RAM taken (GB) | 33 | 33 | 2 |
<!-- /matrix:qwen38-27b -->

Lamina's answers come 1.4-1.7x as fast. Both read long prompts at the same speed when llama.cpp does not draft. With drafts
Lamina reads them 1.2-1.3x as fast.

## Hy4-flash and Hy4.1-flash

Tencent's models: 42 layers, 512 routed experts a layer, about 83 GiB of them in Q4_K_M, over the three GPUs and the RAM.
Lamina drafts with Tencent's DFly2 and DFly2.1. llama.cpp has no drafter for them. AngelSlim's files have an FP8 Engram table
that mainline llama.cpp refuses, so Hy4-flash runs on the build of its pull request (#32517, build 12473), which has no cache
of experts: the RTX 5070 Ti runs the dense layers, the experts of 22 layers lie on the cards and the others in RAM. Its
context is 72,000 tokens, Lamina's 524,288.

<!-- matrix:hy4 -->
|  | Hy4-flash: llama.cpp | Lamina | Hy4.1-flash, AngelSlim's Q4_K_M: Lamina | Xylolabs' Q4_K_M: llama.cpp | Lamina | Xylolabs' IQ3_S: llama.cpp | Lamina |
|---|---|---|---|---|---|---|---|
| Code, 41-token prompt | 10.7 | 53.0 | 48.4 | 19.9 | 53.2 | 24.8 | 82.7 |
| Thinking, up to 3,000 tokens | 9.5 | 51.4 | 50.5 | 19.6 | 50.8 | 22.5 | 61.9 |
| Edit: 2.3K-token prompt / answer | 452 / 9.5 | 1,361 / 61.7 | 1,375 / 67.7 | 380 / 18.5 | 1,306 / 67.2 | 565 / 24.1 | 1,573 / 112.8 |
| 16K-token prompt / answer after it | 414 / 9.4 | 2,112 / 50.1 | 2,125 / 50.2 | 579 / 16.9 | 2,118 / 48.0 | 670 / 21.8 | 2,269 / 75.9 |
| 65K-token prompt / answer after it | 209 / 8.7 | 2,162 / 48.3 | 2,154 / 52.5 | 604 / 14.1 | 2,130 / 49.6 | 670 / 17.3 | 2,279 / 71.0 |
| Follow-up turn after the 16K prompt, prompt time | - | 0.22 s | 0.21 s | 4.66 s | 0.22 s | 3.20 s | 0.16 s |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.4 / 2.2 / 6.9 | 2.9 / 2.3 / 6.8 | 1.0 / 1.0 / 1.0 | 3.8 / 2.4 / 6.9 | 1.0 / 1.0 / 1.0 | 3.7 / 2.3 / 6.9 |
| Start to the API (s) | 219 | 205 | 204 | 201 | 204 | 163 | 148 |
| VRAM in use: RTX 3090 / RTX 5070 Ti / other RTX 3090 (GiB) | 20.7 / 15.2 / 21.6 | 22.4 / 14.0 / 21.7 | 22.5 / 14.0 / 21.7 | 18.6 / 14.4 / 18.1 | 22.4 / 14.0 / 21.7 | 18.6 / 14.4 / 18.1 | 22.5 / 14.0 / 21.9 |
| RAM taken (GB) | 58 | 93 | 93 | 102 | 93 | 76 | 70 |
<!-- /matrix:hy4 -->

Hy4.1-flash's answers come 2.6-3.6x as fast in Lamina with Xylolabs' Q4_K_M and 2.8-4.7x with its IQ3_S, long prompts
3.5-3.7x and 3.4x. Against the pull request's build Hy4-flash's answers come 5.0-6.5x and its long prompts 5.1-10.3x as fast.

## Inkling 2 Mini

unsloth's **UD-IQ4_XS** (15.7 GB): 24 layers, 12 of them run three times a token. Both engines draft with the model's DSpark
drafter, Lamina up to 7 tokens while their joint probability stays at 0.5. The whole model is on one RTX 3090, K and V 8-bit,
llama.cpp's context 98,304 tokens. The last column is this PC's config: the looped layers on the RTX 5070 Ti, older cells on
the other RTX 3090 and K and V in fp16.

<!-- matrix:inkling -->
|  | llama.cpp | llama.cpp, 3 drafts | llama.cpp, 7 drafts | Lamina, no drafts | Lamina | Lamina, three GPUs |
|---|---|---|---|---|---|---|
| Code, 31-token prompt | 92.1 | 106.0 | 70.7 | 124.4 | 151.1 | 191.0 |
| Thinking, up to 3,000 tokens | 87.3 | 111.7 | 80.0 | 129.8 | 184.0 | 232.2 |
| Edit: 2.9K-token prompt / answer | 2,116 / 83.7 | 2,127 / 150.1 | 2,124 / 172.5 | 3,699 / 318.2 | 3,694 / 363.2 | 5,076 / 437.9 |
| 21K-token prompt / answer after it | 2,215 / 77.6 | 2,205 / 122.8 | 2,207 / 134.7 | 3,434 / 116.7 | 3,430 / 248.6 | 5,724 / 318.3 |
| 86K-token prompt / answer after it | 1,688 / 61.0 | 1,680 / 82.7 | 1,679 / 68.4 | 2,894 / 83.8 | 2,889 / 161.9 | 4,786 / 196.1 |
| Follow-up turn after the 16K prompt, prompt time | 0.24 s | - | - | - | - | 0.06 s |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 2.5 / 2.8 / 3.9 | 2.8 / 3.3 / 7.5 | 1.0 / 1.1 / 4.8 | 2.1 / 2.7 / 7.6 | 2.2 / 3.0 / 7.6 |
| Start to the API (s) | 35 | 8 | 7 | 36 | 35 | 36 |
| VRAM in use: RTX 3090 / RTX 5070 Ti (GiB) | 18.5 / 0.3 | 20.4 / 0.3 | 20.4 / 0.3 | 19.1 / 0.4 | 20.1 / 0.4 | 12.9 / 10.1 |
| RAM taken (GB) | 20 | 21 | 21 | 1 | 1 | 3 |
<!-- /matrix:inkling -->

On one RTX 3090, with drafts in both, Lamina's answers come 1.4-2.1x and its prompts 1.5-1.7x as fast as llama.cpp's faster
run, over the three GPUs 1.8-2.5x and 2.4-2.8x. Without drafts answers come 1.35-1.5x as fast. The edit is faster still, by
prompt lookup.

On a 16 GB card, which the model does not fit beside its context: the RTX 5070 Ti, experts in RAM where the card has no room.
llama.cpp by `--fit`, then with its cache of experts (`--moe-cache-fit`), without and with drafts:

<!-- matrix:inkling-16gb -->
|  | llama.cpp | llama.cpp, expert cache | llama.cpp, expert cache, 3 drafts | Lamina |
|---|---|---|---|---|
| Code, 31-token prompt | 80.0 | 92.4 | 112.2 | 182.0 |
| Thinking, up to 3,000 tokens | 78.2 | 91.4 | 130.7 | 220.2 |
| Edit: 2.9K-token prompt / answer | 3,213 / 76.5 | 2,455 / 86.3 | 2,397 / 169.3 | 3,837 / 291.1 |
| 21K-token prompt / answer after it | 3,442 / 73.0 | 2,669 / 74.9 | 2,716 / 127.5 | 4,447 / 231.8 |
| 86K-token prompt / answer after it | - | - | - | 3,967 / 144.3 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 2.4 / 2.7 / 3.9 | 2.6 / 3.0 / 7.6 |
<!-- /matrix:inkling-16gb -->

unsloth's UD-Q4_K_XL and Lucebox's Mini-Fast IQ4_NL, a variant that thinks less, on one RTX 3090 with drafts (llama.cpp up to
3):

<!-- matrix:inkling-files -->
|  | UD-Q4_K_XL: llama.cpp | Lamina | Mini-Fast IQ4_NL: llama.cpp | Lamina |
|---|---|---|---|---|
| Code, 31-token prompt | 106.7 | 161.4 | 113.3 | 167.4 |
| Thinking, up to 3,000 tokens | 111.2 | 195.7 | 139.7 | 217.8 |
| Edit: 2.9K-token prompt / answer | 2,116 / 146.3 | 3,699 / 363.1 | 2,384 / 163.8 | 3,986 / 340.1 |
| 21K-token prompt / answer after it | 2,235 / 129.7 | 3,442 / 244.6 | 2,446 / 118.6 | 3,795 / 183.2 |
| 86K-token prompt / answer after it | 1,687 / 86.7 | 2,885 / 168.1 | 1,821 / 95.5 | 3,111 / 182.0 |
| Tokens a pass: code / thinking / edit | 2.6 / 2.8 / 3.9 | 2.2 / 3.0 / 7.6 | 2.5 / 3.1 / 3.9 | 2.8 / 3.9 / 7.3 |
<!-- /matrix:inkling-files -->

## Gemma 4

unsloth's QAT files (UD-Q4_K_XL, Q4_0 weights), each on one RTX 3090, with the repository's MTP drafter, up to 3 drafts in
both engines. K and V are fp16. llama.cpp's context is 98,304 tokens, the 31B's 65,536, and Lamina's what the card holds.
llama.cpp's micro-batch for the 31B is 1,024.

### E2B

<!-- matrix:gemma4-e2b -->
|  | llama.cpp | llama.cpp, drafts | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Code, 26-token prompt | 263.0 | 407.4 | 292.4 | 572.0 |
| Thinking, up to 3,000 tokens | 257.1 | 378.3 | 284.9 | 497.6 |
| Edit: 2.6K-token prompt / answer | 19,363 / 250.0 | 19,165 / 485.7 | 14,807 / 952.3 | 15,151 / 1,018.0 |
| 20K-token prompt / answer after it | 20,490 / 225.0 | 20,455 / 289.5 | 11,676 / 271.9 | 11,867 / 452.5 |
| 78K-token prompt / answer after it | 11,037 / 181.8 | 11,022 / 227.6 | 6,439 / 203.6 | 6,440 / 335.8 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.0 / 2.9 / 3.9 | 1.0 / 1.0 / 6.3 | 3.0 / 2.7 / 7.6 |
<!-- /matrix:gemma4-e2b -->

### E4B

<!-- matrix:gemma4-e4b -->
|  | llama.cpp | llama.cpp, drafts | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Code, 26-token prompt | 159.3 | 285.1 | 184.0 | 381.5 |
| Thinking, up to 3,000 tokens | 155.1 | 289.4 | 179.5 | 372.6 |
| Edit: 2.6K-token prompt / answer | 9,135 / 149.7 | 9,143 / 360.8 | 7,969 / 707.1 | 7,921 / 790.4 |
| 20K-token prompt / answer after it | 9,592 / 137.5 | 9,592 / 219.1 | 7,078 / 165.7 | 7,190 / 291.3 |
| 78K-token prompt / answer after it | 6,267 / 107.4 | 6,249 / 176.2 | 4,757 / 121.0 | 4,781 / 216.9 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 2.8 / 3.0 / 3.9 | 1.0 / 1.0 / 6.1 | 2.8 / 2.9 / 7.5 |
<!-- /matrix:gemma4-e4b -->

### 12B

<!-- matrix:gemma4-12b -->
|  | llama.cpp | llama.cpp, drafts | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Code, 30-token prompt | 89.7 | 182.8 | 93.5 | 247.4 |
| Thinking, up to 3,000 tokens | 85.7 | 169.0 | 88.7 | 206.6 |
| Edit: 2.6K-token prompt / answer | 2,488 / 81.4 | 2,495 / 191.5 | 3,329 / 329.1 | 3,355 / 362.0 |
| 20K-token prompt / answer after it | 2,654 / 78.4 | 2,631 / 142.5 | 2,941 / 86.5 | 2,942 / 188.6 |
| 78K-token prompt / answer after it | 1,814 / 70.9 | 1,808 / 116.1 | 2,037 / 76.9 | 2,049 / 151.0 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.3 / 3.2 / 3.8 | 1.0 / 1.0 / 6.3 | 3.5 / 3.1 / 7.6 |
<!-- /matrix:gemma4-12b -->

### 26B-A4B

<!-- matrix:gemma4-26b -->
|  | llama.cpp | llama.cpp, drafts | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Code, 30-token prompt | 174.4 | 273.4 | 204.9 | 394.7 |
| Thinking, up to 3,000 tokens | 161.1 | 256.6 | 190.3 | 337.5 |
| Edit: 2.6K-token prompt / answer | 4,343 / 151.6 | 4,285 / 288.9 | 7,250 / 547.8 | 7,415 / 579.9 |
| 20K-token prompt / answer after it | 4,808 / 141.5 | 4,834 / 210.7 | 6,328 / 176.5 | 6,379 / 293.9 |
| 78K-token prompt / answer after it | 3,119 / 117.5 | 3,104 / 170.0 | 4,017 / 137.1 | 4,008 / 219.2 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.4 / 3.4 / 3.9 | 1.0 / 1.0 / 6.3 | 3.5 / 3.2 / 7.6 |
<!-- /matrix:gemma4-26b -->

### 31B

<!-- matrix:gemma4-31b -->
|  | llama.cpp | llama.cpp, drafts | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Code, 30-token prompt | 38.0 | 81.8 | 39.8 | 110.9 |
| Thinking, up to 3,000 tokens | 35.7 | 76.9 | 38.1 | 94.7 |
| Edit: 2.6K-token prompt / answer | 976 / 34.4 | 989 / 88.8 | 1,231 / 139.3 | 1,240 / 154.0 |
| 20K-token prompt / answer after it | 1,028 / 33.8 | 1,021 / 67.3 | 1,095 / 35.0 | 1,106 / 81.9 |
| 40K-token prompt / answer after it | 882 / 31.1 | 883 / 58.9 | 939 / 32.2 | 948 / 71.8 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 3.4 / 3.3 / 4.0 | 1.0 / 1.0 / 6.3 | 3.5 / 3.2 / 7.6 |
<!-- /matrix:gemma4-31b -->

With drafts in both, Lamina's answers come 1.2-1.6x as fast as llama.cpp's, the edits 1.7-2.1x. It reads the prompts of the
12B, the 26B-A4B and the 31B 1.1-1.7x as fast. llama.cpp reads those of the small models faster: Lamina reaches 58-79% of its
speed on E2B and 75-87% on E4B. Without drafts Lamina's answers come 1.04-1.25x as fast.

### The 26B-A4B on a 12 GB card

The cards' free VRAM limited to 12 GB, which does not hold the QAT file. Lamina keeps the least used experts in RAM.
llama.cpp runs on its cache of experts, half of the missing ones computed by the CPU on the RTX 3090. Both draft. Lamina
thinks here right after a long prompt about code. After a request like it, with the right experts already on the card, it
reaches 302 on the RTX 5070 Ti and 274 on the RTX 3090.

<!-- matrix:gemma4-12gb -->
|  | RTX 5070 Ti: llama.cpp | Lamina | RTX 3090: llama.cpp | Lamina |
|---|---|---|---|---|
| Code, 30-token prompt | 242.9 | 246.5 | 126.3 | 230.4 |
| Thinking, up to 3,000 tokens | 210.9 | 249.5 | 125.7 | 223.3 |
| Edit: 2.6K-token prompt / answer | 3,834 / 248.7 | 6,797 / 472.5 | 1,608 / 152.7 | 3,107 / 388.7 |
| 20K-token prompt / answer after it | 4,331 / 171.8 | 7,176 / 149.6 | 2,199 / 103.6 | 3,758 / 146.9 |
| Tokens a pass: code / thinking / edit | 3.3 / 3.2 / 3.9 | 3.2 / 3.2 / 7.6 | 3.1 / 3.1 / 3.9 | 3.4 / 3.2 / 7.6 |
<!-- /matrix:gemma4-12gb -->

On the RTX 5070 Ti llama.cpp writes the answer after the long prompt 15% faster and is level on code.

### Other files

unsloth's other quants, with their repositories' drafters. A file that one RTX 3090 does not hold runs over the RTX 5070 Ti
too, the 26B-A4B's BF16 and in Lamina the 31B's Q8_0 over three cards. llama.cpp's context is 32,768 tokens.

<!-- matrix:gemma4-files -->
| File | llama.cpp: code / thinking / edit | its 16K prompt / answer after it | Lamina: code / thinking / edit | its 16K prompt / answer after it |
|---|---|---|---|---|
| 12B Q4_0 | 163.1 / 169.5 / 176.7 | 2,669 / 142.1 | 214.7 / 207.4 / 354.1 | 2,971 / 180.8 |
| 12B Q4_1 | 173.1 / 166.9 / 186.4 | 2,511 / 135.0 | 176.8 / 175.6 / 325.9 | 2,790 / 147.8 |
| 12B UD-Q2_K_XL | 134.0 / 161.7 / 144.2 | 2,543 / 110.0 | 136.5 / 195.8 / 231.8 | 2,331 / 128.9 |
| 12B UD-Q8_K_XL | 119.0 / 122.2 / 140.5 | 2,674 / 106.5 | 128.4 / 130.2 / 239.9 | 2,770 / 116.9 |
| 12B BF16 | 86.9 / 88.0 / 102.5 | 3,122 / 80.1 | 76.2 / 76.8 / 125.4 | 3,217 / 70.2 |
| 26B-A4B MXFP4_MOE | 212.3 / 212.9 / 240.6 | 4,720 / 178.4 | 302.3 / 285.9 / 509.2 | 4,902 / 231.0 |
| 26B-A4B Q8_0 | 205.5 / 199.5 / 228.4 | 7,157 / 169.0 | 297.4 / 275.5 / 509.7 | 7,613 / 234.1 |
| 26B-A4B UD-Q8_K_XL | 206.3 / 198.1 / 226.4 | 7,206 / 169.3 | 284.5 / 268.6 / 491.4 | 5,860 / 237.7 |
| 26B-A4B BF16 | 125.8 / 105.3 / 123.5 | 3,210 / 108.9 | 156.1 / 130.5 / 221.4 | 4,613 / 123.2 |
| 31B UD-IQ2_XXS | 74.4 / 74.8 / 83.9 | 1,029 / 52.2 | 98.7 / 99.3 / 130.8 | 1,069 / 72.6 |
| 31B Q5_K_M | 82.2 / 80.3 / 92.3 | 1,458 / 67.1 | 86.0 / 83.4 / 150.2 | 1,432 / 74.5 |
| 31B Q8_0 | 67.7 / 65.2 / 76.3 | 1,552 / 56.8 | 73.6 / 64.2 / 131.1 | 2,377 / 58.7 |
<!-- /matrix:gemma4-files -->

llama.cpp is ahead on the 12B's BF16, whose answers it writes 14% faster, and on the prompts of the 12B's UD-Q2_K_XL (9%) and
the 26B-A4B's UD-Q8_K_XL (23%).

Google's QAT files (Q4_0, the embedding in Q6_K) with unsloth's QAT drafters:

<!-- matrix:gemma4-google -->
| File | llama.cpp: code / thinking / edit | its 16K prompt / answer after it | Lamina: code / thinking / edit | its 16K prompt / answer after it |
|---|---|---|---|---|
| E2B | 382.1 / 341.6 / 470.4 | 20,426 / 282.2 | 532.6 / 497.3 / 1042.8 | 11,775 / 409.6 |
| E4B | 288.0 / 265.8 / 351.1 | 9,684 / 215.7 | 378.7 / 370.7 / 807.2 | 7,180 / 287.7 |
| 12B | 178.1 / 165.5 / 184.9 | 2,666 / 140.1 | 236.2 / 209.7 / 348.6 | 3,002 / 182.0 |
| 26B-A4B | 260.9 / 247.3 / 277.7 | 4,939 / 211.8 | 364.1 / 327.0 / 572.7 | 6,559 / 296.8 |
| 31B | 85.9 / 76.2 / 89.5 | 1,044 / 62.9 | 106.5 / 95.8 / 150.2 | 1,113 / 79.1 |
<!-- /matrix:gemma4-google -->

## Mistral 5 Nano

Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B) over the three GPUs with its MTP block, 2 drafts in Lamina. Lamina divides
the model by its experts: the RTX 5070 Ti runs every layer's dense part and the experts lie over the cards. `Whole layers`
splits the layers instead, the RTX 3090s first. K and V are 8-bit in both. llama.cpp's context is 98,304 tokens, with every
layer on the cards for all but two of the files. Its micro-batch is 512 with drafts, where 2,048 does not fit the RTX 5070
Ti, and 1,024 on UD-Q8_K_XL, on AtomicChat's Q4_K_M and on UD-Q4_K_XL without drafts.

### lmstudio-community's MXFP4_MOE

<!-- matrix:mistral-mxfp4 -->
|  | llama.cpp | llama.cpp, drafts | Lamina, no drafts | Lamina | Lamina, whole layers |
|---|---|---|---|---|---|
| Code, 33-token prompt | 55.8 | 85.3 | 135.0 | 202.3 | 170.1 |
| Thinking, up to 3,000 tokens | 90.3 | 79.7 | 134.6 | 211.0 | 148.5 |
| Edit: 2.2K-token prompt / answer | 1,980 / 90.6 | 1,769 / 120.4 | 7,578 / 442.8 | 7,164 / 497.9 | 4,386 / 376.5 |
| 16K-token prompt / answer after it | 2,477 / 88.0 | 1,844 / 86.2 | 8,167 / 131.3 | 7,697 / 198.3 | 5,914 / 166.1 |
| 63K-token prompt / answer after it | 2,054 / 71.0 | 1,527 / 78.1 | 7,894 / 129.7 | 7,394 / 196.6 | 6,286 / 159.5 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 2.2 / 2.4 / 3.6 | 1.0 / 1.0 / 4.7 | 2.0 / 2.1 / 6.4 | 2.0 / 2.0 / 6.3 |
<!-- /matrix:mistral-mxfp4 -->

### ISTA-DASLab's GSQ-RCO IQ3_S

<!-- matrix:mistral-gsq-iq3_s -->
|  | llama.cpp | llama.cpp, drafts | Lamina, no drafts | Lamina | Lamina, whole layers |
|---|---|---|---|---|---|
| Code, 33-token prompt | 81.1 | 100.0 | 168.3 | 237.1 | 177.0 |
| Thinking, up to 3,000 tokens | 87.3 | 93.0 | 169.4 | 236.2 | 162.9 |
| Edit: 2.2K-token prompt / answer | 2,059 / 76.0 | 1,706 / 137.6 | 7,096 / 479.0 | 6,611 / 516.6 | 4,014 / 361.8 |
| 16K-token prompt / answer after it | 2,467 / 88.4 | 1,747 / 97.7 | 7,622 / 165.5 | 7,248 / 233.7 | 5,104 / 170.3 |
| 63K-token prompt / answer after it | 2,008 / 72.3 | 1,463 / 98.2 | 7,457 / 162.5 | 7,005 / 242.1 | 5,394 / 171.5 |
| Tokens a pass: code / thinking / edit | 1.0 / 1.0 / 1.0 | 2.4 / 2.3 / 3.5 | 1.0 / 1.0 / 4.8 | 2.1 / 2.0 / 6.5 | 2.0 / 2.0 / 6.5 |
<!-- /matrix:mistral-gsq-iq3_s -->

Lamina's answers come 2.3-2.5x as fast as llama.cpp's faster run with either file, the edits 3.8-4.1x and the long prompts
2.9-3.6x. llama.cpp's drafts slow its prompts by 26-29% and, with MXFP4_MOE, its thinking.

### Other files

With their repositories' MTP heads, AtomicChat's without drafts. llama.cpp's figures are the faster of its runs with and
without drafts, for each request:

<!-- matrix:mistral-files -->
| File | llama.cpp: code / thinking / edit | its 16K prompt / answer after it | Lamina: code / thinking / edit | its 16K prompt / answer after it |
|---|---|---|---|---|
| ISTA-DASLab's GSQ-RCO IQ3_XXS | 98.0 / 92.0 / 140.4 | 2,482 / 106.1 | 252.2 / 245.4 / 521.4 | 7,335 / 237.5 |
| GSQ-RCO IQ2_S | 126.4 / 97.1 / 141.8 | 2,390 / 109.1 | 245.1 / 251.3 / 546.7 | 7,311 / 244.9 |
| GSQ-RCO IQ2_XS | 103.1 / 99.0 / 144.6 | 2,293 / 101.3 | 264.4 / 245.9 / 531.1 | 7,404 / 254.0 |
| GSQ-RCO IQ2_XXS | 121.7 / 95.2 / 144.4 | 1,984 / 102.7 | 269.0 / 248.3 / 538.5 | 7,557 / 253.2 |
| unsloth's UD-IQ2_XXS | 102.9 / 99.9 / 149.2 | 2,466 / 110.1 | 249.7 / 246.3 / 560.3 | 7,517 / 234.4 |
| UD-IQ3_XXS | 93.3 / 90.0 / 137.1 | 2,430 / 90.1 | 218.1 / 212.1 / 484.3 | 7,094 / 219.7 |
| UD-Q4_K_XL | 107.6 / 86.0 / 127.8 | 2,273 / 98.6 | 201.8 / 209.2 / 500.5 | 7,712 / 209.4 |
| UD-Q8_K_XL | 66.5 / 56.4 / 81.9 | 1,889 / 62.7 | 96.3 / 87.4 / 176.5 | 3,879 / 89.0 |
| AtomicChat's IQ1_S, uncensored | 73.5 / 81.6 / 81.5 | 2,465 / 87.2 | 130.6 / 256.0 / 317.4 | 5,405 / 126.9 |
| IQ2_S | 80.8 / 102.0 / 100.9 | 2,410 / 106.1 | 194.9 / 475.4 / 591.2 | 7,383 / 196.0 |
| Q3_K_M | 108.7 / 97.4 / 97.0 | 2,433 / 100.3 | 159.6 / 158.9 / 388.9 | 7,838 / 156.3 |
| Q4_K_M | 70.6 / 53.4 / 55.4 | 1,849 / 74.2 | 114.8 / 112.1 / 314.7 | 3,468 / 108.4 |
<!-- /matrix:mistral-files -->

The cards do not hold UD-Q8_K_XL and AtomicChat's Q4_K_M, part of whose experts stay in RAM. AtomicChat's IQ1_S and IQ2_S
repeat themselves when thinking, IQ2_S in the edit too, and prompt lookup quotes the repeats: those speeds say nothing about
other text.

## Sampled generation

A sampled token is drawn by its probability, and Lamina keeps a draft only when it is the token drawn, so fewer drafts pass
than when greedy takes the likeliest token. Greedy speed -> sampled at the config's settings (temperature 0.7, top_p 0.95,
top_k 20), medians of three seeds with their range and the ratio, both engines with drafts:

<!-- matrix:sampled -->
| Model, engine | Thinking | Code | Edit |
|---|---|---|---|
| Flash-Next IQ3_S, llama.cpp | 72.4 -> 61.8 (59.9-65.7; 0.85x) | 76.7 -> 109.4 (67.8-119.5; 1.43x) | 110.1 -> 110.2 (109.1-110.2; 1.00x) |
| Flash-Next IQ3_S, Lamina | 176.8 -> 158.9 (155.0-169.6; 0.90x) | 229.2 -> 225.2 (218.3-241.9; 0.98x) | 373.2 -> 371.5 (371.2-373.1; 1.00x) |
| Flash-Next UD-Q4_K_XL, llama.cpp | 49.8 -> 44.2 (44.2-45.9; 0.89x) | 68.1 -> 67.1 (67.0-70.6; 0.99x) | 71.4 -> 71.4 (70.6-71.4; 1.00x) |
| Flash-Next UD-Q4_K_XL, Lamina | 145.3 -> 131.7 (130.3-136.0; 0.91x) | 202.4 -> 182.2 (181.7-195.0; 0.90x) | 299.2 -> 297.7 (297.7-299.5; 0.99x) |
| Qwen3.6-35B-A3B, Lamina | 389.9 -> 373.0 (368.8-390.4; 0.96x) | 428.2 -> 417.7 (413.6-433.5; 0.98x) | 746.3 -> 741.9 (741.3-742.9; 0.99x) |
| Qwen3.8-27B, Lamina | 68.9 -> 65.3 (65.2-67.7; 0.95x) | 128.2 -> 125.7 (115.0-128.2; 0.98x) | 215.6 -> 214.8 (214.6-216.0; 1.00x) |
<!-- /matrix:sampled -->

llama.cpp's code answers on IQ3_S differ as much between runs of one greedy text (67-122).

## Agreement with llama.cpp

Lamina forced along llama.cpp's greedy text: how often both rank the same token first, and the mean KL divergence of the
next-token distributions in nats. Any change of rounding moves the top pick at a near tie. llama.cpp's CPU backend agrees
with its CUDA backend at 97.7% on Flash-Next's thinking text, KL 2.6e-3.

<!-- matrix:agreement -->
| Model | Code | Thinking | Edit | After the 16K prompt |
|---|---|---|---|---|
| Flash-Next IQ3_S | 99.6%, 6.0e-04 | 97.7%, 3.8e-03 | - | 99.0%, 2.4e-03 |
| Flash-Next UD-Q4_K_XL | 99.6%, 6.0e-04 | 96.1%, 6.0e-03 | - | 98.0%, 3.6e-03 |
| Flash-Next Gyro-S\* | 99.7%, 4.6e-04 | 95.5%, 5.4e-03 | - | - |
| Flash-Next Gyro-M\* | 100.0%, 5.1e-04 | 96.2%, 4.4e-03 | - | - |
| Qwen4-35B-A3B UD-Q4_K_XL | 99.5%, 2.8e-03 | 96.8%, 9.3e-03 | - | 99.0%, 5.3e-03 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 100.0%, 2.8e-04 | 98.8%, 1.7e-03 | 100.0%, 9.5e-07 | 99.0%, 2.9e-03 |
| Qwen3.8-27B UD-Q6_K_M | 100.0%, 5.4e-05 | 99.5%, 6.0e-04 | 100.0%, 2.5e-06 | 99.0%, 5.0e-04 |
| Hy4-flash Q4_K_M | 99.0%, 8.4e-04 | 98.2%, 3.0e-03 | 100.0%, 2.2e-06 | 98.5%, 7.5e-03 |
| Hy4.1-flash, AngelSlim's Q4_K_M | 99.5%, 3.2e-03 | 97.8%, 3.1e-03 | 100.0%, 2.2e-06 | 99.5%, 3.9e-03 |
| Hy4.1-flash, Xylolabs' Q4_K_M | 99.5%, 6.0e-04 | 97.8%, 2.6e-03 | 100.0%, 1.0e-06 | - |
| Hy4.1-flash, Xylolabs' IQ3_S | 99.0%, 1.1e-03 | 96.8%, 3.2e-03 | 100.0%, 1.7e-06 | - |
| Inkling 2 Mini UD-IQ4_XS | 97.5%, 3.2e-03 | 98.5%, 3.0e-03 | 99.8%, 1.9e-03 | 100.0%, 7.6e-03 |
| Inkling 2 Mini UD-Q4_K_XL | 95.0%, 5.4e-03 | 98.5%, 3.2e-03 | 98.5%, 1.4e-03 | - |
| Inkling 2 Mini-Fast IQ4_NL | 98.0%, 1.7e-03 | - | 96.5%, 3.2e-03 | - |
| Gemma 4 E2B QAT | 100.0%, 2.7e-03 | 98.5%, 2.8e-03 | 100.0%, 2.5e-05 | - |
| Gemma 4 E4B QAT | 99.0%, 1.6e-03 | 99.0%, 1.9e-03 | 99.2%, 5.7e-04 | - |
| Gemma 4 12B QAT | 99.0%, 1.7e-03 | 98.5%, 1.8e-03 | 100.0%, 5.4e-06 | - |
| Gemma 4 26B-A4B QAT | 97.5%, 2.7e-03 | 98.5%, 1.5e-03 | 100.0%, 5.8e-04 | 99.0%, 1.5e-02 |
| Gemma 4 31B QAT | 100.0%, 7.8e-04 | 99.8%, 5.9e-04 | 100.0%, 3.5e-07 | 99.0%, 1.0e-03 |
| Mistral 5 Nano MXFP4_MOE | 99.0%, 2.6e-03 | 98.8%, 2.6e-03 | 99.5%, 5.2e-04 | 99.0%, 3.4e-03 |
| Mistral 5 Nano GSQ-RCO IQ3_S | 99.0%, 1.5e-03 | 98.2%, 2.1e-03 | 99.8%, 3.4e-04 | 98.0%, 2.8e-03 |
<!-- /matrix:agreement -->

\* Against Agention's fork of llama.cpp, which reads these files.

Against exact arithmetic on Flash-Next UD-Q4_K_XL's weights (llama.cpp's CPU backend with dequantized weights and FP32
activations, K and V), on the thinking text: Lamina 97.8%, 2.0e-3, llama.cpp's backends 96.3%, 6.0e-3. llama.cpp rounds the
inputs of the file's Q8_0 hyper-connection weights to 8 bits, Lamina keeps them in FP32.

Pictures: Lamina's CPU encoder gives Gemma 4's and Mistral 5 Nano's rows byte for byte as llama.cpp's multimodal library
does. The GPU encoder's stay within 1% on Gemma 4.

## Features on Flash-Next

| | llama.cpp | Lamina |
|---|---|---|
| Model files | any GGUF of the model but Agention's Gyro | ISTA-DASLab's IQ3_S, most of unsloth's quants (not UD-IQ1_S, nor BF16) and Agention's Gyro-S, Gyro-M and Gyro-L |
| Speculative decoding | the MTP layer, n-gram lookup | the MTP layer with prompt lookup (up to 7 tokens after a match of 16 or more) |
| Several GPUs | a layer or row split | up to three more cards as expert tiers, each with its share of every layer; prompts of several chunks in two or three stages, one on each card |
| Experts in VRAM | a fixed placement, or a cache of the most used | ranked by use on every card, updated every pass |
| KV cache | from FP32 to 4-bit | 8-bit, 4-bit options (q4_0, k8v4) |
| Prompt cache | the live slot, states saved to RAM | the live sequence, checkpoints at turns and chunks, replaced conversations kept in RAM with their K/V, a kept conversation's start lent to another that shares it |
| APIs | OpenAI, Anthropic | OpenAI, Anthropic, a web app, MCP tools |
