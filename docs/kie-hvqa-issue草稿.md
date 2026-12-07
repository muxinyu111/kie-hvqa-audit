# To the KIE-HVQA authors: issues found while auditing the benchmark (13 confirmed label errors, sample-level list)

Hi, thanks for releasing KIE-HVQA (NeurIPS 2025). While re-evaluating open models on the public test set (Qwen3-VL-2B/4B, plus a LoRA-tuned 2B), we audited the annotations and found several systematic issues. Everything below was verified by looking at the images; full evidence (contact sheets, per-sample GT and model reads) is in our repo.

## A. Answers that do not match the image (13 confirmed in `wild`; 13 more in `card_2`)

**`card_2` series (GPT-4o-generated IDs): at least 13 of 21 samples are systematically misaligned.** Qwen3-VL-2B, Qwen3-VL-4B and a fine-tuned 2B all independently read the same value from the image, which differs from the gold answer. Asking `CLASS`, the gold answer is `C`/`B`/`A` while the CLASS field in the image contains a date (`1980-01-01` etc.) — the gold answer matches the value printed in the *LN* row. Asking `RSTR`, gold is `Glasses`/`None` while the image shows a person name (`Emily`, `Ava`) — the gold matches the *END* row. Verified per-image for all 13: card_2_1, 2_2, 2_4, 2_5, 2_6, 2_7, 2_8, 2_15, 2_16, 2_17, 2_20, 2_22, 2_24. It looks like the answers were taken from an adjacent field, or from the intended (but not actually rendered) layout.

**`wild` subset, newly confirmed (each verified against the photo):**

- wild_024 — asks the price of the "Rusty" item; the receipt clearly prints `1 Rusty 7.00`. Gold is `4.50`, the price of a different line (Hotate).
- wild_051 — "Fish Head" costs `28.00`; gold is `$29.?0`.
- wild_046 — `UID: 517 23152042` is clearly printed; gold says `517 23152842` (8 vs 0).
- wild_155 — "Lagoon Fish" is `3000`; gold is `3500`.
- wild_160 — asks the total cost of food items (`6.74` on the receipt); gold is the literal label text `Foo Sub-Total`.
- wild_165 — asks for the **fax** number; gold is the value of the **Tel** line.
- wild_168 — `TEL: 65.45.11.00` is clearly printed; gold is `65.65.11.00`.
- wild_183 — gold `S. Tax: JTPM7 71RSD00`; no such string exists anywhere on the image (the receipt prints `Ser TAX 15%: 825.00`).
- wild_221 — purchase time `11:22:39 AM`; gold `11:52:39AM`.
- wild_239 — table number `TBL 215/1` is printed; gold `0061 2` matches nothing on the receipt.
- wild_244 — asks the change amount; gold is the label fragment `CHN ` (the CHANGE line is occluded; the value is 12.80).
- wild_237 — the image is a **watermarked stock photo** of a handwritten shopping slip; it contains no cash/change amount at all, so the gold `$0.?8` has no support.
- wild_238 — asks the price of item "805, 1 AGLIO-OLIO"; that line does not exist on the receipt, and the gold `13.00` appears nowhere.

Together with previously confirmed issues (wild_010 gold ` et TT ` vs. printed Subtotal 36.00; wild_158 asking for the STAN number, gold is the label `S AN:` while the printed value is `030683`; wild_132 gold ends with a colon, i.e. a label fragment), we use a 45-sample exclusion list ("clean subset", 380 of 425) for all our numbers.

## B. Other systematic issues

1. **Self-inconsistent gold answers.** 18/425 samples (4.2%) violate `len(Final) == len(clear) + len(not-clear)`; e.g. wild_023 Final `2.00` but clear list is only `.00`.
2. **The official char-accuracy metric caps at 77.3%.** 286/425 samples have an empty `not clear enough` gold string, and empty-string golds score 0 for every model under the official formula. Paper Table 1 scores may be more meaningfully read against 77.3% than 100%.
3. **Reading an occluded character correctly is scored as wrong.** Because scoring is positional and occluded gold characters are spaces, a model that correctly infers an occluded character (e.g. card_3_2: image shows "Indonesia" with I/a/n occluded; model outputs "Indonesian"; gold ` ndonesi `) gets 0 — and every later character shifts. ~30% of the suspicious `wild` samples we audited fall in this category, which conflates hallucination with successful contextual inference.
4. **3 gold answers are not valid JSON** (card_1_14, wild_129, wild_232), 1 image is missing (card_3_7 → image_000389.png), and the official `eval.py` throws on any non-strict model output and has no tolerant parsing.
5. **Count fields disagree with the char lists in 78/78 `ocrbench` samples.**

## C. Suggestion

We'd suggest (a) fixing/removing the 45 confirmed samples (list available), (b) stating explicitly how occluded characters should be transcribed in `Final OCR` and how models should be scored when they correctly recover them, and (c) replacing stock-photo images (wild_237). We are happy to share the full exclusion list (JSON), contact sheets, and per-sample evidence. Our re-evaluation with a tolerant parser, stratified scoring and prompt-level ablations is at [repo URL].

(This draft is prepared but NOT yet submitted — decide whether/how to send it, and add your name/handle before posting.)
