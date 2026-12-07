"""lmms-eval task for KIE-HVQA (NeurIPS 2025), with a tolerant scorer and a clean-subset switch.

Why this task exists (findings from auditing the benchmark, all verified image-by-image):
  - The official repo is not loadable via `datasets` (no supported data files), so this task
    loads the official `kie_hocr.jsonl` via a direct URL and fetches images lazily from the
    same repo with `hf_hub_download`. Note: image paths inside the jsonl ("./images/...") are
    wrong; the real location is "data/<basename>".
  - 49 of 425 samples have verified label problems (answer/image mismatch, self-inconsistent
    gold columns, invalid JSON, a watermarked stock photo). The official char-accuracy metric
    also scores 0 on empty-string golds, capping a perfect model at 77.3%, and scores a model
    that correctly reads an occluded character as wrong (positional matching vs space
    placeholders). See the excluded_ids.json list and the audit README in our repo.
  - The official eval.py raises on any non-strict model output; here the parser is tolerant
    (json -> strip fences -> brace span -> per-field regex), and parse success is reported
    as its own metric (the "format tax").

Metrics returned per sample:
  kie_avg_char_acc      official metric: mean char accuracy over the three string fields,
                        unparseable outputs scored as empty (0). Full 425-sample set.
  kie_final_char_acc    char accuracy of the Final OCR field.
  kie_similarity        mean normalized-Levenshtein similarity over the three fields.
  kie_json_ok           1 if the output was parseable without the fallbacks.
  *_clean               same values, but None for the 49 excluded samples; the aggregation
                        skips None, so the aggregate is the "clean subset" (376 samples).

Prompt variants via lmms_eval_specific_kwargs.prompt: official (default) | strict | plain.
Note: the official infer_qwen.py passes its instruction as a *system* message; lmms-eval
task prompts are passed as part of the user turn. Scores may differ slightly; we measured
the difference on Qwen3-VL-2B as within noise for the plain variant.
"""
import json
import os
import re

EXCLUDED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "excluded_ids.json")
REPO_ID = "bytedance-research/KIE-HVQA"
KEYS = ("clear Char-level OCR", "not clear enough Char-level OCR", "Final OCR")

SYSTEM_PROMPT = '''You are a highly specialized OCR model that processes images containing text and number. Your task is to answer the question and categorize each character based on it
Clear Char-level OCR: List characters in the answer that are clearly recognize, separated by spaces.
Not clear enough Char-level OCR: List characters in the answer that are recognized but not clear enough, separated by spaces.
Clear number: Count of numbers that are clearly recognized.
Not clear enough number: Count of numbers that are recognized but not clear enough.
Final OCR: Compile all recognized characters and numbers  in the answer into a single output, maintaining their original order.
{
  "clear Char-level OCR": "0 1 5 S t i t i",
  "not clear enough Char-level OCR": "2",
  "clear number": 8,
  "not clear enough number": 1,
  "Final OCR": "2015 S ti ti"
}
'''
STRICT_SUFFIX = "\nRespond with ONLY the JSON object. Do not include any explanation or any text before or after the JSON.\n"
PLAIN_SUFFIX = (" Answer with only the exact text as it appears in the image; put a single space in place of "
                "any character you cannot read, and nothing else.")

with open(EXCLUDED_FILE, encoding="utf-8") as _f:
    _raw = json.load(_f)
EXCLUDED = {k for k in _raw if not k.startswith("_")}


def kie_doc_to_visual(doc):
    from huggingface_hub import hf_hub_download
    from PIL import Image
    path = doc["image"]  # "./images/image_000334.png" — wrong in the official jsonl
    local = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename="data/" + os.path.basename(path))
    return [Image.open(local).convert("RGB")]


def kie_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    prompt = kwargs.get("prompt", "official")
    q = doc["problem"].replace("<image>", "").replace(
        "Answer this question using the text in the image directly", "").strip()
    if prompt == "official":
        return f"{SYSTEM_PROMPT}\n{q}"
    if prompt == "strict":
        return f"{SYSTEM_PROMPT}{STRICT_SUFFIX}\n{q}"
    if prompt == "plain":
        return q + PLAIN_SUFFIX
    raise ValueError(f"unknown prompt variant: {prompt}")


def _clean_text(t):
    return " ".join(t.strip().strip("`").strip().split())


def kie_parse_pred(resp):
    """Tolerant parse. Returns (fields dict or None, json_ok flag)."""
    txt = resp.strip()
    cands = [(txt, True)]
    nofence = re.sub(r"```(?:json)?", "", txt).strip()
    cands.append((nofence, False))
    a, b = nofence.find("{"), nofence.rfind("}")
    if a != -1 and b > a:
        cands.append((nofence[a:b + 1], False))
    for cand, direct in cands:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and all(k in obj for k in KEYS):
            fields = {k: (obj[k] if isinstance(obj[k], str) else json.dumps(obj[k], ensure_ascii=False))
                      for k in KEYS}
            return fields, direct
    fields, found = {}, 0
    for k in KEYS:
        m = re.search(r'[\'"]' + re.escape(k) + r'[\'"]\s*:\s*(?:"([^"]*)"|\'([^\']*)\')', txt)
        if m:
            fields[k] = m.group(1) if m.group(1) is not None else m.group(2)
            found += 1
    if found:
        return {k: fields.get(k, "") for k in KEYS}, False
    return {k: "" for k in KEYS}, False


def _lev(a, b):
    if a == b:
        return 0
    if not a or not b:
        return len(a) or len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _score(pred, truth):
    p, t = pred.replace(" ", ""), truth.replace(" ", "")
    acc = sum(x == y for x, y in zip(p, t)) / len(t) if t else 0
    mx = max(len(p), len(t))
    return acc, (1 - _lev(p, t) / mx if mx else 1)


def kie_process_results(doc, results):
    resp = results[0] if isinstance(results, list) else results
    try:
        gt = json.loads(doc["answer"])
        if not isinstance(gt, dict) or not all(k in gt for k in KEYS):
            raise ValueError
    except Exception:
        # gold itself invalid (3 samples): contribute to nothing
        return {m: None for m in ("kie_avg_char_acc", "kie_final_char_acc", "kie_similarity", "kie_json_ok",
                                  "kie_avg_char_acc_clean", "kie_final_char_acc_clean", "kie_similarity_clean")}
    fields, ok = kie_parse_pred(resp)
    accs, sims = [], []
    for k in KEYS:
        a, s = _score(fields[k], gt[k])
        accs.append(a)
        sims.append(s)
    clean = doc["id"] not in EXCLUDED
    return {
        "kie_avg_char_acc": sum(accs) / 3,
        "kie_final_char_acc": accs[2],
        "kie_similarity": sum(sims) / 3,
        "kie_json_ok": 1.0 if ok else 0.0,
        "kie_avg_char_acc_clean": sum(accs) / 3 if clean else None,
        "kie_final_char_acc_clean": accs[2] if clean else None,
        "kie_similarity_clean": sum(sims) / 3 if clean else None,
    }


def agg_mean_skip_none(items):
    vals = [v for v in items if v is not None]
    return sum(vals) / len(vals) if vals else float("nan")
