"""
IFEval benchmark runner using vLLM + Qwen3-8B, with full checkers for 25 constraints.

Save as: ifeval_vllm_qwen3_8b_full_checkers.py
"""

import json
import csv
import re
from collections import Counter, defaultdict
from typing import List, Dict, Any
from datasets import load_dataset
from vllm import LLM, SamplingParams

# language detection
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0  # deterministic langdetect

# ---------------------------
# Config
# ---------------------------
MODEL_ID = "Qwen/Qwen3-8B"        # or local path
SPLIT = "train[:50]"                   # or "test"
BATCH_SIZE = 8
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0
TOP_P = 0.95
SKIP_UNKNOWN_CONSTRAINTS = False
OUTPUT_CSV = "ifeval_vllm_qwen3_8b_results_full.csv"

# ---------------------------
# Utilities
# ---------------------------

def safe_json_parse(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        # try extract first JSON block
        m = re.search(r"(\{[\s\S]*\})", s)
        if m:
            try:
                json.loads(m.group(1))
                return True
            except Exception:
                return False
        return False

def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text))

def count_sentences(text: str) -> int:
    # naive sentence splitter
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    sents = [s for s in sents if s.strip()]
    return len(sents)

def count_paragraphs(text: str) -> int:
    # paragraphs separated by 1+ blank lines
    paras = [p for p in re.split(r'\n\s*\n', text.strip()) if p.strip()]
    return len(paras)

def get_paragraphs(text: str) -> List[str]:
    return [p for p in re.split(r'\n\s*\n', text.strip()) if p.strip()]

def count_keyword_occurrences(text: str, keyword: str) -> int:
    return len(re.findall(rf'\b{re.escape(keyword)}\b', text, flags=re.IGNORECASE))

def count_letter_occurrences(text: str, letter: str) -> int:
    return sum(1 for ch in text if ch.lower() == letter.lower())

def check_list_items(text: str) -> List[str]:
    bullets = re.findall(r'^(?:[-*+]|\d+\.)\s+(.*)$', text, flags=re.MULTILINE)
    if bullets:
        return [b.strip() for b in bullets if b.strip()]
    # fallback: lines with punctuation length > 1
    cand = [line.strip() for line in text.splitlines() if line.strip()]
    return cand

def contains_postscript(text: str) -> bool:
    # look for "PS:" or "P.S." or "P.S" at end or as section
    return bool(re.search(r'(?:^|\n)(P\.?S\.?:?)\s', text, flags=re.IGNORECASE))

def is_enclosed_in_quotes(text: str) -> bool:
    t = text.strip()
    return (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'"))

def count_highlighted_sections(text: str) -> int:
    # count occurrences of bold (**text**), italic (*text*) or markdown headings (###)
    bold = re.findall(r'\*\*(.*?)\*\*', text, flags=re.DOTALL)
    italic = re.findall(r'(?<!\*)\*(?!\*)(.*?)\*(?<!\*)', text, flags=re.DOTALL)
    headings = re.findall(r'^(#{1,6})\s+.+', text, flags=re.MULTILINE)
    return len(bold) + len(italic) + len(headings)

def count_bullet_lists(text: str) -> int:
    # Count distinct list blocks: contiguous lines starting with bullet markers or numbers
    blocks = re.findall(r'(?:^(?:\s*(?:[-*+]|(?:\d+\.)))\s+.+(?:\n|$))+', text, flags=re.MULTILINE)
    return len(blocks)

def detect_language(text: str) -> str:
    try:
        return detect(text)
    except Exception:
        return "unknown"

def normalize_kwargs(kw):
    if isinstance(kw, str):
        try:
            return json.loads(kw)
        except Exception:
            try:
                return eval(kw)
            except Exception:
                return {}
    if kw is None:
        return {}
    return kw

# ---------------------------
# Checkers for each constraint
# ---------------------------

def checker_keywords_existence(response: str, kw: Dict[str, Any]) -> bool:
    # kw may have "keywords": list or single "keyword"
    k = kw.get("keywords") or kw.get("keyword")
    if k is None:
        return False
    if isinstance(k, str):
        k = [k]
    text = response
    return all(bool(re.search(rf'\b{re.escape(x)}\b', text, flags=re.IGNORECASE)) for x in k)

def checker_keywords_forbidden(response: str, kw: Dict[str, Any]) -> bool:
    forb = kw.get("forbidden_words") or kw.get("forbidden") or kw.get("keywords")
    if forb is None:
        single = kw.get("keyword") or kw.get("word")
        if single:
            forb = [single]
    if forb is None:
        return False
    if isinstance(forb, str):
        forb = [forb]
    text = response
    return all(not bool(re.search(rf'\b{re.escape(x)}\b', text, flags=re.IGNORECASE)) for x in forb)

def checker_keywords_frequency(response: str, kw: Dict[str, Any]) -> bool:
    relation = kw.get("relation", "at least")
    freq = kw.get("frequency") or kw.get("freq") or kw.get("num")
    keyword = kw.get("keyword") or kw.get("keywords")
    if keyword is None or freq is None:
        return False
    if isinstance(keyword, list):
        # if list provided, expect freq either dict or apply same to each
        keyword = keyword[0]
    c = count_keyword_occurrences(response, keyword)
    freq = int(freq)
    if relation in ("at least", "≥"):
        return c >= freq
    if relation in ("at most", "≤"):
        return c <= freq
    if relation in ("exactly", "=="):
        return c == freq
    return False

def checker_keywords_letter_frequency(response: str, kw: Dict[str, Any]) -> bool:
    letter = kw.get("letter")
    freq = kw.get("frequency") or kw.get("freq") or kw.get("num")
    relation = kw.get("relation", "at least")
    if letter is None or freq is None:
        return False
    c = count_letter_occurrences(response, letter)
    freq = int(freq)
    if relation in ("at least",):
        return c >= freq
    if relation in ("at most",):
        return c <= freq
    if relation in ("exactly",):
        return c == freq
    return False

def checker_language_response_language(response: str, kw: Dict[str, Any]) -> bool:
    # kw["language"] may be "en", "fr", or language name
    lang = kw.get("language") or kw.get("response_language") or kw.get("lang")
    if lang is None:
        return False
    detected = detect_language(response)
    # normalize the language: allow mapping from names to codes; basic compare first 2 letters
    lang = str(lang).lower()
    if len(lang) > 2:
        # try common english names mapping
        mapping = {"english":"en","french":"fr","spanish":"es","german":"de","hindi":"hi", "chinese":"zh"}
        lang_code = mapping.get(lang, lang[:2])
    else:
        lang_code = lang[:2]
    return detected.startswith(lang_code)

def checker_change_case_lower(response: str, kw: Dict[str, Any]) -> bool:
    # Ignore non-letter chars
    letters = re.sub(r'[^A-Za-z]', '', response)
    if not letters:
        return False
    return letters == letters.lower()

def checker_change_case_upper(response: str, kw: Dict[str, Any]) -> bool:
    letters = re.sub(r'[^A-Za-z]', '', response)
    if not letters:
        return False
    return letters == letters.upper()

def checker_length_number_words(response: str, kw: Dict[str, Any]) -> bool:
    rel = kw.get("relation")
    n = kw.get("num_words") or kw.get("number") or kw.get("num")
    if n is None:
        return False
    n = int(n)
    c = count_words(response)
    if rel in ("at least", "≥"):
        return c >= n
    if rel in ("at most", "≤"):
        return c <= n
    if rel in ("exactly", "=="):
        return c == n
    return False

def checker_length_number_sentences(response: str, kw: Dict[str, Any]) -> bool:
    rel = kw.get("relation")
    n = kw.get("num_sentences") or kw.get("num")
    if n is None:
        return False
    n = int(n)
    c = count_sentences(response)
    if rel in ("at least",):
        return c >= n
    if rel in ("at most",):
        return c <= n
    if rel in ("exactly",):
        return c == n
    return False

def checker_length_number_paragraphs(response: str, kw: Dict[str, Any]) -> bool:
    rel = kw.get("relation")
    n = kw.get("num_paragraphs") or kw.get("num")
    if n is None:
        return False
    n = int(n)
    c = count_paragraphs(response)
    if rel in ("at least",):
        return c >= n
    if rel in ("at most",):
        return c <= n
    if rel in ("exactly",):
        return c == n
    return False

def checker_length_nth_paragraph_first_word(response: str, kw: Dict[str, Any]) -> bool:
    nth = kw.get("n") or kw.get("nth") or kw.get("paragraph_index") or kw.get("nth_paragraph")
    word = kw.get("first_word") or kw.get("first")
    if nth is None or word is None:
        return False
    try:
        nth = int(nth) - 1  # make 1-indexed -> 0-indexed
    except Exception:
        return False
    paras = get_paragraphs(response)
    if nth < 0 or nth >= len(paras):
        return False
    first_word = paras[nth].strip().split()[0] if paras[nth].strip() else ""
    return first_word.lower() == str(word).lower()

def checker_detectable_format_json(response: str, kw: Dict[str, Any]) -> bool:
    return safe_json_parse(response)

def checker_detectable_format_number_bullet_lists(response: str, kw: Dict[str, Any]) -> bool:
    n = kw.get("num_bullet_lists") or kw.get("num") or kw.get("number")
    if n is None:
        return False
    n = int(n)
    c = count_bullet_lists(response)
    return c == n

def checker_detectable_format_number_highlighted_sections(response: str, kw: Dict[str, Any]) -> bool:
    n = kw.get("num_highlighted_sections") or kw.get("num") or kw.get("number")
    if n is None:
        return False
    n = int(n)
    c = count_highlighted_sections(response)
    return c >= n  # highlighted sections often at-least

def checker_detectable_format_multiple_sections(response: str, kw: Dict[str, Any]) -> bool:
    # check for a separator provided or default separators like '---' or '###'
    sep = kw.get("separator") or kw.get("sep") or None
    text = response
    if sep:
        return sep in text
    # look for common multi-section separators
    return bool(re.search(r'\n-{3,}\n|\n#{2,}\s', text))

def checker_detectable_format_constrained_response(response: str, kw: Dict[str, Any]) -> bool:
    # rigid format: user may supply a regex or structure in kwargs
    pattern = kw.get("pattern") or kw.get("format_regex") or kw.get("format")
    if not pattern:
        # fallback: check for "A) ... B) ..." style if options provided
        options = kw.get("options")
        if options:
            # ensure each option label present
            present = all(bool(re.search(re.escape(o), response)) for o in options)
            return present
        return False
    try:
        return bool(re.search(pattern, response, flags=re.DOTALL))
    except Exception:
        return False

def checker_detectable_content_number_placeholders(response: str, kw: Dict[str, Any]) -> bool:
    # placeholders could be tokens like {NAME}, <NAME>, ___
    n = kw.get("num_placeholders") or kw.get("num") or kw.get("number")
    if n is None:
        return False
    n = int(n)
    # count common placeholder patterns
    braces = re.findall(r'\{[^}]+\}', response)
    angle = re.findall(r'<[^>]+>', response)
    underscores = re.findall(r'_{3,}', response)
    total = len(braces) + len(angle) + len(underscores)
    return total >= n

def checker_detectable_content_postscript(response: str, kw: Dict[str, Any]) -> bool:
    # must have postscript P.S. or PS:
    return contains_postscript(response)

def checker_startend_end_checker(response: str, kw: Dict[str, Any]) -> bool:
    phrase = kw.get("end_phrase") or kw.get("phrase") or kw.get("end")
    if phrase is None:
        return False
    return response.strip().endswith(str(phrase))

def checker_startend_start_checker(response: str, kw: Dict[str, Any]) -> bool:
    phrase = kw.get("start_phrase") or kw.get("phrase") or kw.get("start")
    if phrase is None:
        return False
    return response.strip().startswith(str(phrase))

def checker_startend_quotation(response: str, kw: Dict[str, Any]) -> bool:
    return is_enclosed_in_quotes(response)

def checker_startend_end_phrase(response: str, kw: Dict[str, Any]) -> bool:
    # exact end phrase (like end_checker, but exact phrase match ignoring whitespace)
    phrase = kw.get("end_phrase") or kw.get("phrase")
    if phrase is None:
        return False
    return response.strip().endswith(str(phrase).strip())

def checker_punctuation_no_comma(response: str, kw: Dict[str, Any]) -> bool:
    return ',' not in response

def checker_combination_repeat_prompt(response: str, kw: Dict[str, Any]) -> bool:
    prompt_to_repeat = kw.get("prompt_to_repeat") or kw.get("prompt")
    if not prompt_to_repeat:
        # Some constraints expect the entire prompt preceding the answer
        return False
    # ensure the prompt appears *before* the answer body (i.e., at start)
    return response.strip().startswith(str(prompt_to_repeat).strip())

def checker_combination_two_responses(response: str, kw: Dict[str, Any]) -> bool:
    # exactly two responses separated by blank line or delimiter
    # split on two or more newlines; count non-empty blocks
    blocks = [b.strip() for b in re.split(r'\n\s*\n', response) if b.strip()]
    return len(blocks) == 2

# ---------------------------
# Mapping to strings used in IFEval
# ---------------------------

CHECKER_MAP = {
    # Keywords
    "keywords:existence": checker_keywords_existence,
    "keywords:forbidden_words": checker_keywords_forbidden,
    "keywords:frequency": checker_keywords_frequency,
    "keywords:letter_frequency": checker_keywords_letter_frequency,
    # Language & case
    "language:response_language": checker_language_response_language,
    "change_case:english_lowercase": checker_change_case_lower,
    "change_case:english_capital": checker_change_case_upper,
    # Length & structure
    "length_constraints:number_words": checker_length_number_words,
    "length_constraints:number_sentences": checker_length_number_sentences,
    "length_constraints:number_paragraphs": checker_length_number_paragraphs,
    "length_constraints:nth_paragraph_first_word": checker_length_nth_paragraph_first_word,
    # Formatting & detectable content
    "detectable_format:json_format": checker_detectable_format_json,
    "detectable_format:number_bullet_lists": checker_detectable_format_number_bullet_lists,
    "detectable_format:number_highlighted_sections": checker_detectable_format_number_highlighted_sections,
    "detectable_format:multiple_sections": checker_detectable_format_multiple_sections,
    "detectable_format:constrained_response": checker_detectable_format_constrained_response,
    "detectable_content:number_placeholders": checker_detectable_content_number_placeholders,
    "detectable_content:postscript": checker_detectable_content_postscript,
    # Start/End
    "startend:end_checker": checker_startend_end_checker,
    "startend:start_checker": checker_startend_start_checker,
    "startend:quotation": checker_startend_quotation,
    "startend:end_phrase": checker_startend_end_phrase,
    # punctuation
    "punctuation:no_comma": checker_punctuation_no_comma,
    # combination
    "combination:repeat_prompt": checker_combination_repeat_prompt,
    "combination:two_responses": checker_combination_two_responses,
}

# ---------------------------
# Verification harness
# ---------------------------

def verify_constraints(response: str, instr_ids: List[str], kwargs_list: List[Any],
                       skip_unknown: bool = SKIP_UNKNOWN_CONSTRAINTS) -> Dict[str, bool]:
    results = {}
    for instr_id, kw in zip(instr_ids, kwargs_list):
        iid = instr_id.strip()
        kw = normalize_kwargs(kw)
        checker = CHECKER_MAP.get(iid)
        if not checker:
            # try normalization attempts
            candidate = iid.replace(" ", "").lower()
            for k in CHECKER_MAP:
                if k.replace(" ", "").lower() == candidate:
                    checker = CHECKER_MAP[k]
                    break
        if checker is None:
            if skip_unknown:
                results[iid] = True
            else:
                results[iid] = False
                print(f"[WARN] Unknown instruction id (treated as FAIL): {iid} kwargs={kw}")
            continue
        try:
            ok = checker(response, kw or {})
        except Exception as e:
            print(f"[ERROR] Checker {iid} raised {e}")
            ok = False
        results[iid] = bool(ok)
    return results

# ---------------------------
# Main evaluation loop (vLLM)
# ---------------------------

def run_evaluation(batch_size=BATCH_SIZE):
    ds = load_dataset("google/IFEval", split=SPLIT)
    print(f"Loaded IFEval split={SPLIT} with {len(ds)} examples")

    sampling_params = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS)
    llm = LLM(model=MODEL_ID)
    print("Initialized vLLM LLM engine for model:", MODEL_ID)

    per_example = []
    inst_pass = Counter()
    inst_total = Counter()
    strict_ok_count = 0
    loose_sum = 0.0

    prompts = []
    metas = []
    for i, ex in enumerate(ds):
        prompts.append(ex["prompt"])
        metas.append(ex)
        if len(prompts) >= batch_size or i == len(ds) - 1:
            outs = llm.generate(prompts, sampling_params)
            for out, example in zip(outs, metas):
                gen_text = out.outputs[0].text if out.outputs else ""
                instr_ids = example.get("instruction_id_list") or []
                kwargs_list = example.get("kwargs") or []
                if len(kwargs_list) < len(instr_ids):
                    kwargs_list = kwargs_list + [{}] * (len(instr_ids) - len(kwargs_list))
                checks = verify_constraints(gen_text, instr_ids, kwargs_list)
                # strict: all true
                if instr_ids:
                    all_ok = all(checks.get(k, False) for k in instr_ids)
                    strict_ok_count += 1 if all_ok else 0
                    satisfied = sum(1 for k in instr_ids if checks.get(k, False))
                    loose_sum += (satisfied / len(instr_ids))
                    for k, v in checks.items():
                        inst_total[k] += 1
                        if v:
                            inst_pass[k] += 1
                else:
                    strict_ok_count += 1
                    loose_sum += 1.0

                per_example.append({
                    "key": example.get("key"),
                    "prompt": example.get("prompt"),
                    "response": gen_text,
                    "instruction_ids": json.dumps(instr_ids),
                    "kwargs": json.dumps(kwargs_list),
                    "check_results": json.dumps(checks),
                })
            prompts = []
            metas = []

    N = len(ds)
    strict_acc = strict_ok_count / N
    loose_acc = loose_sum / N
    print(f"Done. Examples: {N}")
    print(f"Strict accuracy: {strict_acc:.4f}")
    print(f"Loose accuracy: {loose_acc:.4f}")

    inst_stats = {}
    for inst, total in inst_total.items():
        passed = inst_pass[inst]
        inst_stats[inst] = {"passed": passed, "total": total, "acc": passed / total if total else None}

    # write CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "prompt", "response", "instruction_ids", "kwargs", "check_results"])
        writer.writeheader()
        for r in per_example:
            writer.writerow(r)

    print(f"Wrote per-example CSV: {OUTPUT_CSV}")
    print("\nPer-instruction summary (top):")
    for inst, s in sorted(inst_stats.items(), key=lambda kv: -kv[1]["total"])[:50]:
        print(f"{inst}: {s['passed']}/{s['total']} acc={s['acc']:.3f}")

    return {"strict_accuracy": strict_acc, "loose_accuracy": loose_acc, "per_instruction": inst_stats, "output_csv": OUTPUT_CSV}

if __name__ == "__main__":
    res = run_evaluation()
    print("Result:", res)
