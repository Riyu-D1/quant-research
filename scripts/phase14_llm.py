#!/usr/bin/env python3
"""Phase-14 LLM 8-K agent — the GPU half (Kaggle; never on the Mac or in CI).

    python scripts/phase14_llm.py score --model allenai/OLMo-2-1124-7B-Instruct

Reads results/phase14/llm/inputs.csv (8-Ks accepted after the model's
release by S&P 500 members; built by `phase14_us.py sec`), fetches each
filing's primary document + EX-99.1 from EDGAR (free, no key), replaces the
company's name and ticker with "the Company" (Glasserman & Lin 2023), asks
the model for a JSON verdict and appends one row per filing to
results/phase14/llm/scores.csv (resumable: filings already scored are
skipped). Scoring the books is `phase14_us.py llm` on Actions.

Dependencies: torch + transformers (>= 4.48 for OLMo 2) + pandas, requests,
pyyaml — all on Kaggle's image; nothing is added to the repo's lock file.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

REPO = Path(__file__).resolve().parents[1]
LLM_DIR = REPO / "results" / "phase14" / "llm"
UA = "quant-research/1.0 (academic research; contact: riyanshdiwan@gmail.com)"
TAGS = ["earnings_beat", "earnings_miss", "guidance_up", "guidance_down", "mna", "leadership_change",
        "financing", "buyback_dividend", "legal_regulatory", "restructuring", "routine"]
PROMPT = (
    "You are an equity analyst. Below is an excerpt of an SEC Form 8-K filed by a US large-cap "
    "company (its name is hidden as 'the Company'). Judge only from the text how this news should "
    "move the Company's stock over the next month relative to the overall market.\n\n"
    "Reply with JSON only, exactly this shape:\n"
    '{{"score": <number from -1 (very negative) to 1 (very positive), 0 if routine>, '
    '"tags": [<up to 3 of: {tags}>], "reason": "<one short sentence>"}}\n\n'
    "8-K items: {items}\n\nExcerpt:\n{text}")
FIELDS = ["accession", "symbol", "accepted", "score", "tags", "reason", "model"]


def strip_html(s: str) -> str:
    s = re.sub(r"(?is)<(script|style).*?</\1>", " ", s)
    s = html.unescape(re.sub(r"(?s)<[^>]+>", " ", s))
    return re.sub(r"\s+", " ", s).strip()


def anonymise(text: str, name: str, symbol: str) -> str:
    """Replace the filer's name (full, without legal suffix, first word)
    and ticker with 'the Company'."""
    base = re.sub(r"[,.]?\s+(inc|corp|corporation|co|company|ltd|plc|holdings?)\.?$", "", name.strip(),
                  flags=re.I)
    words = [name.strip(), base] + ([base.split()[0]] if len(base.split()[0]) >= 4 else [])
    for w in sorted({w for w in words if w}, key=len, reverse=True):
        text = re.sub(re.escape(w), "the Company", text, flags=re.I)
    return re.sub(rf"\b{re.escape(symbol)}\b", "the Company", text)


def parse_reply(s: str) -> tuple[float, list[str], str] | None:
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        score = max(-1.0, min(1.0, float(d.get("score"))))
    except (ValueError, TypeError):
        return None
    tags = [t for t in d.get("tags") or [] if t in TAGS][:3]
    return score, tags, str(d.get("reason", ""))[:300]


class Sec:
    def __init__(self, rps: float = 8.0):
        self.s, self.gap, self.t = requests.Session(), 1.0 / rps, 0.0
        self.s.headers["User-Agent"] = UA

    def get(self, url: str) -> requests.Response | None:
        for k in range(4):
            time.sleep(max(0.0, self.gap - (time.time() - self.t)))
            self.t = time.time()
            r = self.s.get(url, timeout=60)
            if r.status_code == 200:
                return r
            time.sleep(1.5 * (k + 1))
        return None

    def filing_text(self, cik: int, accession: str, primary: str, max_chars: int) -> str:
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
        parts = []
        r = self.get(f"{base}/{primary}")
        if r is not None:
            parts.append(strip_html(r.text))
        idx = self.get(f"{base}/index.json")
        if idx is not None:
            ex = [f["name"] for f in idx.json().get("directory", {}).get("item", [])
                  if re.search(r"ex-?99", f["name"], re.I) and f["name"].lower().endswith((".htm", ".html", ".txt"))]
            if ex:
                r = self.get(f"{base}/{sorted(ex)[0]}")
                if r is not None:
                    parts.append(strip_html(r.text))
        return " ".join(parts)[:max_chars]


def cmd_score(model_id: str, batch: int, limit: int | None) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = yaml.safe_load((REPO / "configs/experiments/phase14.yaml").read_text())["llm"]
    assert model_id == spec["model"], f"the spec predeclares {spec['model']}"
    todo = pd.read_csv(LLM_DIR / "inputs.csv")
    out = LLM_DIR / "scores.csv"
    done = set(pd.read_csv(out)["accession"]) if out.exists() else set()
    todo = todo[~todo["accession"].isin(done)].drop_duplicates("accession")
    if limit:
        todo = todo.head(limit)
    print(f"{len(done)} scored, {len(todo)} to go", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    sec = Sec()
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        rows = list(todo.itertuples())
        for i in range(0, len(rows), batch):
            chunk, prompts = rows[i:i + batch], []
            for r in chunk:
                text = anonymise(sec.filing_text(int(r.cik), r.accession, str(r.primary_doc), spec["max_chars"]),
                                 str(r.name), str(r.symbol))
                msg = PROMPT.format(tags=", ".join(TAGS), items=r.items, text=text or "(no text)")
                prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                                       add_generation_prompt=True))
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3000).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
            for r, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
                p = parse_reply(tok.decode(g, skip_special_tokens=True))
                if p is not None:
                    w.writerow({"accession": r.accession, "symbol": r.symbol, "accepted": r.accepted,
                                "score": p[0], "tags": "|".join(p[1]), "reason": p[2], "model": model_id})
            fh.flush()
            print(f"{i + len(chunk)}/{len(rows)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cmd_score(a.model, a.batch, a.limit)


if __name__ == "__main__":
    main()
