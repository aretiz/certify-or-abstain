#!/usr/bin/env python3
"""Generate repeated LLM responses with resume-safe row-level logging."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd


FIELDS = [
    "prompt_id",
    "replicate",
    "task",
    "backend",
    "model",
    "temperature",
    "seed",
    "expected_answer",
    "extracted_answer",
    "correct",
    "failed",
    "status",
    "latency_seconds",
    "output_text",
    "error",
]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["mock", "openai", "hf"], required=True)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--scorer", choices=["numeric", "exact", "json"], default="numeric")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--mock-failure-rate", type=float, default=0.05)
    parser.add_argument("--limit-prompts", type=int, default=None)
    return parser.parse_args()


def stable_seed(base, prompt_id, replicate):
    digest = hashlib.sha256(f"{base}|{prompt_id}|{replicate}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def normalize_numeric(value):
    text = str(value).strip().replace(",", "")
    if "/" in text and re.fullmatch(r"[-+]?\d+\s*/\s*[-+]?\d+", text):
        numerator, denominator = text.split("/")
        return Decimal(numerator.strip()) / Decimal(denominator.strip())
    return Decimal(text)


def extract_answer(text, scorer):
    text = str(text).strip()
    if scorer == "json":
        json.loads(text)
        return text
    final = re.findall(r"FINAL\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    candidate = final[-1].strip() if final else text.strip().splitlines()[-1].strip()
    if scorer == "numeric":
        numbers = re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[-+]?\d+)?", candidate.replace(",", ""))
        if not numbers:
            raise ValueError("no numeric answer found")
        return numbers[-1].replace(" ", "")
    return " ".join(candidate.lower().split())


def score_output(text, expected, scorer):
    try:
        extracted = extract_answer(text, scorer)
        if scorer == "json":
            return extracted, True
        if scorer == "numeric":
            correct = normalize_numeric(extracted) == normalize_numeric(expected)
        else:
            correct = extracted == " ".join(str(expected).lower().split())
        return extracted, bool(correct)
    except (ValueError, InvalidOperation, ZeroDivisionError, json.JSONDecodeError):
        return "", False


class MockBackend:
    def __init__(self, args):
        self.args = args

    def generate(self, prompt, expected, call_seed):
        rng = random.Random(call_seed)
        prompt_effect = (call_seed // 997 % 11 - 5) / 1000
        failure_rate = min(max(self.args.mock_failure_rate + prompt_effect, 0), 0.95)
        if rng.random() >= failure_rate:
            return f"FINAL: {expected}"
        try:
            wrong = normalize_numeric(expected) + Decimal(rng.choice([-2, -1, 1, 2]))
            return f"FINAL: {wrong}"
        except Exception:
            return "FINAL: INVALID"


class OpenAIBackend:
    def __init__(self, args):
        try:
            from openai import OpenAI
        except ImportError as error:
            raise SystemExit("Install optional dependency: pip install openai") from error
        kwargs = {}
        if args.base_url:
            kwargs["base_url"] = args.base_url
        self.client = OpenAI(**kwargs)
        self.args = args

    def generate(self, prompt, expected, call_seed):
        del expected, call_seed
        response = self.client.responses.create(
            model=self.args.model,
            input=prompt,
            temperature=self.args.temperature,
            max_output_tokens=self.args.max_output_tokens,
        )
        return response.output_text


class HuggingFaceBackend:
    def __init__(self, args):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise SystemExit(
                "Install optional dependencies: pip install torch transformers accelerate"
            ) from error
        self.torch = torch
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, device_map="auto", torch_dtype="auto"
        )

    def generate(self, prompt, expected, call_seed):
        del expected
        self.torch.manual_seed(call_seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(call_seed)
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = prompt
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        output = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=self.args.temperature,
            max_new_tokens=self.args.max_output_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def get_backend(args):
    if args.backend == "mock":
        return MockBackend(args)
    if args.backend == "openai":
        return OpenAIBackend(args)
    return HuggingFaceBackend(args)


def existing_keys(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    frame = pd.read_csv(path, usecols=["prompt_id", "replicate"])
    return set(zip(frame["prompt_id"].astype(str), frame["replicate"].astype(int)))


def append_row(path, row):
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def main():
    args = arguments()
    prompts = pd.read_csv(args.prompts)
    required = {"prompt_id", "prompt", "expected_answer"}
    missing = sorted(required - set(prompts.columns))
    if missing:
        raise SystemExit(f"Prompt file missing columns: {missing}")
    if prompts["prompt_id"].duplicated().any():
        raise SystemExit("prompt_id must be unique")
    if args.limit_prompts is not None:
        prompts = prompts.iloc[: args.limit_prompts].copy()
    if not (0 <= args.mock_failure_rate <= 1):
        raise SystemExit("--mock-failure-rate must be in [0,1]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = existing_keys(args.out)
    backend = get_backend(args)
    total = len(prompts) * args.replicates
    completed = len(done)
    print(f"Target rows={total}; already present={completed}", flush=True)

    for item in prompts.itertuples(index=False):
        prompt_id = str(item.prompt_id)
        task = str(getattr(item, "task", "unknown"))
        expected = str(item.expected_answer)
        for replicate in range(args.replicates):
            key = (prompt_id, replicate)
            if key in done:
                continue
            call_seed = stable_seed(args.seed, prompt_id, replicate)
            started = time.monotonic()
            output_text = ""
            error_text = ""
            status = "error"
            for attempt in range(args.max_retries + 1):
                try:
                    output_text = backend.generate(str(item.prompt), expected, call_seed)
                    status = "ok"
                    break
                except Exception as error:
                    error_text = f"{type(error).__name__}: {error}"
                    if attempt >= args.max_retries:
                        break
                    time.sleep(min(30.0, 2.0**attempt + random.random()))
            extracted, correct = score_output(output_text, expected, args.scorer) if status == "ok" else ("", False)
            row = {
                "prompt_id": prompt_id,
                "replicate": replicate,
                "task": task,
                "backend": args.backend,
                "model": args.model,
                "temperature": args.temperature,
                "seed": call_seed,
                "expected_answer": expected,
                "extracted_answer": extracted,
                "correct": int(correct),
                "failed": int(not correct),
                "status": status,
                "latency_seconds": time.monotonic() - started,
                "output_text": output_text,
                "error": error_text,
            }
            append_row(args.out, row)
            completed += 1
            if completed % 20 == 0 or completed == total:
                print(f"[{completed}/{total}] rows written", flush=True)
    print(f"Wrote: {args.out.resolve()}")


if __name__ == "__main__":
    main()
