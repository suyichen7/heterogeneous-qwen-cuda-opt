from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import DATA_DIR, ensure_dirs


BELLE_ARROW = Path(
    r"C:\Users\xyz\.cache\huggingface\datasets\BelleGroup___train_0.5_m_cn\default\0.0.0\29c35e9b56c7fc91f04a613ed33896f7a19bad54\train_0.5_m_cn-train.arrow"
)
WIKITEXT_ARROW = Path(
    r"C:\Users\xyz\.cache\huggingface\datasets\Salesforce___wikitext\wikitext-2-raw-v1\0.0.0\b08601e04326c79dfdd32d625aee71d232d685c3\wikitext-train.arrow"
)


def read_arrow_rows(path: Path) -> list[dict]:
    import pyarrow.ipc as ipc

    with ipc.open_stream(path) as reader:
        table = reader.read_all()
    return table.to_pylist()


def repeat_to_length(text: str, target_tokens: int) -> str:
    # Tokenizers differ; create enough source text and let Qwen benchmark truncation enforce exact length.
    if not text.strip():
        text = "This is an empty source line from the dataset."
    repeat = max(1, target_tokens // max(len(text) // 3, 1))
    return (text.strip() + "\n") * min(repeat + 2, 80)


def belle_prompts(lengths: list[int], samples_per_length: int) -> list[dict]:
    rows = read_arrow_rows(BELLE_ARROW)
    out: list[dict] = []
    cursor = 0
    for length in lengths:
        count = 0
        while count < samples_per_length and cursor < len(rows):
            row = rows[cursor]
            cursor += 1
            instruction = (row.get("instruction") or "").strip()
            extra = (row.get("input") or "").strip()
            if len(instruction) < 8:
                continue
            prompt = instruction if not extra else instruction + "\n" + extra
            out.append(
                {
                    "id": f"belle_len{length}_{count + 1:02d}",
                    "source_dataset": "BelleGroup/train_0.5M_CN",
                    "target_input_tokens": length,
                    "prompt": repeat_to_length(prompt, length),
                }
            )
            count += 1
    return out


def wikitext_prompts(lengths: list[int], samples_per_length: int) -> list[dict]:
    rows = read_arrow_rows(WIKITEXT_ARROW)
    clean = [r["text"].strip() for r in rows if r.get("text") and len(r["text"].strip()) > 80]
    out: list[dict] = []
    cursor = 0
    for length in lengths:
        for i in range(samples_per_length):
            text = clean[cursor % len(clean)]
            cursor += 1
            prompt = (
                "Please read the following public Wikitext passage and summarize its main content. "
                "Then explain what kind of language-model inference workload it represents.\n\n"
                + repeat_to_length(text, length)
            )
            out.append(
                {
                    "id": f"wikitext_len{length}_{i + 1:02d}",
                    "source_dataset": "Salesforce/wikitext-2-raw-v1",
                    "target_input_tokens": length,
                    "prompt": prompt,
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 1024, 2048, 4096])
    parser.add_argument("--samples-per-length", type=int, default=3)
    parser.add_argument("--output", default=str(DATA_DIR / "prompts.jsonl"))
    parser.add_argument("--datasets", nargs="+", default=["belle", "wikitext"], choices=["belle", "wikitext"])
    args = parser.parse_args()

    ensure_dirs()
    rows = []
    if "belle" in args.datasets:
        rows.extend(belle_prompts(args.lengths, args.samples_per_length))
    if "wikitext" in args.datasets:
        rows.extend(wikitext_prompts(args.lengths, args.samples_per_length))
    with open(args.output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
