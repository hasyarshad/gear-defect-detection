"""Ask a vision-language model, with no training, whether each photo shows a tooth defect, and ask for a box on a few.

    CUDA_VISIBLE_DEVICES=1 python scripts/zero_shot_vlm.py --data ../data/gear-clean --out ../runs/zero_shot/vlm.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

QUESTION = "Is any tooth on this gear broken, chipped or missing? Answer yes or no."
BOX_PROMPT = ("One tooth on this gear is broken, chipped or missing. Locate it and output its bounding box "
              'as JSON in the form {"bbox_2d": [x1, y1, x2, y2]}.')


def ask(model, proc, images, prompt, max_new_tokens):
    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}] for im in images]
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", processor_kwargs={"padding": True}).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return [t.strip() for t in proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--boxes", type=int, default=20, help="defective photos asked for a box")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()

    files, defective = [], []
    for s in ("train", "val", "test"):
        ann = json.loads((args.data / "annotations" / f"{s}.json").read_text())
        with_box = {a["image_id"] for a in ann["annotations"]}
        for im in ann["images"]:
            files.append(args.data / s / "images" / im["file_name"])
            if im["id"] in with_box:
                defective.append(files[-1])
    files = sorted(files, key=lambda p: p.name)
    if args.limit:
        files = [files[i] for i in np.linspace(0, len(files) - 1, args.limit).astype(int)]
    answers = {}
    for i in range(0, len(files), args.batch):
        chunk = files[i:i + args.batch]
        for p, t in zip(chunk, ask(model, proc, [Image.open(p).convert("RGB") for p in chunk], QUESTION, 4)):
            answers[p.name] = t
        if i % 400 == 0:
            print(i, len(files), flush=True)

    defective = sorted(defective, key=lambda p: p.name)
    pick = [defective[i] for i in np.linspace(0, len(defective) - 1, args.boxes).astype(int)]
    boxes = {p.name: ask(model, proc, [Image.open(p).convert("RGB")], BOX_PROMPT, 64)[0] for p in pick}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": args.model, "dtype": "bfloat16", "question": QUESTION, "box_prompt": BOX_PROMPT,
                                    "decoding": "greedy", "answers": answers, "box_answers": boxes}, indent=1))
    print(len(answers), "answers ->", args.out)


if __name__ == "__main__":
    main()
