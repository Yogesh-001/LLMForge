"""Evaluate a saved Medic adapter checkpoint on the untouched test split.

No training, no checkpoint modifications. Reports constrained diagnosis and
teacher-forced answer metrics; not a free-generation or treatment test.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

from examples.opencl_medic_train import (
    LABELS, jsonl, load_dataset, encode, pack, diagnosis_mask, evaluate,
)
from examples.opencl_medic_sft_pilot import StackPilot
from llmforge.opencl_backend import gpu_devices
from llmforge.qwen_checkpoint import Checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--device", default="Iceland")
    args = p.parse_args()
    dataset, checkpoint, out = map(Path, (args.dataset, args.checkpoint, args.save_dir))
    if out.exists():
        p.error("save-dir exists; choose a new directory")
    report = json.loads((checkpoint / "report.json").read_text(encoding="utf-8"))
    sets, digest = load_dataset(dataset)
    if digest != report["dataset_sha256"]:
        raise ValueError("Dataset changed since training")
    rows = [r for r in jsonl(dataset / "diagnoses.jsonl") if r["split"] == "test"]
    if not rows:
        raise ValueError("No test records")
    attempts = {r["case_id"]: r for r in jsonl(dataset / "attempts.jsonl") if r["split"] == "test"}
    seen = set()
    for row in rows:
        if row["case_id"] in seen:
            raise ValueError("Duplicate test case")
        seen.add(row["case_id"])
        a = attempts[row["source_case"]]
        if (a["status"] != "confirmed" or a["clean"]["choice"] != a["expected"]
                or a["faulty"]["choice"] == a["expected"]
                or a["restoration"]["choice"] != a["expected"]):
            raise ValueError("Invalid test restoration provenance")
        label = row["output"]["diagnosis"]
        expected = (("no_failure", "clean_control") if label == "no_failure" else
                    ("insufficient_evidence", "redacted_unknown") if label == "insufficient_evidence" else
                    (a["fault"], "controlled_restoration"))
        if (label, row["verification"]) != expected or label not in LABELS:
            raise ValueError("Invalid test diagnosis provenance")
    for split, other in sets.items():
        for key in ("source_case", "input", "family"):
            if {r[key] for r in rows} & {r[key] for r in other}:
                raise ValueError(f"Test/{split} overlap: {key}")
    print(f"Test: {len(rows)} examples / {len({r['source_case'] for r in rows})} source cases", flush=True)
    print("Test labels:", dict(Counter(r["output"]["diagnosis"] for r in rows)), flush=True)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    if not hasattr(tok, "encode"):
        tok = tok.compile()
    ck = Checkpoint(args.model_dir)
    pad = ck.config["eos_token_id"]
    encoded = [encode(tok, r) for r in rows]
    # Preserve enough context for all splits, without silently truncating.
    needed = max(len(full)-1 for _, full in encoded)
    for other in sets.values():
        needed = max(needed, max(len(encode(tok, r)[1])-1 for r in other))
    context = ((needed+15)//16)*16
    if context > 256:
        raise ValueError(f"Need context {context}; maximum 256")
    cases = [pack(s, f, context, pad) for s, f in encoded]
    masks = [diagnosis_mask(tok, r, s, f) for r, (s, f) in zip(rows, encoded)]
    devices = [d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if len(devices) != 1:
        raise ValueError("Select exactly one GPU")
    model = StackPilot(devices[0], ck, cases[0], report["rank"],
                       len(report["layers"]), max(len(c[2]) for c in cases))
    if list(range(model.start, model.layers)) != report["layers"]:
        raise ValueError("Adapter layer mismatch")
    with np.load(checkpoint / "medic_adapters.npz", allow_pickle=False) as state:
        keys = {f"layer_{model.start+i}.{name}"
                for i in range(model.count) for name in model.shapes}
        if set(state.files) != keys:
            raise ValueError("Adapter key mismatch")
        for i in range(model.count):
            for name, shape in model.shapes.items():
                arr = state[f"layer_{model.start+i}.{name}"]
                if arr.shape != tuple(shape) or not np.isfinite(arr).all():
                    raise ValueError("Invalid adapter shape or values")
        print("Evaluating BASE MODEL (may take several minutes)...", flush=True)
        base, base_preds = evaluate(model, tok, rows, cases, pad, True, masks)
        print("BASE TEST:", json.dumps(base), flush=True)
        for i in range(model.count):
            model.select(i)
            for name in model.shapes:
                arr = np.ascontiguousarray(state[f"layer_{model.start+i}.{name}"], dtype=np.float32)
                model.cl.enqueue_copy(model.queue, model.weights[name], arr, is_blocking=True)
    print("Evaluating TRAINED MEDIC (may take several minutes)...", flush=True)
    trained, preds = evaluate(model, tok, rows, cases, pad, True, masks)
    print("TRAINED TEST:", json.dumps(trained), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("test_report.json", {"baseline": base, "trained": trained,
                       "dataset_sha256": digest, "context": context,
                       "scope": "held-out synthetic traces; constrained labels, teacher-forced tokens"}),
                       ("base_test_predictions.json", base_preds),
                       ("trained_test_predictions.json", preds)):
        (out / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Saved results:", out, flush=True)


if __name__ == "__main__":
    main()
