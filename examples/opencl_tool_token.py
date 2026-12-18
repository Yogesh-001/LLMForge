"""Synthetic next-token tool routing on CPU or custom GPU kernels.

Run from repo root: python -m examples.opencl_tool_token
Not a general natural-language/tool-use benchmark. Test identifiers are
held out; intent words and prompt templates are shared by design.
"""
import argparse
import time
import numpy as np

from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_token import OpenCLTokenTrainer, numpy_step, evaluate

INTENTS = {
    "get_ticket": ("read", "show", "fetch"),
    "create_ticket": ("create", "open", "add"),
    "search_ticket": ("find", "search", "lookup"),
    "close_ticket": ("close", "resolve", "finish"),
    "no_tool": ("explain", "describe", "discuss"),
}
TEMPLATES = ("please {verb} ticket {entity}", "{verb} the ticket {entity}",
             "{verb} ticket {entity} now")
CONTEXT = 5


def build_task():
    def rows(ids):
        return [(template.format(verb=verb, entity=entity).split(), tool)
                for tool, verbs in INTENTS.items() for verb in verbs
                for entity in ids for template in TEMPLATES]
    train = rows(("alpha", "bravo", "charlie", "delta"))
    test = rows(("echo", "foxtrot"))
    vocabulary = ["<pad>", "<unk>"] + sorted(
        {word for prompt, target in train for word in prompt} | set(INTENTS))
    ids = {word: i for i, word in enumerate(vocabulary)}
    assert not {tuple(p) for p, _ in train} & {tuple(p) for p, _ in test}
    def encode(data):
        features = np.zeros((len(data), CONTEXT*len(ids)), dtype=np.float32)
        labels = np.empty(len(data), dtype=np.int32)
        for i, (prompt, target) in enumerate(data):
            tokens = (["<pad>"]*CONTEXT + prompt)[-CONTEXT:]
            for pos, token in enumerate(tokens):
                features[i, pos*len(ids) + ids.get(token, ids["<unk>"])] = 1
            labels[i] = ids[target]
        return features, labels
    return encode(train), encode(test), vocabulary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="", help="GPU name substring; default all")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("--steps must be between 1 and 1000")
    (x, y), (xt, yt), vocabulary = build_task()
    rng = np.random.default_rng(21)
    w1 = rng.normal(scale=0.1, size=(x.shape[1], 32)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(32, len(vocabulary))).astype(np.float32)
    lr = np.float32(0.35)
    print("Synthetic tool-token routing. Test identifiers unseen; verbs/templates shared.")
    print(f"Train={len(y)}, held-out={len(yt)}, vocabulary={len(vocabulary)}, parameters={w1.size+w2.size}")
    print("Initial held-out:", evaluate(xt, yt, w1, w2))
    first = numpy_step(x, y, w1, w2, lr)
    a, b = w1.copy(), w2.copy()
    start = time.perf_counter()
    for _ in range(args.steps):
        a, b = numpy_step(x, y, a, b, lr)
    print(f"CPU avg step (ms): {(time.perf_counter()-start)*1000/args.steps:.6f}")
    print("CPU held-out:", evaluate(xt, yt, a, b))
    if args.cpu_only:
        return
    devices = [d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if not devices:
        raise SystemExit("No matching OpenCL GPU")
    failed = False
    for device in devices:
        print("\nGPU:", device.name)
        try:
            trainer = OpenCLTokenTrainer(device, x, y, w1, w2)
            trainer.step(lr)
            for actual, expected in zip(trainer.weights(), first):
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
            print("First update vs CPU: PASSED")
            trainer.reset_weights(w1, w2)
            start = time.perf_counter()
            for _ in range(args.steps):
                trainer.step(lr)
            trainer.finish()
            print(f"GPU-resident avg step (ms): {(time.perf_counter()-start)*1000/args.steps:.6f}")
            ga, gb = trainer.weights()
            np.testing.assert_allclose(ga, a, rtol=2e-3, atol=2e-4)
            np.testing.assert_allclose(gb, b, rtol=2e-3, atol=2e-4)
            print("Final weights vs CPU: PASSED")
            print("GPU-trained held-out (NumPy evaluation):", evaluate(xt, yt, ga, gb))
        except Exception as exc:
            failed = True
            print("FAILED:", exc)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
