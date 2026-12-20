"""Run from repo root: python -m examples.opencl_linear --device Iceland

Synthetic regression tests the compute backend, not language-model quality.
"""
import argparse
import time
import numpy as np

from llmforge.opencl_backend import gpu_devices, OpenCLLinearTrainer, reference_step, numpy_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="", help="GPU name substring; default all GPUs")
    parser.add_argument("--tile", type=int, choices=(8, 16), default=16)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("--steps must be between 1 and 1000")
    rng = np.random.default_rng(42)
    # Non-multiple dimensions deliberately validate edge tiles.
    x = rng.normal(size=(129, 65)).astype(np.float32)
    teacher = rng.normal(scale=0.1, size=(65, 33)).astype(np.float32)
    initial = rng.normal(scale=0.02, size=teacher.shape).astype(np.float32)
    target = x @ teacher
    test_x = rng.normal(size=(67, 65)).astype(np.float32)
    test_target = test_x @ teacher
    lr = 0.5
    first = reference_step(x, initial, target, lr)

    # Warm up the reference, then time the same full training loop.
    numpy_step(x, initial, target, np.float32(lr))
    weights = initial.copy()
    start = time.perf_counter()
    for _ in range(args.steps):
        _, _, _, weights = numpy_step(x, weights, target, np.float32(lr))
    cpu_elapsed = (time.perf_counter() - start) * 1000

    def heldout_loss(w):
        return float(np.mean((test_x @ w - test_target) ** 2))

    print(f"Shape: X={x.shape}, W={initial.shape}, steps={args.steps}, tile={args.tile}")
    print(f"CPU average training-step wall time: {cpu_elapsed / args.steps:.6f} ms")
    print(f"Initial held-out MSE: {heldout_loss(initial):.8f}")
    print(f"CPU final held-out MSE: {heldout_loss(weights):.8f}")
    devices = [d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if not devices:
        raise SystemExit("No matching OpenCL GPU detected")
    failed = False
    for device in devices:
        print("\nGPU:", device.name)
        try:
            setup_start = time.perf_counter()
            trainer = OpenCLLinearTrainer(device, x, initial, target, args.tile)
            trainer.finish()
            print(f"One-time GPU setup and upload: {(time.perf_counter()-setup_start)*1000:.6f} ms")
            trainer.step(lr)
            snapshot = trainer.snapshot()
            for name in ("prediction", "dx", "dw", "weights"):
                np.testing.assert_allclose(getattr(snapshot, name), getattr(first, name),
                                           rtol=1e-4, atol=1e-5)
            print("Forward, dX, dW and weight update: PASSED")
            trainer.reset_weights(initial)  # identical initial model after warm-up
            start = time.perf_counter()
            for _ in range(args.steps):
                trainer.step(lr)
            trainer.finish()
            elapsed = (time.perf_counter() - start) * 1000
            final = trainer.weights()
            np.testing.assert_allclose(final, weights, rtol=1e-4, atol=1e-5)
            print(f"GPU-resident average training-step wall time: {elapsed / args.steps:.6f} ms")
            print(f"GPU final held-out MSE: {heldout_loss(final):.8f}")
            print("Final weights vs CPU: PASSED")
            print("No host tensor copies inside measured GPU training loop.")
        except Exception as exc:
            failed = True
            print(f"FAILED: {exc}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
