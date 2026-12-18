import math
import unittest
import tempfile

import torch
from llmforge import Forge, ModelConfig, PretrainConfig, pack_tokens
from src.model import apply_rope, precompute_rope_frequencies


def config():
    return ModelConfig(vocab_size=16, hidden_size=16, num_layers=1,
                       num_attention_heads=4, num_kv_heads=2,
                       intermediate_size=32, max_position_embeddings=8)


class FrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            ModelConfig(hidden_size=12, num_attention_heads=4, num_kv_heads=2)
        with self.assertRaises(ValueError):
            ModelConfig(num_kv_heads=0)

    def test_rope_known_rotation_and_norm(self):
        cos, sin = precompute_rope_frequencies(4, 2)
        x = torch.tensor([[[[1., 2., 3., 4.], [1., 2., 3., 4.]]]])
        y = apply_rope(x, cos, sin)
        expected = torch.tensor([math.cos(1)-2*math.sin(1),
                                 math.sin(1)+2*math.cos(1),
                                 3*math.cos(.01)-4*math.sin(.01),
                                 3*math.sin(.01)+4*math.cos(.01)])
        torch.testing.assert_close(y[0, 0, 1], expected)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))

    def test_causality_and_parameter_count(self):
        forge = Forge(config())
        model = forge.build_model().eval()
        first = model(torch.tensor([[3, 4, 5, 6]]))["logits"]
        second = model(torch.tensor([[3, 4, 9, 10]]))["logits"]
        torch.testing.assert_close(first[:, :2], second[:, :2])
        self.assertEqual(model.count_parameters(), config().estimate_parameters()["total"])

    def test_padding_mask_and_loss(self):
        model = Forge(config()).build_model().eval()
        ids = torch.tensor([[3, 4, 0, 0], [0, 0, 3, 4]])
        mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
        out = model(ids, labels=ids, attention_mask=mask)
        ref = model(torch.tensor([[3, 4]]), labels=torch.tensor([[3, 4]]))
        torch.testing.assert_close(out["logits"][0, :2], ref["logits"][0])
        torch.testing.assert_close(out["logits"][1, 2:], ref["logits"][0])
        torch.testing.assert_close(out["loss"], ref["loss"])
        out["loss"].backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_pack_includes_complete_last_block(self):
        result = pack_tokens([[3, 4], [5]], eos_id=2, block_size=5, max_blocks=1)
        self.assertEqual(result.tolist(), [[3, 4, 2, 5, 2]])

    def test_training_and_local_roundtrip(self):
        forge = Forge(config())
        model = forge.build_model()
        train = torch.tensor([[3, 4, 3, 4, 3, 4, 3, 4]] * 4)
        before = forge.evaluate(train)
        history = forge.pretrain(train, PretrainConfig(steps=30, batch_size=2,
                     gradient_accumulation_steps=2, learning_rate=0.01))
        after = forge.evaluate(train)
        self.assertLess(after["loss"], before["loss"])
        self.assertEqual(history[-1]["target_tokens"], 30 * 2 * 2 * 7)
        model.eval()
        with tempfile.TemporaryDirectory() as path:
            forge.save(path)
            restored = Forge.load(path)
            restored.model.eval()
            torch.testing.assert_close(model(train)["logits"], restored.model(train)["logits"])
            self.assertEqual(len(restored.history), 30)

    def test_reject_out_of_vocabulary(self):
        forge = Forge(config())
        forge.build_model()
        with self.assertRaises(ValueError):
            forge.evaluate(torch.tensor([[3, 16]]))


if __name__ == "__main__":
    unittest.main()
