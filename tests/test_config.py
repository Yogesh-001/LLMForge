import unittest

from src.config import ModelConfig, get_base_config


class ConfigTests(unittest.TestCase):
    def test_base_parameter_estimate(self):
        self.assertEqual(get_base_config().estimate_parameters()["total"], 124_668_672)

    def test_invalid_attention_heads(self):
        for params in ({"num_kv_heads": 0}, {"hidden_size": 12, "num_attention_heads": 4, "num_kv_heads": 2},
                       {"num_attention_heads": 0}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                ModelConfig(**params)

    def test_invalid_context_and_token_ids(self):
        for params in ({"max_position_embeddings": 1}, {"eos_token_id": 32000}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                ModelConfig(**params)


if __name__ == "__main__":
    unittest.main()
