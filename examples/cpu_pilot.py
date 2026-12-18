"""Local smoke-training example. Synthetic token IDs, not a language model release."""
import torch
from llmforge import Forge, ModelConfig, PretrainConfig

torch.set_num_threads(1)
config = ModelConfig(vocab_size=32, hidden_size=32, num_layers=2,
                     num_attention_heads=4, num_kv_heads=2,
                     intermediate_size=64, max_position_embeddings=16)
forge = Forge(config)
model = forge.build_model()
train = forge.prepare_data(([3, 4, 5, 6] * 16 for _ in range(16)),
                           block_size=16, max_blocks=64)
validation = forge.prepare_data(([3, 4, 5, 6] * 8 for _ in range(3)),
                                block_size=16, max_blocks=6)
print("Parameters:", model.count_parameters())
print("Before:", forge.evaluate(validation))
forge.pretrain(train, PretrainConfig(steps=30, learning_rate=0.003))
print("After:", forge.evaluate(validation))
forge.save("outputs/cpu-pilot")
