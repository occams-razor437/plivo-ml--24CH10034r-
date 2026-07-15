# NOTES

1. Our best configuration uses a custom BPE tokenizer with a vocabulary size of 1024, a context window of 128, a batch size of 12, 4 layers, 6 attention heads, and an embedding dimension of 192.
2. The model uses weight tying to share parameters between the input embeddings and output projection head, which saves 196,608 parameters and allows us to increase the model width.
3. The custom BPE tokenizer provides a 1.79x compression ratio, effectively extending the context window and preventing character fragmentation in multi-byte Hindi characters.
4. We replaced LayerNorm with RMSNorm to reduce compute overhead and speed up CPU training.
5. The model is trained using the AdamW optimizer with weight decay to improve generalization.
6. We implemented a Linear Warmup followed by Cosine Annealing decay for the learning rate, allowing stable training at a high peak learning rate of 2e-3.
7. We applied gradient clipping at 1.0 to prevent gradient explosions and stabilize optimization.
