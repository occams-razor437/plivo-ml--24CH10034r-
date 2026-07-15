# Run Log

This log records the experiments conducted to optimize the GPT-like LLM to achieve the lowest bits per byte (bpb) on the evaluation text under the speedrun constraints.

## Run 1: Baseline Run
- **Hypothesis**: The baseline raw byte tokenizer (vocab 256) is mediocre because Devanagari characters take 3 tokens each, wasting context and token budget.
- **Changes**: Run unmodified starter code.
- **Parameters**: 1,339,840
- **Dev BPB**: 2.3718
- **Conclusion**: Validated baseline performance. Confirmed that BPE tokenization is critical to compress Devanagari characters and optimize parameters.

## Run 2: Trial 1 (Architectural Expansion)
- **Hypothesis**: We can improve bpb by using a BPE tokenizer (vocab 1024), Rotary Position Embeddings (RoPE), SwiGLU activations, RMSNorm, and weight tying with a larger 6-layer model.
- **Changes**: Implemented custom BPE, RoPE, SwiGLU, RMSNorm, and weight tying.
- **Parameters**: 1,982,240
- **Dev BPB**: N/A (Failed during initialization)
- **Conclusion**: Encountered `NameError: name 'RMSNorm' is not defined` and `KeyError: 'head.weight'` due to tied parameters not appearing in `model.named_parameters()`. Fixed code by importing RMSNorm in `train.py` and updating parameter grouping to robustly handle weight tying.

## Run 3: Trial 2 (Tuning Compute Constraints)
- **Hypothesis**: The fixed Run 2 model will converge well, but we need to check training speed on CPU.
- **Changes**: Restarted Run 2 with fixed code (block_size=256, batch_size=16).
- **Parameters**: 1,982,240
- **Dev BPB**: N/A (Aborted early)
- **Conclusion**: Step speed was extremely slow (~1875 ms/step) due to quadratic attention complexity with `block_size = 256` and the python overhead of RoPE/SwiGLU layers on CPU. We need a simpler, CPU-friendly model.

## Run 4: Trial 3 (Optimized & Simplified Model)
- **Hypothesis**: We can achieve both high performance and fast CPU training by reducing sequence length, using standard learned positional embeddings and standard MLP, while keeping RMSNorm, weight tying, and wider embeddings (192 dim).
- **Changes**: Changed `block_size` to 128, `batch_size` to 12, `n_layer` to 4, `n_embd` to 192, and reverted to standard MLP and positional embeddings.
- **Parameters**: 1,999,296
- **Dev BPB**: 2.0066 (at step 2000)
- **Conclusion**: Successfully trained in 946s (~15.8 min) at a stable speed of ~480-520 ms/step. Achieved a massive improvement in Dev BPB (2.0066 vs 2.3718 baseline).
