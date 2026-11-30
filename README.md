# Context-Frame Vault & Delta Vault

Experimental KV-cache memory compression architecture built in Python and PyTorch on a frozen 12-layer GPT-2 (`768d`).

## Motivation

Standard autoregressive attention scales KV-cache memory linearly with context length, creating a major memory bottleneck during long-context inference. This project tests whether key information from a prompt can be compressed into a tiny, fixed set of memory slots—without fine-tuning the base model—and updated dynamically when facts change mid-context.

## Architecture Overview

- **Context-Frame Vault (v1.8):** Compresses incoming context representations into a fixed budget of **8 vault slots** instead of retaining the full KV history.
- **Delta Vault (v2.0):** Extends the vault with dynamic state updates so overwritten facts replace stale values rather than causing recall collisions.

## Benchmark Results

Evaluated on cloud GPUs using a frozen 12-layer GPT-2 (`768d`):

| Metric | Result |
| :--- | :--- |
| Base Model | Frozen GPT-2 (12-layer, 768d) |
| Vault Capacity | 8 memory slots |
| KV-Cache Memory Saved | **94.2%** |
| Static Passkey Recall (English) | **96.7%** |
| Dynamic State-Update Recall (Delta Vault) | **73.3%** |

## Quick Start

1. Open `context_frame_vault.py` in Google Colab (T4 GPU or higher recommended) or run locally with PyTorch installed:

   ```bash
   pip install torch transformers
   python context_frame_vault.py
   ```

2. Run the evaluation cells/script to reproduce the static passkey and dynamic state-update benchmarks.

## Current Limitations & Next Steps

- **Dynamic update gap:** Static recall is strong (96.7%), while dynamic state overwrites sit at 73.3%—improving overwrite precision without adding latency overhead is the main active problem.
- **Scaling:** Testing multi-head memory slot allocations, longer sequence lengths, and larger open-weights models beyond GPT-2.
                                                   
