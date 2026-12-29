# Prompt prefix reuse for Qwen4 (and Qwen3-Next): chat turns

Gated DeltaNet models keep a recurrent state per sequence, which cannot be rebuilt from cached KV
blocks. Until now, DynaLM turned the prefix cache off for them, so every chat turn computed the
whole history again. Now the transformer keeps checkpoints of the recurrent state, and a new
prompt reuses the cached KV up to the longest checkpoint it starts with.

## How it works

- **Checkpoints:** up to 8 are kept, least recently used dropped. Each one is a copy of the state
  (about 60 MiB for Qwen4-35B-A3B) for one token prefix.
- **Two checkpoints per request:**
  - At the last 16-token block boundary before the prompt's final token. The copy is taken inside
    the pass that crosses that position, so the pass is the same as without the cache. A chat
    client sends the earlier turns again with every new message, so the next turn starts from
    here.
  - At the last block boundary the reply passed while decoding. This is saved when the request
    finishes, and helps clients that send the reply back unchanged. Qwen4's chat template
    rewrites earlier replies (it drops the thinking), so for Qwen4 chats the first checkpoint is
    the one that matters.
- **What a state copy holds:** the conv and delta-rule state, the sparse-attention indexer keys,
  and the PLE token and convolution history.
- **Matching:** a new prompt reuses the cached KV only up to a checkpoint, which is always a block
  boundary.

## Measurements

- **Setup:**
  - Machine: Apple M4 Pro, 24 GB, on AC power. Each server start waited for a load average below
    3, and no other benchmark ran at the same time.
  - Model: Qwen4-35B-A3B UD-Q4_K_M with `--experts-from-disk` (4.8 GB expert cache), CPU.
  - Client: `tools/bench/chat_turns.py`, which runs two conversations of 3 turns each. Each turn
    is greedy with 96 output tokens, and the whole history is sent each time. Prompts are 868 to
    1323 tokens.
- **Builds:** "main" is DynaLM main (`c1fef94`); "new" is this branch.
- **Rounds:** round 3 ran both builds back to back in the same session. Round 2 ran the same new
  build and gave similar times. Round 1 used an earlier version of this change and is not in the
  table.

First-token time per turn, in ms (round 3):

| turn | main, default | new, default | main, `--int8-decode 0` | new, `--int8-decode 0` |
|---|---:|---:|---:|---:|
| A1 (1228 tokens) | 13030 | 13306 | 15610 | 15392 |
| A2 | 14138 | **2100** | 16047 | **2114** |
| A3 | 14020 | **1044** | 16408 | **1500** |
| B1 (868 tokens) | 8800 | 8801 | 10241 | 10160 |
| B2 | 9157 | **2115** | 10580 | **1971** |
| B3 | 9353 | **1266** | 10828 | **1327** |

- **First turns:** the same as main, within run-to-run noise.
- **Later turns:** 4.3x to 13x faster. They compute only the previous reply, the new message and
  at most 16 tokens before them.

### Same output?

- **With `--int8-decode 0`:** every turn of both conversations gave exactly the same text
  (reasoning and answer) as main, in all three rounds. DD-053 says outputs do not depend on how
  rows are batched in this mode.
- **With the default `--int8-decode` (64 rows on ARM):**
  - First turns are the same as main.
  - Later turns can differ: 3 of 4 did in rounds 2 and 3, each time the same way. With a reused
    prefix, the prompt's last pass has a different number of rows, which can cross the 64-row
    int8 limit. Matmuls of up to 64 rows use int8 activations, which round differently. This is
    the same batching effect DD-053 describes for int8 decode.
  - The new build gives the same text every time: rounds 2 and 3 matched.

Not measured: peak memory. The checkpoints can use up to 8 x 60 MiB, plus one 60 MiB copy per
decoding request (taken at each block boundary).
