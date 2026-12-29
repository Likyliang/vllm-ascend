# DeepSeek-V4.1 Flash image normalization on Ascend

[中文报告](README.zh.md) · [Issue #29126](https://github.com/vllm-project/vllm-ascend/issues/29126) · [Code and four regression cases](https://github.com/Likyliang/vllm-ascend/commit/ee971e04f8908ceb2902b2efa054f3585c4d236d)

We tested two questions on the same checkpoint and images.

- **Does the version change alone reproduce the reported drop?** With default preprocessing on a single node, MMMU-Pro Overall was 46.18% on v0.34.0rc1 and 45.87% on v0.35.0rc1. We did not reproduce the 90+ baseline or the large drop seen with disaggregated prefill and decode.
- **What happens if the renderer sends raw bytes to a worker expecting normalized patches?** On v0.35.0rc1, we deliberately introduced this mismatch. Normalizing the bytes before the worker casts them raised Overall from 23.76% to 45.87% (+22.11 percentage points).

## Five runs on MMMU-Pro

Each cell shows accuracy and the number of correct responses. Each setting has 1,730 questions. [Overall](https://arxiv.org/html/2409.02813v2#S3.SS1) averages Standard 10 and Vision. They use the same question IDs, giving 3,460 responses. Standard 4 is separate.

| Worker | Renderer output | Standard 10 | Vision | Overall | Standard 4 |
| --- | --- | ---: | ---: | ---: | ---: |
| v0.34.0rc1 | Default BF16 | 51.62% (893) | 40.75% (705) | **46.18% (1,598)** | 62.83% (1,087) |
| v0.35.0rc1 | Default BF16 | 52.08% (901) | 39.65% (686) | **45.87% (1,587)** | 63.18% (1,093) |
| v0.35.0rc1 | Forced uint8 | 34.62% (599) | 12.89% (223) | **23.76% (822)** | 44.68% (773) |
| v0.35.0rc1 + patch | Forced uint8 | 51.39% (889) | 40.35% (698) | **45.87% (1,587)** | 63.18% (1,093) |
| v0.35.0rc1 + patch | Default BF16 | 52.02% (900) | 40.64% (703) | **46.33% (1,603)** | 63.58% (1,100) |

With forced uint8 input the patch recovered 290 correct responses on Standard 10 and 475 on Vision, net of regressions. Compared with the unmodified v0.35.0rc1 default path, the patched uint8 run had 12 fewer correct responses on Standard 10 and 12 more on Vision. The equal totals hide those differences. Each condition ran once.

## What we changed

1. The default renderer supplied normalized BF16 patches. In a test-only variant we skipped CPU rescaling and normalization, keeping the same resize, padding, patch order and grids. This sent raw uint8 values in [0, 255] to the same worker. We ran each v0.35.0rc1 worker with this switch on and off. The patch excludes the switch.
2. A cast to the projection dtype preserves the pixel magnitudes. The patch checks for unexpected uint8 before that cast on single images and during shared buffer preparation for packed eager execution and encoder graph replay. It uses FP32 arithmetic and rounds through BF16 to match CPU preprocessing. It leaves floating-point inputs and towers that expect bytes unchanged. If the renderer already cast the raw values to floating point, the check cannot detect them.
3. The [regression tests](../../tests/ut/models/test_deepseek_v41_packed_eager.py) cover single and packed inputs, buffer preparation and input immutability. Four new cases failed before the change and passed afterward. With the checkpoint's projection weights on CPU, all 1,667,072 output values matched the normalized reference after the change. A separate NPU probe matched the CPU lookup table at all 256 levels in eager execution and graph replay.

The [implementation](../../vllm_ascend/models/deepseek_v41/vl_model.py) is based on [5376a033](https://github.com/vllm-project/vllm-ascend/commit/5376a0332b2fb807166f173087eb60653c191acf). The tested implementation and the published patch differ only in a tracking comment.

## Evaluation conditions

- Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8 on one node with eight Ascend 910B4-1 NPUs, TP8, DP1, EP8, CPU Engram offload and colocated prefill and decode. Both release images used the same serving arguments. The older image ran its native preprocessing.
- We enabled encoder ACLGraph with token budgets of 256, 512 and 1,024. Context length was 16,384, client concurrency was 12, and both prefix caching and multimodal processor caching were disabled.
- We used the full [MMMU-Pro test split](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127) and [direct prompts](https://github.com/MMMU-Benchmark/MMMU/blob/e68841074635dfc9817be17059d747c095427fb7/mmmu-pro/prompts.yaml). Standard images followed the order of references in the question and options. Vision received the prompt and the question image.
- All 25,950 requests returned HTTP 200. Request body hashes matched across runs for each setting and question ID. We checked every prediction and correctness flag against the [reference evaluator](https://github.com/MMMU-Benchmark/MMMU/blob/e68841074635dfc9817be17059d747c095427fb7/mmmu-pro/evaluate.py) in dataset order, resetting its random seed to 42 per file.

The client used the following generation settings.

```json
{
  "temperature": 0,
  "seed": 29126,
  "max_tokens": 64,
  "stream": false,
  "chat_template_kwargs": {"thinking": false, "enable_thinking": false}
}
```

## Why the output limit matters

We chose a short output budget for direct answers. In v0.34.0rc1, 17 Standard 10 and **768 Vision** responses hit the limit. The patched uint8 run had 14 and **756** respectively. We retained all responses. The reference evaluator can guess when it cannot extract an option. If every guess is scored as wrong, the two default releases have 1,540 and 1,541 correct responses out of 3,460. The forced uint8 comparison still improves from 22.83% to 44.42%.

To compare with the reported scores, the most useful details would be the evaluation command, the metric and sample count behind each score, the checkpoint, the generation settings and the effective normalization settings on both sides of the disaggregated deployment.
