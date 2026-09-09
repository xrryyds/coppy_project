# 当前实现：Rescued-group GRPO

更新时间：2026-09-06

本文只记录当前算法和活动实验。

## 算法

每个 prompt 先生成 8 条普通 rollout。奖励全部低于 `1.0` 的 8/8 全错组进入强制首 token 救援：候选池按基础模型概率排序，每轮尝试 8 个候选，最多 3 轮；一旦某组出现正确轨迹，后续轮次不再生成该组。

救援成功后不使用独立 CE、FILL 或 `ft_gap` 损失，而是：

1. 从原组 8 个槽位中均匀随机选择一个位置，随机数由 data-loader seed、global step 和稳定组序号确定。
2. 只将优先级最高的正确强制轨迹写入该位置，保留原 UID 和组身份。
3. 将整个组重新路由至普通 GRPO，并从 SDPO/FILL 路由中排除。
4. 组内形成 1 条正确、7 条错误；在 `norm_adv_by_std_in_grpo=False` 时，正确轨迹优势为 `+0.875`，每条错误轨迹为 `-0.125`。
5. 未获救的 8/8 全错组继续从 GRPO、SDPO 和 FILL 损失中排除。

强制生成会预填 response prefix 和 forced token，因此这些位置没有真实 rollout log-probability。重新计算 old-policy log-probability 后，代码仅在全部预填位置令 `rollout_log_probs = old_log_probs`，使 token-level importance weight 精确为 1，同时保留 GRPO 梯度。该模式禁止 rollout-correction bypass。

救活替换后会重新执行 DP token-length balancing，并同步重排 reward、reward extra 和所有 batch 字段，再刷新 `global_token_num` 与图像序列元数据。

实现入口：

- 核心路由：`sdpo/SDPO/verl/trainer/ppo/ray_trainer.py::_maybe_rescue_all_fail_groups`
- 配置：`token_roll.train_rescued_with_grpo=True`
- 完整实验：`sdpo/SDPO/run_rescue_grpo_math3ep.sh`
- 10 步探针：`sdpo/SDPO/run_rescue_grpo_probe.sh`

## 当前配置

- 模型：Qwen3-8B
- 训练集：MATH train，7,498 个 prompt
- 验证集：GSM8K test 1,319 + MATH-500 500
- 训练：3 epoch，702 step
- train batch：32 prompts
- rollout：每 prompt 8 条
- PPO mini-batch：8 prompts
- learning rate：`1e-6`
- PPO clip high：`0.28`
- `norm_adv_by_std_in_grpo=False`
- token-level rollout IS，阈值 `2.0`
- 强制候选：8 token/round，3 rounds，最多 24 次/全错组
- `fill_coef=0`
- SDPO：关闭
- `ppo_max_token_len_per_gpu=16384`
- 8 × NVIDIA H20，FSDP；rollout 为 4 副本 × TP2
- SGLang `gpu_memory_utilization=0.7`
- 验证间隔：50 step
- checkpoint：关闭

## Smoke 验证

10 步 validation-free 探针已通过：

- 共救活并路由 6 个组至 GRPO。
- 6 个强制位置全部完成 rollout probability 校正。
- `n_fill_winners=0`、`fill_token_cnt=0`、`fill_loss=0`、`fill_ft_gap=0`。
- `lambda_sdpo=0`、`sdpo_sample_frac=0`、`empty_target_batch=1`。
- `actor/grad_norm`：`0.0755–0.1641`。
- `actor/entropy`：`0.2060–0.2943`。
- 最大 GPU allocated/reserved memory：`58.20/70.98 GB`。
- 无 OOM，10/10 step 完整输出。

探针日志：`runs/rescue_grpo_math3ep/probe_10steps.log`

## 活动实验

运行标识：`rescuegrpo-math3ep`

主日志：`runs/rescue_grpo_math3ep/rescue_grpo_math_3ep.log`

对照：相同 MATH-only、seed、训练网格的已完成普通 GRPO 与 CE-FILL 实验。最终导出按 step 对齐的准确率、actor entropy、first-token diversity、reward、response length、rescue rate、gradient、GPU memory 和 timing 曲线。验证准确率只使用实际验证 step，不对缺失 step 插值。
