set -x
export VLLM_ATTENTION_BACKEND=XFORMERS
# 1. ppo 算法： 脚本使用 verl.trainer.main_ppo 作为训练入口，这是 PPO 算法的实现。PPO 是一种策略梯度方法，通过限制策略更新幅度来保证训练稳定性。
# 2. 配置中定义了两个核心组件：组件1 Actor 模型； 组件2 Critic 模型；两个组件都是使用 qwen 0.5b 模型； Actor 负责生成策略，Critic 负责价值估计。
# 3. FSDP (Fully Sharded Data Parallel) 分布式训练相关配置：配置启用了参数卸载 (param_offload=False) 和梯度卸载，这是 FSDP 的核心特性，允许在有限显存下训练大模型
# 4. vLLM推理引擎 相关配置：使用 vLLM 作为推理引擎，tensor_model_parallel_size=2 表示使用张量并行，gpu_memory_utilization=0.4 控制显存使用率。
# 5. 函数式奖励模型：配置中没有启用神经网络奖励模型 (reward_model.enable 未设置)，而是使用基于规则的函数奖励，这在 GSM8K 数学问题中通过检查答案格式和正确性来计算奖励。
# 6. KL 散度控制： kl_coef=0.001 控制新策略与参考策略之间的 KL 散度，防止策略偏离过远。
# 7. 训练流程控制： 配置了单节点 8 GPU 训练，只运行 1 个训练步骤用于测试。
# 整个训练过程
# 1. 序列生成：Actor 模型生成回答
# 2. 奖励计算：使用函数奖励评估回答质量
# 3. 优势估计：计算 GAE 优势值
# 4. 策略更新：使用 PPO 算法更新 Actor 和 Critic
# 这个配置采用了现代 RL 训练的最佳实践：
# PPO 算法保证稳定性，FSDP 支持大模型训练，vLLM 提供高效推理，函数奖励避免了复杂的奖励模型训练。对于 GSM8K 数学问题，这种配置特别适合，因为数学答案有明确的对错标准。
# critic.ppo_mini_batch_size=1 \ 此参数未使用
python3 -m verl.trainer.main_ppo \
    data.train_files=$HOME/Logic-RL/data/gsm8k/train.parquet \
    data.val_files=$HOME/Logic-RL/data/gsm8k/test.parquet \
    data.train_batch_size=1 \
    data.val_batch_size=1 \
    data.max_prompt_length=128 \
    data.max_response_length=128 \
    actor_rollout_ref.model.path=/home/Logic-RL/Qwen2.5-0.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.grad_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=False \
    critic.model.path=/home/Logic-RL/Qwen2.5-0.5B-Instruct \
    critic.model.enable_gradient_checkpointing=False \
    critic.ppo_micro_batch_size=1 \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.grad_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    +trainer.val_before_train=False \
    trainer.project_name='verl_example_gsm8k' \
    trainer.experiment_name='qwen_e2e_ci_function_rm' \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.total_training_steps=1 $@