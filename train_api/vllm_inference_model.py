from vllm import LLM 

""" 使用 vLLM 推理引擎加载模型
"""

try:  
    llm = LLM(model='/home/Logic-RL/tests/e2e/arithmetic_sequence/model',   
              gpu_memory_utilization=0.6,
              tensor_parallel_size=1)  
    print('vLLM initialization successful')  
except Exception as e:
    print(f'vLLM initialization failed: {e}')
