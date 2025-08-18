from vllm import LLM  

try:  
    llm = LLM(model='/home/Logic-RL/Qwen2.5-0.5B-Instruct',   
              gpu_memory_utilization=0.6,
              tensor_parallel_size=1)  
    print('vLLM initialization successful')  
except Exception as e:  
    print(f'vLLM initialization failed: {e}') 