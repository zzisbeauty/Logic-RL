from transformers import AutoModel, AutoTokenizer  

""" hf 作为模型的推理引擎
"""
  
# try:  
#     model = AutoModel.from_pretrained('/home/Logic-RL/tests/e2e/arithmetic_sequence/model')  
#     tokenizer = AutoTokenizer.from_pretrained('/home/Logic-RL/tests/e2e/arithmetic_sequence/model')  
#     print(f'Model loaded successfully')  
#     print(f'Model config: {model.config}')  
#     print(f'Tokenizer vocab size: {tokenizer.vocab_size}')  
# except Exception as e:  
#     print(f'Model loading failed: {e}')



# 首先导入自定义组件  
from tests.e2e.envs.digit_completion import CharTokenizer
from transformers import AutoModel, AutoTokenizer  
  
try:  
    # 加载模型和 tokenizer  
    model = AutoModel.from_pretrained('/home/Logic-RL/tests/e2e/arithmetic_sequence/model')  
    model = model.cuda()

    tokenizer = AutoTokenizer.from_pretrained('/home/Logic-RL/tests/e2e/arithmetic_sequence/model')
      
    print(f'Model loaded successfully')  
    print(f'Model config: {model.config}')  
    print(f'Tokenizer type: {type(tokenizer)}')  
    print(f'Tokenizer vocab size: {tokenizer.vocab_size}')  
    print(f'Vocabulary: {tokenizer.get_vocab()}')  
      
except Exception as e:  
    print(f'Model loading failed: {e}')