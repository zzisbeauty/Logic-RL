import pandas as pd

df = pd.read_parquet('/home/Logic-RL/tests/e2e/arithmetic_sequence/data/train.parquet')  

# 查看数据结构  
print("数据形状:", df.shape)  
print("\n列名:", df.columns.tolist())  
print("\n数据类型:")  
print(df.dtypes)  
print("\n前几行数据:")  
print(df.head())  
  
# # 查看具体字段内容  
# print("\n查看 prompt 字段示例:")  
# print(df['prompt'].iloc[0])  
# print("\n查看 reward_model 字段示例:")  
# print(df['reward_model'].iloc[0])



# 只取前几行作为示例，避免文件过大  
sample_df = df.head(10)  
  
# 保存为 CSV  
sample_df.to_csv('./train_sample_character.csv', index=False, encoding='utf-8')  
  
print(f"已保存 {len(sample_df)} 行数据到 train_sample.csv")  
print(f"数据列名: {list(sample_df.columns)}")