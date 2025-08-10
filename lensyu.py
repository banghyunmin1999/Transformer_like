import torch
import torch.nn as nn
# <sos> = Start of Sequence (시퀀스 시작)
# <eos> = End of Sequence (시퀀스 끝)
kor_to_idx = {"<sos>": 0, "나는": 1, "밥을": 2, "먹었다": 3, "<eos>:": 4} #<sos> 문장 시작, <eos> 는 문장 끝
eng_to_idx = {"<sos>": 0, "I": 1, "ate": 2, "rice": 3, "<eos>": 4}


input_tensor = torch.tensor([1 ,2, 3])

output_tensor = torch.tensor([1,2,3])

print(f"입력 텐서: {input_tensor}")
print(f"출력 텐서: {output_tensor}")

embedding = nn.Embedding(num_embeddings=len(kor_to_idx), embedding_dim=10)

input_embedded = embedding(input_tensor)

print(f"임베딩된 입력: {input_embedded.size()}")

query = input_embedded[0]
keys = input_embedded
values = input_embedded

attention_score = torch.matmul(query, keys.T)
# 각 요소 설명:

# torch.matmul(): 행렬 곱셈 함수

# 두 텐서를 곱해서 새로운 텐서를 만듦
# query: 질문 벡터

# "지금 어떤 정보를 찾고 있는가?"를 나타냄
# keys: 키 벡터들

# "각 위치에 어떤 정보가 있는가?"를 나타냄
# .T: 전치(Transpose)

# 행과 열을 바꿈 (행렬을 90도 회전)
print(f"\n어탠션 스코어: {attention_score}")

attention_weights = torch.softmax(attention_score, dim=0)
# 각 요소 설명:

# torch.softmax(): 소프트맥스 함수

# 숫자들을 0~1 사이의 확률로 변환
# 모든 값의 합이 1이 됨
# attention_scores: 이전에 계산한 점수들

# 각 위치에 대한 관심도 점수
# dim=0: 0번째 차원(축)을 따라 소프트맥스 적용
print(f"어탠션 가중치: {attention_weights}")

context_vector = torch.matmul(attention_weights, values)
print(f"문맥 벡터: {context_vector}")