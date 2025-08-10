import torch
import torch.nn as nn

# --- 1. 토큰화 과정 포함한 데이터 준비 ---
# 원본 문장
original_sentence = "나는 밥을 먹었다"

# 어휘집 정의
kor_to_idx = {"<sos>": 0, "나는": 1, "밥을": 2, "먹었다": 3, "<eos>": 4}
eng_to_idx = {"<sos>": 0, "I": 1, "ate": 2, "rice": 3, "<eos>": 4}
idx_to_eng = {v: k for k, v in eng_to_idx.items()}

# 토큰화 과정
print("--- 토큰화 과정 ---")
print(f"원본 문장: {original_sentence}")

# 1단계: 문장을 단어로 분리
tokens = original_sentence.split()
print(f"토큰 분리: {tokens}")

# 2단계: 각 토큰을 인덱스로 변환
token_ids = [kor_to_idx[token] for token in tokens]
print(f"토큰 ID 변환: {token_ids}")

# 3단계: 텐서로 변환
input_tensor = torch.tensor(token_ids)
print(f"텐서 변환: {input_tensor}")
print()
input_vocab_size = len(kor_to_idx)
output_vocab_size = len(eng_to_idx)
embedding_dim = 10

# --- 2. 모델 레이어 정의 (단순화된 트랜스포머 인코더/디코더) ---
# 임베딩 레이어: 단어를 숫자로 변환
embedding = nn.Embedding(num_embeddings=input_vocab_size, embedding_dim=embedding_dim)

# --- 3. 인코더 과정 시뮬레이션: 문맥 벡터 생성 ---
# 입력 문장을 임베딩 벡터로 변환
input_embedded = embedding(input_tensor)

# 가상의 쿼리, 키, 값 벡터
query = input_embedded[0]  # 첫 번째 단어 "나는"
keys = input_embedded      # 모든 단어
values = input_embedded    # 모든 단어

# 어텐션 스코어 계산
attention_scores = torch.matmul(query, keys.T)

# 소프트맥스를 통해 가중치(확률) 계산
attention_weights = torch.softmax(attention_scores, dim=0)

# 문맥 벡터 계산
context_vector = torch.matmul(attention_weights, values)

print("--- 인코더 시뮬레이션 결과 ---")
print(f"어텐션 가중치 (첫 번째 단어): {attention_weights}")
print(f"문맥 벡터 (첫 번째 단어): {context_vector}\n")

# --- 4. 디코더 과정 시뮬레이션: 문장 생성 ---
print("--- 디코더 시뮬레이션: 문장 생성 시작 ---")
generated_indices = []

# 문장 시작 토큰(<sos>)으로 시작
current_input = torch.tensor([0])
max_len = 5

for i in range(max_len):
    # 실제 모델은 여기에서 문맥 벡터와 이전 단어들을 사용하여 예측합니다.
    # 여기서는 단순화를 위해 미리 정의된 가상 로짓(점수)을 사용합니다.
    if i == 0:
        # 첫 번째 단어 예측: "I"를 예측
        logits = torch.tensor([[-0.5, 2.0, -1.0, 0.1, -0.8]])
    elif i == 1:
        # 두 번째 단어 예측: "ate"를 예측
        logits = torch.tensor([[-1.2, -0.9, 2.5, -0.3, -0.1]])
    elif i == 2:
        # 세 번째 단어 예측: "rice"를 예측
        logits = torch.tensor([[-0.8, 0.2, -1.1, 1.8, -0.5]])
    else:
        # 마지막 단어 예측: "<eos>"를 예측
        logits = torch.tensor([[0.1, -0.4, -0.9, 0.5, 3.0]])

    # 가장 높은 점수를 가진 단어의 인덱스 선택
    predicted_idx = torch.argmax(logits, dim=1).item()
    generated_indices.append(predicted_idx)
    
    print(f"{i+1}번째 예측 단어 인덱스: {predicted_idx}")
    
    # <eos> 토큰이 나오면 생성 중단
    if predicted_idx == eng_to_idx["<eos>"]:
        break
    
    current_input = torch.tensor([predicted_idx]) # 다음 예측을 위해 현재 예측된 단어를 입력으로 사용

# --- 5. 결과 출력 ---
predicted_sentence = [idx_to_eng[i] for i in generated_indices]
print(f"\n최종 생성된 문장: {' '.join(predicted_sentence)}")