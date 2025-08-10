import torch
import torch.nn as nn
import torch.nn.functional as F
import math

"""
트랜스포머 어텐션 메커니즘 학습용 코드
- 토큰화부터 문장 생성까지 전체 과정 포함
- 어텐션 메커니즘의 핵심 원리 구현
- 각 단계별 상세한 설명과 출력

nn.Linear 설명:
- 선형 변환 레이어 (Linear Transformation Layer)
- 수식: y = xW + b (x: 입력, W: 가중치 행렬, b: 편향)
- 입력 벡터를 다른 차원의 출력 벡터로 변환
- 예: nn.Linear(10, 5) → 10차원 입력을 5차원 출력으로 변환
- 딥러닝에서 가장 기본적인 레이어 중 하나

nn.Embedding 설명:
- 임베딩 레이어 (Embedding Layer)
- 정수 인덱스를 고정 크기의 벡터로 변환하는 룩업 테이블
- 예: nn.Embedding(1000, 128) → 1000개 단어를 각각 128차원 벡터로 변환
- 단어 "사과"(인덱스 5) → [0.1, -0.3, 0.7, ..., 0.2] (128차원 벡터)
- 학습을 통해 의미적으로 유사한 단어들이 비슷한 벡터를 가지게 됨
"""

class SimpleAttention(nn.Module):
    """
    간단한 어텐션 메커니즘 구현
    Query, Key, Value를 사용한 Self-Attention
    """
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Query, Key, Value 변환을 위한 선형 레이어
        # nn.Linear: 선형 변환 레이어 (y = xW + b)
        # 입력 차원 -> 출력 차원으로 변환하는 가중치 행렬과 편향을 학습
        # 예: nn.Linear(8, 8) = 8차원 입력을 8차원 출력으로 변환
        self.query_linear = nn.Linear(embed_dim, embed_dim)  # 입력을 Query로 변환
        self.key_linear = nn.Linear(embed_dim, embed_dim)    # 입력을 Key로 변환  
        self.value_linear = nn.Linear(embed_dim, embed_dim)  # 입력을 Value로 변환
        
    def forward(self, x):
        """
        x: [seq_len, embed_dim] - 입력 시퀀스
        """
        seq_len, embed_dim = x.shape
        
        # 1. Query, Key, Value 계산
        Q = self.query_linear(x)  # [seq_len, embed_dim]
        K = self.key_linear(x)    # [seq_len, embed_dim]
        V = self.value_linear(x)  # [seq_len, embed_dim]
        
        print(f"Q shape: {Q.shape}, K shape: {K.shape}, V shape: {V.shape}")
        
        # 2. 어텐션 스코어 계산 (Q * K^T)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1))  # [seq_len, seq_len]
        
        # 3. 스케일링 (차원의 제곱근으로 나누기)
        attention_scores = attention_scores / math.sqrt(embed_dim)
        
        print(f"어텐션 스코어 (스케일링 후):\n{attention_scores}")
        
        # 4. 소프트맥스로 확률 변환
        attention_weights = F.softmax(attention_scores, dim=-1)  # [seq_len, seq_len]
        
        print(f"어텐션 가중치 (확률):\n{attention_weights}")
        
        # 5. Value와 가중합 계산
        output = torch.matmul(attention_weights, V)  # [seq_len, embed_dim]
        
        return output, attention_weights

class SimpleTransformer(nn.Module):
    """
    간단한 트랜스포머 모델
    - 임베딩 + 어텐션 + 출력 레이어
    """
    def __init__(self, vocab_size, embed_dim, max_seq_len):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        
        # 단어 임베딩
        # nn.Embedding: 단어 ID를 벡터로 변환하는 룩업 테이블
        # vocab_size개의 단어를 각각 embed_dim 차원의 벡터로 표현
        # 예: 단어 "나는"(ID=3) → [0.2, -0.1, 0.5, 0.8, ...] (embed_dim 길이)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 위치 임베딩 (단어의 순서 정보)
        # nn.Embedding: 위치 정보도 벡터로 변환
        # 첫 번째 위치(0) → 벡터, 두 번째 위치(1) → 다른 벡터
        # 같은 단어라도 문장에서의 위치에 따라 다른 의미를 가질 수 있음
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
        
        # 어텐션 레이어
        self.attention = SimpleAttention(embed_dim)
        
        # 출력 레이어 (어휘 크기로 변환)
        # nn.Linear: 최종 임베딩 벡터를 어휘 크기만큼의 로짓(점수)으로 변환
        # 각 단어에 대한 예측 점수를 계산 (높을수록 해당 단어일 확률이 높음)
        self.output_linear = nn.Linear(embed_dim, vocab_size)
        
    def forward(self, input_ids):
        """
        input_ids: [seq_len] - 토큰 ID 시퀀스
        """
        seq_len = input_ids.shape[0]
        
        # 1. 단어 임베딩
        word_embeddings = self.embedding(input_ids)  # [seq_len, embed_dim]
        
        # 2. 위치 임베딩
        positions = torch.arange(seq_len)
        pos_embeddings = self.pos_embedding(positions)  # [seq_len, embed_dim]
        
        # 3. 단어 + 위치 임베딩 합치기
        embeddings = word_embeddings + pos_embeddings
        
        print(f"임베딩 shape: {embeddings.shape}")
        
        # 4. 어텐션 적용
        attention_output, attention_weights = self.attention(embeddings)
        
        # 5. 출력 로짓 계산
        logits = self.output_linear(attention_output)  # [seq_len, vocab_size]
        
        return logits, attention_weights

def main():
    print("=" * 60)
    print("트랜스포머 어텐션 메커니즘 학습")
    print("=" * 60)
    
    # --- 1. 데이터 준비 및 토큰화 ---
    print("\n--- 1. 토큰화 과정 ---")
    
    # 원본 문장
    korean_sentence = "나는 학교에 간다"
    english_sentence = "I go to school"
    
    print(f"한국어 원본: {korean_sentence}")
    print(f"영어 원본: {english_sentence}")
    
    # 어휘집 정의
    kor_vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "나는": 3, "학교에": 4, "간다": 5}
    eng_vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "I": 3, "go": 4, "to": 5, "school": 6}
    
    # 역방향 어휘집 (인덱스 -> 단어)
    idx_to_eng = {v: k for k, v in eng_vocab.items()}
    
    # 토큰화
    kor_tokens = korean_sentence.split()
    eng_tokens = english_sentence.split()
    
    print(f"한국어 토큰: {kor_tokens}")
    print(f"영어 토큰: {eng_tokens}")
    
    # 토큰 ID 변환
    kor_ids = [kor_vocab[token] for token in kor_tokens]
    eng_ids = [eng_vocab[token] for token in eng_tokens]
    
    print(f"한국어 토큰 ID: {kor_ids}")
    print(f"영어 토큰 ID: {eng_ids}")
    
    # 텐서 변환
    input_tensor = torch.tensor(kor_ids)
    target_tensor = torch.tensor(eng_ids)
    
    print(f"입력 텐서: {input_tensor}")
    print(f"타겟 텐서: {target_tensor}")
    
    # --- 2. 모델 초기화 ---
    print("\n--- 2. 모델 초기화 ---")
    
    vocab_size = len(kor_vocab)
    embed_dim = 8  # 작은 차원으로 설정 (학습용)
    max_seq_len = 10
    
    model = SimpleTransformer(vocab_size, embed_dim, max_seq_len)
    
    print(f"어휘 크기: {vocab_size}")
    print(f"임베딩 차원: {embed_dim}")
    print(f"최대 시퀀스 길이: {max_seq_len}")
    
    # --- 3. 순전파 (Forward Pass) ---
    print("\n--- 3. 어텐션 메커니즘 실행 ---")
    
    with torch.no_grad():  # 학습하지 않고 추론만
        logits, attention_weights = model(input_tensor)
    
    print(f"출력 로짓 shape: {logits.shape}")
    print(f"어텐션 가중치 shape: {attention_weights.shape}")
    
    # --- 4. 어텐션 가중치 분석 ---
    print("\n--- 4. 어텐션 가중치 분석 ---")
    print("각 단어가 다른 단어들에게 주는 관심도:")
    
    for i, token in enumerate(kor_tokens):
        print(f"\n'{token}' 단어의 어텐션:")
        for j, other_token in enumerate(kor_tokens):
            weight = attention_weights[i, j].item()
            print(f"  -> '{other_token}': {weight:.3f}")
    
    # --- 5. 다음 단어 예측 ---
    print("\n--- 5. 다음 단어 예측 ---")
    
    # 마지막 위치의 로짓으로 다음 단어 예측
    last_logits = logits[-1]  # 마지막 단어 위치의 출력
    predicted_probs = F.softmax(last_logits, dim=0)
    predicted_id = torch.argmax(predicted_probs).item()
    
    print(f"각 단어별 예측 확률:")
    for word, idx in eng_vocab.items():
        if idx < len(predicted_probs):
            prob = predicted_probs[idx].item()
            print(f"  {word}: {prob:.3f}")
    
    print(f"\n가장 높은 확률의 단어: {idx_to_eng.get(predicted_id, 'Unknown')}")
    
    # --- 어텐션 히트맵 시각화 (텍스트로) ---
    print("\n어텐션 히트맵 (숫자가 클수록 관심도 높음):")
    print("     ", end="")
    for token in kor_tokens:
        print(f"{token:>8}", end="")
    print()
    
    for i, token in enumerate(kor_tokens):
        print(f"{token:>5}", end="")
        for j in range(len(kor_tokens)):
            weight = attention_weights[i, j].item()
            print(f"{weight:>8.3f}", end="")
        print()
    
    # --- 6. 간단한 문장 생성 시뮬레이션 ---
    print("\n--- 6. 문장 생성 시뮬레이션 ---")
    
    # 시작 토큰으로 시작
    generated_ids = [eng_vocab["<sos>"]]
    max_gen_len = 5
    
    print("생성 과정:")
    print(f"시작: {idx_to_eng[generated_ids[0]]}")
    
    for step in range(max_gen_len):
        # 현재까지 생성된 시퀀스를 입력으로 사용
        current_input = torch.tensor(generated_ids)
        
        with torch.no_grad():
            # 영어 어휘로 새 모델 생성 (실제로는 디코더 사용)
            eng_model = SimpleTransformer(len(eng_vocab), embed_dim, max_seq_len)
            logits, _ = eng_model(current_input)
        
        # 마지막 위치에서 다음 단어 예측
        next_logits = logits[-1]
        next_probs = F.softmax(next_logits, dim=0)
        next_id = torch.argmax(next_probs).item()
        
        # 생성된 단어 추가
        generated_ids.append(next_id)
        next_word = idx_to_eng.get(next_id, 'Unknown')
        
        print(f"Step {step + 1}: {next_word} (확률: {next_probs[next_id]:.3f})")
        
        # <eos> 토큰이면 생성 종료
        if next_id == eng_vocab["<eos>"]:
            break
    
    # 최종 생성된 문장
    generated_words = [idx_to_eng.get(id, 'Unknown') for id in generated_ids[1:]]  # <sos> 제외
    print(f"\n최종 생성된 문장: {' '.join(generated_words)}")
    
    print("\n" + "=" * 60)
    print("학습 완료!")
    print("=" * 60)

if __name__ == "__main__":
    main()