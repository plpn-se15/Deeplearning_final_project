# =============================================================
# 딥러닝 기말 프로젝트: 기울기 누적 실험
# =============================================================

import copy
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)  # 초기 가중치를 매번 똑같이 만들기 위한 고정값


# -------------------------------------------------------------
# 0단계. 공통 설정값 (과제 2번 항목)
# -------------------------------------------------------------
LR = 0.1          # 학습률
EPOCHS = 5        # 에포크 수
BIG = 32          # A의 배치 크기
SMALL = 8         # B, C의 배치 크기 (장비 제한 가정)


# -------------------------------------------------------------
# 1단계. 데이터 준비
# -------------------------------------------------------------
digits = load_digits()
X = digits.data / 16.0   # 픽셀 값(0~16)을 0~1 범위로 바꿈. 이미 64칸 벡터로 펼쳐져 있음
y = digits.target        # 정답 숫자 0~9

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=1280, stratify=y, random_state=42
)

# numpy 배열 → PyTorch 텐서
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

print("학습 데이터:", X_train.shape, " 테스트 데이터:", X_test.shape)
# 기대 출력: 학습 (1280, 64), 테스트 (517, 64)
# 학습 순서는 섞지 않고 이 순서 그대로 씁니다 → A, B, C 모두 같은 샘플을 같은 순서로 봄


# -------------------------------------------------------------
# 2단계. 모델 만들기 + 초기 가중치 저장
# -------------------------------------------------------------
def make_model():
    return nn.Sequential(
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10),   # 출력 10개 점수(로짓)를 그대로 손실에 넣음
    )

base_model = make_model()
init_state = copy.deepcopy(base_model.state_dict())  # ← 모든 실험의 출발점

def fresh_model():
    """저장해 둔 초기 가중치로 새 모델을 만들어 돌려줌."""
    model = make_model()
    model.load_state_dict(copy.deepcopy(init_state))
    return model

loss_fn = nn.CrossEntropyLoss()  # 기본값이 '평균' 교차 엔트로피


# -------------------------------------------------------------
# 3단계. 도우미 함수
# -------------------------------------------------------------
def first_layer_weight(model):
    """첫 번째 선형 층의 가중치 W를 '복사'해서 돌려줌.
    .clone() 없이 저장하면 학습이 계속될 때 값이 같이 바뀌어 버림!"""
    return model[0].weight.detach().clone()

def evaluate(model):
    """테스트 517장에 대한 정답 수와 정확도."""
    model.eval()
    with torch.no_grad():                    # 평가할 때는 기울기 계산 안 함
        pred = model(X_test).argmax(dim=1)   # 점수가 가장 큰 숫자를 예측값으로
        correct = (pred == y_test).sum().item()
    model.train()
    return correct, correct / len(y_test)


# -------------------------------------------------------------
# 4단계. 실험 A: 32장 평균 손실로 한 번 갱신 (기준)
# -------------------------------------------------------------
def run_A():
    model = fresh_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    step_count = 0
    W_first32 = None

    for epoch in range(EPOCHS):
        for start in range(0, len(X_train), BIG):   # 0, 32, 64, ...
            xb = X_train[start:start + BIG]
            yb = y_train[start:start + BIG]

            optimizer.zero_grad()          # ① 이전 기울기 지우기
            loss = loss_fn(model(xb), yb)  # ② 32장 평균 손실 계산
            loss.backward()                # ③ 기울기 계산 (.grad 에 '더해짐')
            optimizer.step()               # ④ 가중치 갱신
            step_count += 1

            # 첫 32장을 다 처리한 직후 = 첫 번째 갱신 직후
            if W_first32 is None:
                W_first32 = first_layer_weight(model)

    correct, acc = evaluate(model)
    return W_first32, step_count, correct, acc


# -------------------------------------------------------------
# 5단계. 실험 B: 8장 평균 손실로 매번 갱신 
# -------------------------------------------------------------
def run_B():
    model = fresh_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    step_count = 0
    W_first32 = None
    seen = 0   # 지금까지 처리한 사진 수 (첫 32장 시점을 알기 위해)

    for epoch in range(EPOCHS):
        for start in range(0, len(X_train), SMALL):  # 0, 8, 16, ...
            xb = X_train[start:start + SMALL]
            yb = y_train[start:start + SMALL]

            optimizer.zero_grad()          # ① 이전 기울기 지우기 (매번!)
            loss = loss_fn(model(xb), yb)  # ② 8장 평균 손실
            loss.backward()                # ③ 기울기 계산
            optimizer.step()               # ④ 8장마다 바로 가중치 갱신
            step_count += 1

            seen += len(xb)
            # 첫 32장 = 8장 묶음 4개를 처리한 직후 (이미 4번 갱신된 상태)
            if seen == BIG and W_first32 is None:
                W_first32 = first_layer_weight(model)

    correct, acc = evaluate(model)
    return W_first32, step_count, correct, acc


# -------------------------------------------------------------
# 6단계. 실험 C: 8장씩 4번 기울기를 모은 뒤 한 번 갱신
# -------------------------------------------------------------
ACCUM = BIG // SMALL   # 몇 묶음을 모을지 = 32 / 8 = 4

def run_C():
    model = fresh_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    step_count = 0
    W_first32 = None

    for epoch in range(EPOCHS):
        optimizer.zero_grad()   # 에포크 시작 전 깨끗하게
        for i, start in enumerate(range(0, len(X_train), SMALL)):
            xb = X_train[start:start + SMALL]
            yb = y_train[start:start + SMALL]

            # ① 8장 평균 손실
            loss = loss_fn(model(xb), yb)

            # ② 4로 나눠서 backward
            #    (8장 평균 4개를 그냥 더하면 32장 평균의 4배가 되므로,
            #     각 묶음을 1/4 비중으로 반영해야 32장 평균과 같아짐)
            (loss / ACCUM).backward()      # .grad 에 계속 '더해짐' = 누적

            # ③ 4번째 묶음마다(i = 3, 7, 11, ...) 한 번만 갱신하고 지우기
            if (i + 1) % ACCUM == 0:
                optimizer.step()           # 모아 둔 기울기로 갱신
                optimizer.zero_grad()      # 다음 4묶음을 위해 지우기
                step_count += 1

                # 첫 번째 갱신 직후 = 첫 32장을 다 처리한 순간
                if W_first32 is None:
                    W_first32 = first_layer_weight(model)

    correct, acc = evaluate(model)
    return W_first32, step_count, correct, acc


# -------------------------------------------------------------
# 7단계. 실행 + 결과표 출력
# -------------------------------------------------------------
def max_diff(W1, W2):
    if W1 is None or W2 is None:
        return None
    return (W1 - W2).abs().max().item()

if __name__ == "__main__":
    results = {"A": run_A(), "B": run_B(), "C": run_C()}
    W_A = results["A"][0]

    print("\n방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 횟수 | 정답 수/517 | 정확도")
    for name, (W, steps, correct, acc) in results.items():
        d = max_diff(W_A, W)
        d_text = "(아직 미구현)" if d is None else f"{d:.3e}"
        print(f"  {name}  | {d_text:>24} | {steps:>10} | {correct:>9} | {acc:.4f}")

