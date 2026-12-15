# =============================================================
#  실험: 장비가 한 번에 4장만 처리한다면?
#
#  - 같은 초기 가중치에서 '처음 32장만' 실행합니다.
#  - A(32장 1번 갱신)와 기울기 누적 방식을 비교합니다.
# =============================================================

from grad_accum import (
    X_train, y_train, fresh_model, loss_fn, first_layer_weight, LR, BIG
)
import torch

SMALL = 4               # 한 번에 처리할 수 있는 사진 수 (기본 실험은 8)

ACCUM = BIG // SMALL    # 모아야 할 묶음 수 = 32 / SMALL


def run_A_first32():
    """기준: 32장 평균 손실로 한 번 갱신한 직후의 W."""
    model = fresh_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)

    xb, yb = X_train[:BIG], y_train[:BIG]
    optimizer.zero_grad()
    loss_fn(model(xb), yb).backward()
    optimizer.step()
    return first_layer_weight(model)


def run_accum_first32():
    """SMALL장씩 ACCUM번 기울기를 모은 뒤 한 번 갱신 (처음 32장만)."""
    model = fresh_model()       # 저장해 둔 같은 초기 가중치에서 출발
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    step_count = 0

    optimizer.zero_grad()
    for i, start in enumerate(range(0, BIG, SMALL)):   # 처음 32장만
        xb = X_train[start:start + SMALL]
        yb = y_train[start:start + SMALL]

        loss = loss_fn(model(xb), yb)    # SMALL장 평균 손실
        (loss / ACCUM).backward()        # ★ 1/ACCUM 비중으로 기울기 누적

        if (i + 1) % ACCUM == 0:         # ACCUM번째 묶음마다
            optimizer.step()             # 모은 기울기로 한 번 갱신
            optimizer.zero_grad()        # 기울기 지우기
            step_count += 1

    return first_layer_weight(model), step_count


if __name__ == "__main__":
    W_A = run_A_first32()
    W_C, steps = run_accum_first32()
    diff = (W_A - W_C).abs().max().item()

    print(f"한 번에 처리하는 사진 수 : {SMALL}장")
    print(f"모은 묶음 수(ACCUM)      : {ACCUM}개  → 각 손실을 1/{ACCUM}로 반영")
    print(f"총 갱신 횟수             : {steps}번")
    print(f"A 대비 최대 가중치 차이  : {diff:.3e}")
