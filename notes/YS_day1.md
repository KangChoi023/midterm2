## Day 1 — 시퀀스 특강: RNN → LSTM → Attention → Transformer 로 1초 뒤 위치 예측

### 1교시 · 영상을 시퀀스로 — 추적 ID 와 궤적

**키워드**: `추적 (track · ID)`, `궤적 (trajectory)`, `tracks.csv`, `창 (window) 과거 20 → 미래 10`, `make_windows`

**개요**: 탐지(`predict`)는 프레임을 한 장씩 따로 봐서 "같은 사람" 을 모른다. 추적(`track`, ByteTrack)은 같은 사람에게 같은 ID 를 붙여 사람마다 **위치의 시퀀스(궤적)** 를 만든다. 오늘은 궤적을 "과거 20칸(2초) → 미래 10칸(1초)" 창으로 잘라 학습 문제로 바꾸고, 같은 문제로 MLP · RNN · LSTM · Seq2Seq · Transformer 를 비교한다.

**한눈에 보기**
영상 → `track` (ID) → 사람마다 (cx, cy) 시퀀스 → 창 자르기 `X (N, 20, 2)` · `Y (N, 10, 2)`
> 창 = 궤적에서 연속 30칸을 잘라 앞 20칸은 입력, 뒤 10칸은 정답으로 쓰는 것 — 한 칸씩 밀며 여러 개를 만든다
- **FPS 10** → 한 칸 = 0.1초 · 20칸 = 2초 · 10칸 = 1초
- **사람 구분** → `(video, id)` 둘 — ID 는 영상마다 1 부터 다시 센다
- ⚠ 프레임이 끊긴 곳(`np.diff(frame) != 1`)을 넘는 창은 만들지 않는다

**핵심 용어**
- **추적(tracking)**: 앞 프레임의 상자와 지금 상자를 짝지어 같은 사람에게 같은 번호(track ID)를 붙이는 일 — `persist=True` 로 앞 프레임 기억을 유지
- **궤적(trajectory)**: 한 사람의 시간 순서 위치 목록 — 한 줄 = 한 프레임의 한 사람
- **창(window)**: 궤적에서 잘라낸 (과거 20칸, 미래 10칸) 한 쌍 — 학습 문제 하나
- **ByteTrack**: 오늘 쓰는 추적기 (`tracker="bytetrack.yaml"`)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `YOLO.track()` | `det.track(frame, persist=True, classes=[0], conf=0.3, tracker="bytetrack.yaml")` | 탐지 + ID 붙이기 |
| `make_windows()` | `make_windows(df, past=20, future=10)` | 궤적 표 → X · Y · K 묶음 |

**핵심 내용**

#### 탐지 vs 추적
> 탐지 = 사진 한 장마다 사람 찾기 / 추적 = 앞 프레임의 기억을 들고 같은 사람에게 같은 ID 를 붙이기
- **결과** → 탐지는 상자 · 클래스 · 점수, 추적은 거기에 `r.boxes.id` 가 더해진다
- **핵심 인자** → `persist=True` — 없으면 매 프레임 새로 시작해 ID 가 계속 바뀐다
- **왜** → 한 사람의 움직임을 시간 순서로 모아야 "다음 위치" 를 예측할 수 있다
- ⚠ 같은 셀을 다시 돌릴 때 `det = YOLO(...)` 를 지우면 앞 실행의 추적 기억이 남아 ID 가 이어 붙는다

#### 궤적 표와 창 만들기
> `tracks.csv` 한 줄 = 한 프레임의 한 사람 (video · frame · id · cx · cy · w · h · conf) → 사람별로 모아 30칸 창으로 자른다
- **크기** → 영상 7개 · 사람 62명 · 6,032줄 (10 FPS · 폭 768)
- **창 개수** → 길이 L 칸이면 L − 30 + 1 개 (예: 43칸 → 14개)
- **예** → 6칸 + 34칸으로 끊긴 궤적 → 앞 조각 0개, 뒤 조각 34 − 30 + 1 = 5개
- ⚠ 30칸 미만인 사람은 창이 0개 — 그냥 건너뛴다

**기본 사용형태**
```python
r = det.track(frame, persist=True, classes=[0], conf=0.3, tracker="bytetrack.yaml", verbose=False)[0]
if r.boxes.id is not None:
    for (cx, cy, w, h), tid in zip(r.boxes.xywh.tolist(), r.boxes.id.int().tolist()):
        trails.setdefault(tid, []).append((f, cx, cy))
X, Y, K = make_windows(tracks)          # (N, 20, 2) · (N, 10, 2) · (N,)
```

**연결**
- [YE D6·1교시 추적이란](#/ye/6/1) — 같은 "ID 로 프레임을 잇기" 를 IoU 로 직접 만들었다
- [YE D6·2교시 ByteTrack](#/ye/6/2) — 오늘은 만든 추적기 대신 `track` 이 준 ID 의 궤적을 쓴다

**상세 학습**
#### 이 교시에서 답하는 질문
지금까지 YOLO 는 사진 한 장에 답했다. "1초 뒤 어디로 갈까" 를 맞히려면 시간 순서 데이터가 필요하다. 추적이 그 데이터(궤적)를 만들어 준다.

#### 개념 1 · 추적 = 이름표 붙여 따라가기
- **비유**: 탐지는 "사진마다 사람 수 세기", 추적은 "사람마다 이름표 붙여 따라가기"
- **① 이름표**: ID 가 있어야 한 사람의 움직임을 모을 수 있다
- **② 끊김**: ID 번호가 1, 2, 3 처럼 이어지지 않고 건너뛸 수 있다 — 추적기가 잠깐 나타났다 사라진 상자에도 번호를 쓰기 때문
<<CODE 1-c1 | people_walk 80프레임을 추적하고 사람마다 지나온 길 그리기>>
<<CODE 1-c2 | 영상별 사람 수 · 궤적 길이 요약>>

#### 개념 2 · 창 자르기
- **무엇**: 궤적 위에서 30칸짜리 자를 한 칸씩 밀며 앞 20칸 = 입력, 뒤 10칸 = 정답
- **왜 끊김을 넘지 않나**: 프레임이 비면 0.1초 간격이 깨져 속도가 거짓이 된다
<<CODE 1-c4 | people / ID 1 한 사람에서 창 하나 잘라 보기 (43칸 → 창 14개)>>

#### 한 번에 정리
추적 = 탐지 + 프레임을 잇는 ID(`persist=True`) → 궤적 → 20칸 → 10칸 창. 사람은 `(video, id)` 로 구분한다.
- ⚠ ① `persist` 빠뜨림 ② ID 만으로 사람 구분 ③ 끊긴 프레임을 넘는 창

**연관 문제**

### 2교시 · PyTorch 로 시퀀스 학습 준비 — 텐서 모양 · 기준선 · 첫 모델

**키워드**: `이동량 (dx, dy)`, `오프셋`, `(B, T, F)`, `ADE · FDE`, `정지 · 등속 기준선`, `fit`

**개요**: 위치 그대로가 아니라 **이동량(입력)** 과 **마지막 위치 기준 오프셋(정답)** 으로 바꿔 "어디에 있나" 가 아니라 "어떻게 움직이나" 를 배우게 한다. 사람 단위로 train / val / test 를 나누고, 신경망 없는 기준선(정지 · 등속)과 ADE · FDE 로 평가한다. 첫 모델 MLP 와 오늘 모든 모델이 쓸 학습 함수 `fit` 을 만든다.

**한눈에 보기**
입력 = 위치 차이 ÷ 10 · 정답 = (미래 위치 − 마지막 위치) ÷ 10 · 평가 = ADE · FDE (px)
> ADE = 미래 10칸 거리 오차의 평균 · FDE = 마지막 칸(1초 뒤) 거리 오차 — 작을수록 좋다
- **텐서** → `(B, T, F)` = (배치 64, 시간 20 또는 10, 특징 2)
- **나누기** → test = people 영상 · val = 나머지 사람의 20% · train = 나머지 80% + 좌우 뒤집기
- **기준선** → 정지 · 등속이 못 이기면 모델을 쓸 이유가 없다
- ⚠ 창 단위로 섞어 나누면 같은 사람이 train · val 에 같이 들어가 점수가 부풀려진다

**핵심 용어**
- **이동량(delta)**: 지금 위치 − 앞 위치 (첫 칸은 0) — 화면 어디서 걷든 같은 걸음 = 같은 숫자
- **오프셋(offset)**: 마지막 관찰 위치에서 얼마나 떨어졌나 — 예측을 "지금 여기서부터" 로
- **ADE · FDE**: Average · Final Displacement Error — 예측 경로와 실제 경로의 px 거리
- **기준선(baseline)**: 신경망 없이 만든 단순 예측 (정지 · 등속)

**이 교시에서 만드는 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `to_tensors()` | `to_tensors(X, Y)` | 위치 → 이동량(입력) · 오프셋(정답) ÷ UNIT |
| `ade_fde()` | `ade_fde(pred, true)` | (ADE px, FDE px) |
| `MLPPredictor` | `MLPPredictor(hidden=128)` | 40개 숫자를 펴서 넣는 첫 모델 |
| `fit()` | `fit(model, epochs=30, lr=2e-3, batch=64, seed=0)` | 학습 + val ADE 최고 가중치로 복원 |

**핵심 내용**

#### 이동량 · 오프셋으로 바꾸기
> 입력 = `np.diff` 이동량 ÷ 10 · 정답 = `Y − X[:, -1:]` ÷ 10 — 위치 자체가 아니라 움직임을 배우게 하는 변환
- **왜** → 왼쪽 위에서 걷든 오른쪽 아래에서 걷든 같은 걸음 = 같은 숫자
- **UNIT = 10** → 숫자가 0 근처가 되어 학습이 안정
- **뒤집기** → x 에 −1 을 곱해 train 을 2배로 (val · test 는 그대로)
- ⚠ val 까지 뒤집으면 평가가 실제와 달라진다

#### ADE · FDE 와 기준선
> 신경망이 이겨야 할 상대 — 정지(오프셋 0) · 등속(최근 3칸 평균 이동량 × 1…10)
- **교안 실행 예 (val)** → 정지 ADE 19.3 · FDE 34.3 / 등속 13.4 · 24.7
- **읽는 법** → 정지의 FDE = "1초 동안 평균 몇 px 움직였나"
- ⚠ 등속은 생각보다 강하다 — 모델의 목표는 멈춤 · 감속 · 휘어 걷기 같은 등속이 못 맞히는 부분

#### MLP — 순서를 자리로만 아는 첫 모델
> `Flatten` 으로 20×2 = 40개 숫자를 펴서 `Linear → ReLU → Linear` — 시간 순서를 구조로 모른다
- **매개변수** → (40×128+128) + (128×20+20) = 5,248 + 2,580 = 7,828
- **교안 실행 예** → val ADE 10.8 · FDE 19.4 (등속 13.4 · 24.7 보다 낮음)
- ⚠ 입력 길이가 고정 — 과거 30칸으로 바꾸면 모델을 새로 만들어야 한다

**기본 사용형태**
```python
Xtr, Ytr = to_tensors(X_all[is_train], Y_all[is_train])
torch.manual_seed(0); mlp = MLPPredictor()
hist = fit(mlp, epochs=30)               # val ADE 가 가장 낮은 epoch 의 가중치로 돌아감
RESULTS["MLP"] = ade_fde(mlp(Xva), Yva)
```

**연결**
- [NN D4·2교시 옵티마이저 구현](#/nn/4/2) — `zero_grad → backward → step` 학습 세 줄은 같다
- [NN D4·5교시 과적합](#/nn/4/5) — val 로 가장 좋은 epoch 을 고르는 이유

**상세 학습**
#### 이 교시에서 답하는 질문
1교시 창을 모델에 넣기 전에, 숫자를 어떻게 바꾸고 · 어떻게 나누고 · 무엇과 비교할지 정한다. 이 틀이 3~6교시에 그대로 쓰인다.

#### 개념 1 · 사람 단위 나누기
- **비유**: 같은 문제집의 답을 시험 전에 본 학생의 점수는 믿을 수 없다
- **① 겹침**: 한 칸씩 민 창들은 거의 같은 데이터
- **② 누수**: 창을 섞어 나누면 같은 사람이 train 과 val 에 모두 들어간다
- **③ 그래서**: 사람(`K`) 단위로 나눈다 — 사람 수 train 32 · val 7 · test 6 (교안 실행 예)
<<CODE 2-c1 | 위치 → 이동량 · 오프셋으로 바꾸고 사람 단위로 나누기>>

#### 개념 2 · 기준선과 지표
- **식**: 칸마다 `(pred − true).norm()` × UNIT → ADE = 평균 · FDE = 마지막 칸
<<CODE 2-c2 | ADE · FDE 함수와 정지 · 등속 기준선>>

#### 개념 3 · DataLoader 와 MLP
<<CODE 2-c3 | DataLoader 로 배치 꺼내기 · MLP 모델 (매개변수 7,828)>>
<<CODE 2-c8 | MLP 학습 곡선과 지금까지의 성적표>>

#### 한 번에 정리
입력은 이동량, 정답은 오프셋, 텐서는 `(B, T, F)`, 나누기는 사람 단위, 평가는 ADE · FDE vs 등속, 학습은 `fit`. 3교시부터는 모델만 바꿔 끼운다.
- ⚠ `view(-1, FUT, 2)` 를 빠뜨리면 정답과 모양이 달라 MSE 가 엉뚱하게 계산된다 (경고만 나올 수 있음)

**연관 문제**

### 3교시 · RNN — 기억을 들고 한 칸씩

**키워드**: `RNN`, `은닉 상태 h`, `순환 (recurrent)`, `tanh`, `batch_first`, `RNNPredictor`

**개요**: RNN 은 같은 계산을 칸마다 반복하며 **기억 h** 하나를 다음 칸으로 넘긴다. 같은 가중치를 모든 칸에서 다시 쓰므로 매개변수 수가 입력 길이와 무관하다. `nn.RNN` 을 for 문으로 펼쳐 같은 결과가 나옴을 확인하고, 마지막 h 에 `Linear` 를 붙여 미래 10칸을 내는 예측기를 만든다.

**한눈에 보기**
$$h_t = \tanh(x_t W_{ih}^\top + b_{ih} + h_{t-1} W_{hh}^\top + b_{hh})$$
> 마지막 h = 20칸 전체를 거쳐 온 요약 — 여기에 `Linear(H, 20)` → `view(-1, 10, 2)` 로 미래 10칸
- **같은 가중치 재사용** → 20칸이든 50칸이든 매개변수 수 같음 (MLP 와 다름)
- **out vs h_n** → `out` = 칸마다 h `(B, T, H)` · `h_n` = 마지막 h `(층, B, H)` → `out[:, -1] == h_n[0]`
- ⚠ `batch_first=True` 를 빼면 `(T, B)` 를 배치로 착각해 모양은 맞는데 엉뚱하게 학습된다

**핵심 용어**
- **은닉 상태(hidden state, h)**: 지금까지의 요약(기억) 벡터
- **순환(recurrent)**: 앞 칸의 h 가 $W_{hh}$ 를 거쳐 다음 칸으로 들어가는 구조
- **tanh**: 값을 −1 ~ 1 로 눌러 주는 활성화

**이 교시에서 만드는 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `nn.RNN()` | `nn.RNN(2, hidden, batch_first=True)` | 순환 층 — `out, h_n` 반환 |
| `RNNPredictor` | `RNNPredictor(hidden=64)` | RNN + Linear 예측기 `(B, 20, 2) → (B, 10, 2)` |

**핵심 내용**

#### RNN 한 칸의 계산
> h 는 "앞 기억(× $W_{hh}$) + 지금 입력(× $W_{ih}$)" 을 섞어 tanh 로 누른 것
- **식** → 위 식, $x_t$ `(B, 2)` · $h_{t-1}$ `(B, H)` · $W_{ih}$ `(H, 2)` · $W_{hh}$ `(H, H)`
- **손 계산 검증** → for 문으로 펼친 값과 `nn.RNN` 의 최대 차이 2.98e-08 (교안 실행 예)
- **처음 기억** → 0
- ⚠ 같은 셀을 반복 실행해도 가중치는 안 바뀐다 — 학습할 때만 바뀐다

#### RNNPredictor 의 크기
> `nn.RNN(2, 64)` + `Linear(64, 20)` — 입력이 길어져도 크기는 그대로
- **매개변수** → W_ih 64×2 + W_hh 64×64 + 편향 64×2 = 4,352 · Linear 64×20+20 = 1,300 → 합 5,652 (MLP 7,828 보다 작음)
- **교안 실행 예** → val ADE 10.8 · FDE 19.5 — MLP (10.8 · 19.4) 와 비슷
- ⚠ `forward` 에서 `.view(-1, FUT, 2)` 를 빼면 `(B, 20)` 을 돌려줘 정답과 모양이 안 맞는다

**기본 사용형태**
```python
class RNNPredictor(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.rnn = nn.RNN(2, hidden, batch_first=True)
        self.head = nn.Linear(hidden, FUT * 2)
    def forward(self, x):
        out, h = self.rnn(x)
        return self.head(out[:, -1]).view(-1, FUT, 2)
```

**연결**
- [2교시 MLP](#/ys/1/2) — 같은 `fit` · 같은 지표로 비교
- [4교시 RNN 의 한계 → LSTM](#/ys/1/4) — 먼 과거를 얼마나 느끼는지 재 본다
- [NN D3·1교시 수치 미분](#/nn/3/1) — 학습에서 "기울기" 가 하는 일

**상세 학습**
#### 이 교시에서 답하는 질문
MLP 는 시간 순서를 "자리" 로만 안다. 시간 순서를 구조로 아는 모델 — 칸마다 기억을 넘기는 RNN — 이 같은 문제를 어떻게 푸나.

#### 개념 1 · 기억 h 를 넘기는 반복
- **비유**: 걷는 모습을 볼 때 지금 한 걸음만이 아니라 지금까지 어떻게 걸어왔는지를 함께 기억한다
- **① 한 칸**: 입력 $x_t$ 와 앞 기억 $h_{t-1}$ 를 섞는다
- **② 반복**: 같은 $W_{ih}$ · $W_{hh}$ 로 20번
- **③ 요약**: 마지막 $h_{20}$ 이 20칸의 요약
<<CODE 3-c2 | H = 4 짜리 작은 RNN 을 for 문으로 펼쳐 nn.RNN 과 비교>>

#### 개념 2 · 예측 그림으로 보기
<<CODE 3-c7 | val 문제 3개 — 과거 · 실제 미래 · 등속 · RNN 예측 그리기>>

#### 한 번에 정리
RNN = 같은 계산 + 넘겨받는 기억 h. 매개변수가 길이와 무관하고 마지막 h 가 과거 전체의 요약. 그런데 20칸 전 정보가 마지막 h 에 얼마나 남을까 — 4교시에서 잰다.
- ⚠ `out`(모든 칸)과 `h_n`(마지막) 혼동

**연관 문제**

### 4교시 · RNN 의 한계 → LSTM — 기울기 소실과 게이트

**키워드**: `기울기 소실 (vanishing gradient)`, `LSTM`, `셀 상태 c`, `forget · input · output 게이트`, `nn.LSTMCell`, `lstm_step`

**개요**: 출력을 입력의 각 칸으로 미분해 "과거 몇 칸 전까지 느끼나" 를 재 보면 RNN 은 먼 과거로 갈수록 기하급수로 작아진다(기울기 소실). LSTM 은 기억을 **셀 상태 c(컨베이어 벨트)** 로 지키고 **게이트 3개**(0 ~ 1 값)로 쓰고 · 지우고 · 내보내는 양을 조절한다. 게이트 계산을 손으로 구현해 `nn.LSTMCell` 과 맞춘다.

**한눈에 보기**
$$c_t = f \odot c_{t-1} + i \odot g \qquad h_t = o \odot \tanh(c_t)$$
> c 로 가는 길은 f 를 곱하는 것뿐 — f 가 1 에 가까우면 기울기가 거의 그대로 먼 과거까지 전달된다
- **게이트** → f(forget: 지난 기억을 남길 양) · i(input: 새 후보 g 를 쓸 양) · o(output: c 를 내보낼 양) — sigmoid, g 는 tanh
- **한 번에 계산** → `z = x@W_ih.T + b_ih + h@W_hh.T + b_hh` 를 4등분 — **순서 i, f, g, o**
- **대가** → 매개변수 약 4배 (RNN(2,64) 4,352 → LSTM(2,64) 17,408)
- ⚠ 곱하기는 행렬곱 `@` 가 아니라 원소별 `*`

**핵심 용어**
- **기울기 소실**: 먼 과거의 학습 신호가 거듭된 곱셈으로 0 에 가까워지는 현상
- **셀 상태(cell state, c)**: 오래 갈 기억 — 곱하기 · 더하기만 거쳐 흐른다
- **게이트(gate)**: sigmoid 로 0 ~ 1 사이 "얼마나 통과시킬지" 를 정하는 문

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `step_influence()` | `step_influence(model, x)` | 출력이 과거 각 칸에 얼마나 민감한가 (기울기 크기) |
| `nn.LSTM()` | `nn.LSTM(2, hidden, batch_first=True)` | `out, (h_n, c_n)` 반환 |
| `lstm_step()` | `lstm_step(x, h, c, W_ih, W_hh, b_ih, b_hh)` | LSTM 한 칸을 손으로 — `nn.LSTMCell` 과 같아야 함 |
| `LSTMPredictor` | `LSTMPredictor(hidden=64)` | LSTM + Linear 예측기 |

**핵심 내용**

#### 기울기 소실
> 입력 $x_1$ 이 출력에 닿으려면 tanh 와 $W_{hh}$ 를 19번 거친다 — 거칠 때마다 1 보다 작은 수가 곱해지면 급격히 작아진다
- **식** → 0.8¹⁹ ≈ 0.014 · 0.5¹⁰ ≈ 0.001 (0.5¹⁰ = 1/1024)
- **교안 실행 예 (RNN, 마지막 칸 = 1)** → 10칸 전 0.0377 · 20칸 전 0.0088 · 40칸 전 0.00274
- **결과** → RNN 은 최근 몇 칸 위주로 예측
- ⚠ 영향력을 재려면 `x.clone().requires_grad_(True)` 후 `backward()` — `x.grad` 가 칸별 기울기

#### LSTM 의 게이트
> f · i · o 세 문이 "지울지 · 쓸지 · 내보낼지" 를 입력마다 다르게 정한다
- **영향력 비교 (교안 실행 예)** → 20칸 전 RNN 0.0088 vs LSTM 0.1832 · 40칸 전 0.00274 vs 0.2395
- **성능** → val ADE 10.7 · FDE 18.9 — RNN 과 차이는 작다 (1초 예측엔 최근 칸이 가장 중요)
- **forget 평균** → 0.49 (교안 실행 예) — 기억을 꽤 자주 새로 쓴다
- ⚠ `out, h = lstm(x)` 로 받으면 h 자리에 `(h, c)` 튜플이 들어간다 → `out, (h, c)`

**기본 사용형태**
```python
z = x @ W_ih.T + b_ih + h @ W_hh.T + b_hh      # (B, 4H)
i, f, g, o = z.chunk(4, dim=-1)                 # 순서 i, f, g, o
i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
c_new = f * c + i * g
h_new = o * torch.tanh(c_new)
```

**연결**
- [3교시 RNN](#/ys/1/3) — 같은 식에서 기억을 두 개(h · c)로 나눈 것
- [NN D2·1교시 계산 그래프](#/nn/2/1) — 곱셈 · 덧셈 노드로 기울기가 흐르는 방식

**상세 학습**
#### 이 교시에서 답하는 질문
3교시 RNN 은 20칸 전 정보가 마지막 h 에 얼마나 남는지 몰랐다. 직접 재 보면 거의 없다 — LSTM 은 어떻게 고치나.

#### 개념 1 · 기울기 소실을 눈으로 재기
- **비유**: 전화 전달 게임 — 열아홉 사람을 거치면 처음 말은 거의 사라진다
- **① 곱셈 사슬**: 칸마다 작은 수가 곱해진다
- **② 로그 눈금**: 막대가 왼쪽(먼 과거)으로 갈수록 계속 내려간다
<<CODE 4-c1 | 학습된 RNN 의 칸별 영향력 — 60칸 입력으로 재기>>

#### 개념 2 · LSTM 의 모양과 크기
<<CODE 4-c2 | nn.LSTM 의 출력 · 가중치 모양 · RNN 대비 매개변수 4배>>

#### 개념 3 · 학습 후 비교와 게이트 보기
<<CODE 4-c7 | LSTM 학습 · 칸별 영향력 RNN vs LSTM>>
<<CODE 4-c8 | 학습된 LSTM 의 게이트를 lstm_step 으로 꺼내 보기>>

#### 한 번에 정리
RNN 은 기울기 소실로 먼 과거를 배우기 어렵고, LSTM 은 셀 상태 + 곱하기 · 더하기 길 + 게이트(f · i · o) 로 기억을 지킨다. 대가는 매개변수 약 4배.
- ⚠ 게이트 순서 (i, f, g, o) 혼동 — 모양은 맞는데 값이 틀린다

**연관 문제**

### 5교시 · Seq2Seq + Attention — 미래를 한 칸씩, 과거를 골라 보며

**키워드**: `Seq2Seq`, `인코더 · 디코더`, `병목 (bottleneck)`, `Attention`, `점수 → softmax → 가중합`, `dot_attention`

**개요**: Seq2Seq 는 인코더가 과거 20칸을 읽어 기억 (h, c) 를 만들고, 디코더가 그 기억에서 출발해 **미래를 한 칸씩** 이어 쓴다. 과거 전체가 벡터 하나를 지나야 하는 **병목**을 풀기 위해, 디코더가 인코더의 모든 칸 기억을 보고 필요한 칸에 가중치를 주는 **Attention** 을 붙인다.

**한눈에 보기**
점수 $s_t = h \cdot k_t$ → 가중치 $w = \mathrm{softmax}(s)$ → 문맥 $\mathrm{ctx} = \sum_t w_t k_t$
> Attention = 지금 필요한 과거 칸을 골라 섞어 보는 것 — 디코더 칸마다 새로 점수를 매긴다
- **숫자 예** → h = [1, 0] · k = [1,0], [0,1], [2,0] → 점수 [1, 0, 2] → 가중치 [0.24, 0.09, 0.67] → ctx = [1.58, 0.09]
- **출력** → [h, ctx] 를 이어 붙여 Linear (head 입력 크기 H → 2H)
- ⚠ softmax 는 시간 축(`dim=1`)으로 — 합이 1 이 되게

**핵심 용어**
- **Seq2Seq**: 인코더(읽기) + 디코더(한 칸씩 쓰기) 구조
- **병목(bottleneck)**: 과거 20칸 정보가 마지막 (h, c) 벡터 하나를 통과해야 하는 문제
- **query · key**: 묻는 쪽(디코더 h) · 답 후보(인코더 칸별 기억)
- **문맥(context)**: 가중치만큼 섞은 과거 요약 (이번 칸 전용)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `Seq2Seq` | `Seq2Seq(hidden=64, attention=False)` | 인코더 LSTM + 디코더 LSTMCell × 10 |
| `dot_attention()` | `dot_attention(query, keys)` | `(ctx, w)` — 점수 · softmax · 가중합 |
| `nn.LSTMCell()` | `nn.LSTMCell(2, hidden)` | 디코더의 한 칸 (`h, c = dec(step, (h, c))`) |

**핵심 내용**

#### Seq2Seq — 한 칸씩 이어 쓰기
> 인코더 마지막 (h, c) → 디코더가 이동량 한 칸을 내고, 그것을 다음 칸 입력으로 — 누적하면 오프셋
- **매개변수** → 인코더 17,408 + 디코더 17,408 + head 130 = 34,946
- **교안 실행 예** → val ADE 9.9 · FDE 17.5 (LSTM 10.7 · 18.9 보다 낮음)
- **누적** → `pos = pos + step` — 이동량의 합이 위치
- ⚠ 디코더 출력(이동량)을 누적하지 않고 오프셋과 바로 비교하면 틀린다

#### Attention — 과거를 골라 보기
> 병목 = "요약 노트 한 장만 들고 시험 보기" · Attention = "교과서를 펴 두고 필요한 쪽 고르기"
- **매개변수** → head 128×2+2 = 258 → 합 35,074
- **교안 실행 예** → val ADE 10.3 · FDE 18.7 — 이 데이터에서는 Seq2Seq(9.9)보다 좋아지지 않음, 마지막 5칸 비중 27%
- **이유** → 과거가 20칸뿐이라 병목이 크지 않다 — Attention 은 긴 시퀀스(번역 · 문서)에서 크게 이긴다
- ⚠ 좋은 기술이 아니라 문제에 맞는 기술을 고른다

**기본 사용형태**
```python
def dot_attention(query, keys):                       # query (B, H) · keys (B, T, H)
    scores = (keys * query.unsqueeze(1)).sum(dim=-1)  # (B, T) 점수
    w = torch.softmax(scores, dim=1)                  # 합 1
    ctx = (w.unsqueeze(-1) * keys).sum(dim=1)         # (B, H)
    return ctx, w
```

**연결**
- [4교시 LSTM](#/ys/1/4) — 인코더 · 디코더 모두 LSTM
- [6교시 Self-Attention](#/ys/1/6) — 같은 점수 · softmax · 가중합을 한 시퀀스 안에서

**상세 학습**
#### 이 교시에서 답하는 질문
LSTM 예측기는 마지막 h 에서 미래 10칸을 한 번에 냈다. 미래를 한 칸씩 이어 쓰면 매끄러운가, 그리고 과거 전체를 벡터 하나에 담는 한계는 어떻게 푸나.

#### 개념 1 · Seq2Seq
<<CODE 5-c2 | Seq2Seq 정의와 학습 (attention 끈 상태)>>

#### 개념 2 · Attention 을 숫자로
- **식**: 점수 = 내적, 가중치 = softmax, 문맥 = 가중합
- **① 내적**: h 와 비슷한 k 일수록 점수 큼
- **② softmax**: 합 1 인 비율로 (e¹ : e⁰ : e² = 2.718 : 1 : 7.389 → 0.245 : 0.090 : 0.665)
- **③ 가중합**: 0.245·[1,0] + 0.090·[0,1] + 0.665·[2,0] = [1.575, 0.090]
<<CODE 5-c3 | 숫자 예를 PyTorch 로 — 점수 → softmax → 가중합>>
<<CODE 5-c8 | Seq2Seq + Attention 학습 · attention 히트맵>>

#### 한 번에 정리
Seq2Seq = 인코더 + 한 칸씩 디코더 → 병목 → Attention = 점수(내적) → softmax → 가중합. 디코더 칸마다 과거를 새로 골라 본다.
- ⚠ softmax 축 오류 · head 입력 크기를 H → 2H 로 안 바꿈

**연관 문제**

### 6교시 · Self-Attention · Transformer — 모두가 모두를 본다

**키워드**: `Self-Attention`, `Q · K · V`, `scaled dot-product`, `위치 인코딩`, `멀티헤드`, `Pre-LN`, `positional_encoding`

**개요**: Self-attention 은 한 시퀀스 안에서 **모든 칸이 모든 칸을** 한 번의 행렬곱으로 본다 (병렬). 그러나 순서를 모르므로 사인 · 코사인 **위치 인코딩**을 더해 준다. Attention + 잔차 + LayerNorm + FFN 을 한 블록으로 쌓은 Transformer 예측기를 직접 짜서 비교한다.

**한눈에 보기**
$$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
> 칸마다 Q(찾는 것) · K(표지) · V(내용)를 만들어, 모든 칸 쌍의 점수 `T × T` 로 V 를 섞는다
- **√d_k** → 차원이 크면 내적이 커져 softmax 가 한 칸에 쏠리는 것을 완화 (d = 512: 0.98 → 0.23, 교안 실행 예)
- **순서를 모른다** → 입력을 섞으면 출력도 똑같이 섞일 뿐 → 위치 인코딩 필요
- **비용** → 칸 수 T 면 점수 T² 개 (20 → 400 · ViT 196 → 38,416)
- ⚠ 위치 인코딩을 `nn.Parameter` 로 만들면 의도치 않게 학습된다 → `register_buffer`

**핵심 용어**
- **Self-attention**: 한 시퀀스의 모든 칸이 서로를 보는 attention
- **위치 인코딩(positional encoding)**: "나는 몇 번째 칸" 신호 — 사인 · 코사인, 학습 매개변수 없음
- **멀티헤드(multi-head)**: d 차원을 여러 개로 나눠 attention 을 따로 — 서로 다른 관계를 본다
- **잔차 연결 · LayerNorm · FFN**: 기울기 흐름 · 크기 맞춤 · 칸별 가공

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `sdp_attention()` | `sdp_attention(q, k, v)` | scaled dot-product — `(출력, 가중치)` |
| `F.scaled_dot_product_attention()` | `Fn.scaled_dot_product_attention(q, k, v)` | PyTorch 내장 — 손 계산과 같은 식 |
| `nn.MultiheadAttention()` | `nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)` | 멀티헤드 self-attention 층 |
| `positional_encoding()` | `positional_encoding(T, d)` | `(T, d)` 사인 · 코사인 표 |
| `TransformerPredictor` | `TransformerPredictor(d=32, heads=4, layers=2)` | 입력 Linear → +PE → 블록 2개 → 마지막 칸 → Linear |

**핵심 내용**

#### Self-Attention 과 √d_k
> softmax(QKᵀ/√d_k)V — RNN 은 20번 차례로, self-attention 은 20×20 점수를 한 번에
- **검증** → 손 계산과 내장 함수의 차이 4.8e-07 (교안 실행 예)
- **모양** → Q · K · V `(B, h, T, d_k)` → 가중치 `(B, h, T, T)` 줄마다 합 1
- ⚠ softmax 를 '보는 칸' 축(`dim=-2`)으로 주면 틀린다 — `dim=-1`

#### 위치 인코딩
> $PE_{(pos,2i)} = \sin(pos / 10000^{2i/d})$ · $PE_{(pos,2i+1)} = \cos(\cdot)$ — 열마다 주파수가 다른 물결 (시계 바늘처럼)
- **성질** → 값 −1 ~ 1 · 매개변수 없음 · `pe[0] = [0, 1, 0, 1, …]` (sin 0 = 0 · cos 0 = 1)
- **예** → `pe[1, 0] = sin(1) ≈ 0.841`
- ⚠ `0::2` = 짝수 열(sin) · `1::2` = 홀수 열(cos) · `arange` 는 `.float()` 로

#### Transformer 블록 (Pre-LN)
> `x + attn(LN(x))` → `x + FFN(LN(x))` — LayerNorm 을 앞에 두는 배치(요즘 모델 다수)
- **매개변수** → 17,908 · **교안 실행 예** val ADE 11.0 · FDE 20.3 — LSTM 보다 크게 낫지 않다
- **이유** → 수천 문제 · 20칸으로 작은 데이터 — Transformer 는 데이터가 많고 시퀀스가 길수록 강하다
- ⚠ 위치 인코딩을 안 더하면 순서 정보가 없다

**기본 사용형태**
```python
def sdp_attention(q, k, v):
    d_k = q.shape[-1]
    w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d_k), dim=-1)
    return w @ v, w
x = x + attn(norm1(x))        # 정규화 → attention → 잔차
x = x + ffn(norm2(x))         # 정규화 → FFN → 잔차
```

**연결**
- [5교시 Attention](#/ys/1/5) — 디코더가 인코더를 보던 것을 한 시퀀스 안으로
- [VB D3·4교시 MobileNet](#/vb/3/4) — 비전 모델의 효율 · 크기 비교 관점
- [7교시 ViT](#/ys/1/7) — 칸 대신 사진 조각을 토큰으로

**상세 학습**
#### 이 교시에서 답하는 질문
RNN · LSTM 은 칸을 차례로 읽어야 한다. 모든 칸을 한꺼번에 보되 순서를 잃지 않는 방법은?

#### 개념 1 · Self-Attention 의 식
- **비유**: 도서관 — Q 는 검색어, K 는 책 제목, V 는 책 내용
<<CODE 6-c1 | scaled dot-product 손 계산 vs 내장 함수 · √d 로 안 나눌 때의 쏠림>>

#### 개념 2 · 순서를 모른다 → 위치 인코딩
<<CODE 6-c2 | 입력 순서를 섞어도 self-attention 출력은 같이 섞일 뿐>>

#### 개념 3 · Transformer 예측기
<<CODE 6-c8 | SelfAttention · Block · TransformerPredictor 정의와 학습>>

#### 한 번에 정리
Self-attention = softmax(QKᵀ/√d_k)V (모든 칸이 모든 칸을 · 병렬 · T²) → 순서를 모르니 위치 인코딩 → 블록 = attention + 잔차 + LayerNorm + FFN, 멀티헤드로 여러 관계.
- ⚠ √d_k 누락(softmax 쏠림) · 위치 인코딩 누락

**연관 문제**

### 7교시 · 비교 · 엣지 · 제품 — 성적표 · ONNX · 예측 경보

**키워드**: `test 성적표`, `지연 (latency)`, `torch.onnx.export`, `ONNX Runtime`, `예측 경보`, `first_entry`, `ViT`

**개요**: 처음 보는 장면(test = people 영상)에서 정확도 · 매개변수 · 지연을 함께 비교해 엣지용 모델을 고른다. 모델을 ONNX 로 내보내 PyTorch 와 같은 결과인지 확인하고, 추적 + 예측 + 구역 판정으로 **사람이 구역에 들어오기 전**에 미리 알리는 경보를 만든다. 마지막으로 Transformer 가 비전(ViT)으로 이어지는 방식을 본다.

**한눈에 보기**
프레임 → `track` (ID) → ID 별 최근 20칸 → 이동량 ÷ 10 → 모델 → 미래 10칸 위치 → `first_entry` → "k/10 초 뒤 진입"
> 🟥 진입(지금 구역 안) · 🟧 예측 경보(밖인데 1초 안에 닿음) · 🟩 정상
- **ONNX** → 입력 `(1, 20, 2)` 고정 · LSTM 16 KB · PyTorch 와 최대 차이 1.9e-06 (교안 실행 예)
- **미리 알린 시간** → 교안 실행 예: ID 2 는 1.0초, ID 3 은 0.6초, ID 6 은 0.8초
- **ViT** → 224×224 를 16 px 조각 14×14 = 196 토큰 (조각 하나 16×16×3 = 768 숫자)
- ⚠ 지연 시간은 실행 환경마다 다르다 — 같은 기계 안의 순서를 본다

**핵심 용어**
- **지연(latency)**: 사람 1명(배치 1) 예측 한 번에 걸린 시간 (ms)
- **ONNX Runtime**: ONNX 파일을 PyTorch 없이 실행하는 엔진
- **예측 경보**: 예측 경로가 구역에 닿는 순간 미리 알리는 경보 (규칙 경보는 들어온 뒤에 울림)
- **ViT(Vision Transformer)**: 사진 조각(patch)을 토큰으로 쓰는 Transformer

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `latency_ms()` | `latency_ms(m, n=200)` | 모델 한 번 실행 시간 (예열 20번 후 평균) |
| `torch.onnx.export()` | `torch.onnx.export(model, (dummy,), path, input_names=["past"], output_names=["future"])` | PyTorch 모델 → ONNX 파일 |
| `ort.InferenceSession()` | `ort.InferenceSession(path)` | ONNX Runtime 세션 |
| `predict_path()` | `predict_path(model, hist_xy)` | 최근 20칸 위치 → 미래 10칸 위치 (px) |
| `first_entry()` | `first_entry(path, zone)` | 예측 경로가 구역에 처음 닿는 칸 번호 (없으면 −1) |
| `cv2.pointPolygonTest()` | `cv2.pointPolygonTest(zone, (x, y), False)` | 안 +1 · 경계 0 · 밖 −1 |

**핵심 내용**

#### 정확도 · 크기 · 지연으로 고르기
> 엣지 기기에서는 정확도와 함께 매개변수(메모리) · 지연(100 ms = 10 FPS 한 프레임)을 같이 본다
- **매개변수 (식 확인)** → MLP 7,828 · RNN 5,652 · LSTM 18,708 (17,408+1,300) · Seq2Seq 34,946 · +Attn 35,074 · Transformer 17,908
- **교안 실행 예 (test)** → 정지 FDE 89.88 (val 34.3 의 2배 이상 — people 영상이 카메라에 가까워 크게 움직임)
- **읽는 법** → test 는 사람 6명 · 문제 75개 — 몇 px 차이는 우연일 수 있어 val 과 순서가 같은지 함께 본다
- ⚠ 지연 = 실행 예 — 사람 수만큼 돌려도 프레임당 100 ms 안인지 계산한다

#### 예측 경보
> 예측 경로를 위치로 되돌려(`hist_xy[-1] + off × UNIT`) 구역과 비교 — 규칙 경보보다 먼저 울린다
- **조건** → 20칸이 모였을 때 · 지금은 구역 밖일 때만 예측
- **교안 실행 예** → 200프레임 중 예측경보 24 · 정상 164 · 진입 50
- **헛경보** → 몇 프레임 연속일 때만 울리는 식으로 줄인다 (YE D6 규칙과 같은 생각)
- ⚠ 예측은 "이동량 → 오프셋" 이므로 위치를 그대로 넣지 말고 `predict_path` 처럼 변환

**기본 사용형태**
```python
torch.onnx.export(lstm, (Xte[:1],), "outputs/lstm_traj.onnx", input_names=["past"], output_names=["future"])
sess = ort.InferenceSession("outputs/lstm_traj.onnx")
y = sess.run(None, {"past": Xte[:1].numpy()})[0]      # (1, 10, 2)
path = predict_path(lstm, last20_xy)                  # 미래 10칸 위치 (px)
k = first_entry(path, ZONE)                           # 0 ~ 9 또는 -1
```

**연결**
- [OT D1·4교시 ONNX Runtime 으로 실행](#/ot/1/4) — 같은 내보내기 · 실행 · 비교 4단계
- [YE D3·6교시 ONNX 로 내보내고 결과 비교](#/ye/3/6) — YOLO 로 했던 것을 시퀀스 모델에
- [YE D6·5교시 지속 시간 규칙](#/ye/6/5) — 깜빡임(헛경보)을 거르는 생각
- [VB D5·7교시 위험구역 침입 감지](#/vb/5/7) — 규칙 경보와 오늘의 예측 경보

**상세 학습**
#### 이 교시에서 답하는 질문
모델 6개를 만들었다. 무엇을 고르고, 어떻게 엣지로 내보내고, 어떻게 제품(경보)에 붙이나.

#### 개념 1 · test 성적표
<<CODE 7-c1 | test 성적표 — 정확도 · 매개변수 · 지연 · 등속 대비 FDE>>

#### 개념 2 · ONNX 내보내기
<<CODE 7-c2 | LSTM 예측기를 ONNX 로 내보내 PyTorch 와 비교>>

#### 개념 3 · 영상에 붙이기와 경보
<<CODE 7-c4 | 오늘의 구역 · 예측 경로를 위치로 되돌리는 함수>>
<<CODE 7-c10 | people_walk 에 예측 경보 붙이기>>
<<CODE 7-c11 | 첫 예측경보 vs 첫 진입 — 몇 초 먼저 알렸나>>

#### 개념 4 · 비전으로 — ViT
- **오늘 vs ViT**: 토큰 = 0.1초 이동량(20개) vs 16×16 조각(196개) · 위치 인코딩 = 칸 번호 vs 조각 위치
<<CODE 7-c5 | 프레임을 16 px 조각 196개(토큰)로 쪼개 보기>>

#### 한 번에 정리
test 로 정확도 · 크기 · 지연을 함께 비교 → ONNX 로 내보내 같은 결과 확인 → 추적 + 예측 + `first_entry` 로 진입 전 경보 → Transformer 는 ViT 로 비전에도 쓰인다.
- ⚠ 20칸이 모이기 전 예측 · 추적이 끊겨 오래된 위치가 섞임 (최근 2초만 사용)

**연관 문제**

### 8교시 · 복습

**키워드**: `복습`, `점검 셀`, `RESULTS 성적표`

**개요**: 애니메이션 S-1 ~ S-7 을 교시 순서로 다시 보고 워크시트(24문항)와 점검 셀로 오늘 만든 것이 모두 있는지 확인한다.

**핵심 내용**

#### 오늘 만든 것 점검표
> 직접 구현 7개 + 모델 6개 — 점검 셀이 7개 항목을 확인한다
- **1 ~ 3교시** → `make_windows`(궤적 → 창) · `fit` + MLP(val ADE < 등속) · `RNNPredictor`(매개변수 5,652)
- **4 ~ 5교시** → `lstm_step`(`nn.LSTMCell` 과 같은 결과) · `dot_attention` + Seq2Seq + Attention
- **6 ~ 7교시** → `positional_encoding` + Transformer · `first_entry` + ONNX 2개 (`lstm_traj.onnx` · `tfm_traj.onnx`)

**연결**
- [1교시 영상을 시퀀스로](#/ys/1/1) — 모든 모델이 쓰는 같은 문제의 출발점
- [7교시 비교 · 엣지 · 제품](#/ys/1/7) — 성적표와 예측 경보

**연관 문제**
