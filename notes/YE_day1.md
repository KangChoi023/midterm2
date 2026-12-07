## Day 1 — YOLO26 으로 첫 탐지부터 SafetyCam Edge v0.1 까지

### 1교시 · 영상에서 프레임 꺼내 첫 탐지

**키워드**: `Edge AI`, `프레임 · FPS`, `(세로, 가로, 색) BGR 배열`, `VideoCapture → set → read → release`, `yolo.predict`, `COCO 80 클래스`

**개요**: 이 과목은 공사장 · 공장의 **안전모 미착용 · 위험 구역 침입**을 카메라 옆 작은 장치(Edge)가 스스로 알리는 **SafetyCam Edge** 를 단계별로 만든다. 오늘(v0.1)은 ① 영상 입력 → ② 탐지까지. 영상은 프레임(사진)의 연속이고 프레임은 숫자 배열이다. 원하는 프레임을 꺼내 YOLO26 에 넣으면 사람을 찾는다.

**한눈에 보기**
영상 → 프레임 → 탐지 한 줄
> 영상은 사진(프레임)을 빠르게 넘긴 것, 프레임은 `(세로, 가로, 3)` 숫자 배열 — `yolo.predict(frame)[0]` 한 줄이면 상자 · 클래스 · 점수가 나온다
- **FPS** → 1초에 몇 장 (오늘 영상은 10 FPS → 프레임 사이 0.1초)
- **열기 → 위치 → 읽기 → 닫기** → `VideoCapture` · `cap.set` · `cap.read` · `cap.release`
- **모양** → `frame.shape = (432, 768, 3)` = (세로, 가로, 색), 색 순서는 **B G R**
- **⚠ `read()` 는 실패해도 오류를 안 낸다** — `ok` 를 꼭 확인

**핵심 용어**
- **Edge AI**: 영상을 서버로 보내지 않고 현장 장치 안에서 AI 를 실행 — 빠르고, 영상이 밖으로 안 나가고, 인터넷이 끊겨도 동작 (대신 작은 모델이 필요)
- **프레임(frame) · FPS**: 영상의 사진 한 장 · 1초당 장 수
- **객체 탐지(object detection)**: 무엇이(클래스) · 어디에(상자) · 얼마나 확실하게(점수) 있는지 찾는 일
- **COCO**: 일상 사진 속 80가지 물체 데이터 — 사전학습 모델이 아는 범위 (안전모는 없음)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `cv2.VideoCapture()` | `cap = cv2.VideoCapture(경로)` | 영상 파일 열기 |
| `cap.read()` | `ok, frame = cap.read()` | 다음 프레임 한 장 읽기 (성공 여부 + 사진) |
| `YOLO()` | `YOLO("yolo26n.pt")` | 학습된 모델 파일 불러오기 |
| `yolo.predict()` | `r = yolo.predict(frame, verbose=False)[0]` | 프레임을 넣어 탐지 |
| `get_frame()` | `get_frame(video_path, index)` | 원하는 번호의 프레임 꺼내기 (실패하면 `ValueError`) |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 1-A | `safetycam-edge/` 폴더 · `safetycam/__init__.py` · README 만들기 |
| 1-B | worker_zone 30번 프레임 → `(432, 768, 3)` · `uint8` · 픽셀 BGR |
| 1-C | 첫 탐지 — 개수 · 클래스 이름 · 점수 |
| 빈칸 1 | 150번 프레임을 꺼내 탐지하고 `person` 수 세기 |
| 직접 구현 1-1 | `get_frame` — 열기 · 위치 · 읽기 · 닫기 · `ok` 확인 |

**핵심 내용**

#### Edge AI 와 SafetyCam Edge
> 영상을 현장 장치 안에서 바로 판단한다 — 클라우드로 보내는 방식보다 빠르고 개인정보가 밖으로 안 나간다
- **반응 속도** → 클라우드: 올리고 받는 시간만큼 늦다 / Edge: 장치 안에서 바로
- **개인정보** → 클라우드: 얼굴 영상이 밖으로 / Edge: 영상은 현장에 남는다
- **인터넷 끊김** → 클라우드: 감시가 멈춘다 / Edge: 계속 동작
- **대가** → 장치가 작아서 작고 빠른 모델이 필요 → 이 과목의 주제
- ⚠ 오늘은 ① 영상 입력 → ② 탐지까지, 판단 · 기록은 Day 6

#### 프레임과 FPS
> 프레임 = 영상의 사진 한 장, FPS = 1초에 보여 주는 장 수
- **식** → 간격 = 1 ÷ FPS, 시간 = 번호 ÷ FPS, 영상 길이 = 프레임 수 ÷ FPS
- **예** → 10 FPS: 30번 프레임 = 3.0초, 70번 = 7초 지점, 200장 = 20초
- ⚠ 실제 CCTV 는 25 ~ 30 FPS — 높을수록 부드럽지만 처리할 사진도 늘어난다 (7교시 처리 속도)

#### 프레임 = 숫자 배열
> `frame.shape` 는 `(세로, 가로, 색)`, 대괄호 인덱스도 `frame[세로, 가로]` 순서
- **shape** → `(432, 768, 3)` = 432줄 × 768칸 × 색 3개 / **dtype** → `uint8` (0 ~ 255)
- **픽셀** → `frame[216, 384]` = `(B, G, R)` — OpenCV 는 RGB 의 반대 순서
- ⚠ matplotlib 으로 그릴 때는 `frame[..., ::-1]` 로 뒤집어야 색이 맞다

**기본 사용형태**
```python
cap = cv2.VideoCapture(VIDEOS["worker_zone"])   # ① 열기
cap.set(cv2.CAP_PROP_POS_FRAMES, 30)            # ② 위치
ok, frame = cap.read()                          # ③ 읽기 — 값 두 개
cap.release()                                   # ④ 닫기
r = yolo.predict(frame, verbose=False)[0]       # 탐지
```

**연결**
- [VB D1·7교시 영상 파일 파이프라인](#/vb/1/7) — 영상 → 프레임 → 모델의 같은 흐름을 이미 한 번 해 봤다
- [VB D1·6교시 디지털 이미지](#/vb/1/6) — 픽셀 · 채널 · 모양 `(H, W, C)` 의 기초
- [YE D2·4교시 현장 영상에서 프레임 고르기](#/ye/2/4) — 오늘의 `get_frame` 으로 학습용 프레임을 뽑는다

**상세 학습**

#### 이 교시에서 답하는 질문
이 과목은 "카메라 영상을 보고 스스로 판단하는 장치" 를 만든다. 그 첫걸음은 **영상에서 사진을 꺼내고, 그 사진에서 사람을 찾는 것**이다. 영상은 어떻게 사진의 모음이고, 사진은 컴퓨터에서 무엇이며, 사전학습 모델은 무엇을 찾아 주는가? 이 교시는 그 한 바퀴를 가장 작은 코드로 돈다.

#### 개념 1 · 프로젝트 저장소와 Edge AI
제품은 `safetycam-edge/` 폴더 하나에 모은다. `safetycam/` 안의 `__init__.py` 가 있어야 5교시에 `import` 할 수 있고, README 에 "무엇을 만드는지" 를 코드보다 먼저 적는다.

<<CODE 1-c1 | 제품 저장소 만들기 — 폴더 · __init__.py · README>>

##### 🔎 왜 이렇게 되나
- **비유**: 요리 전에 주방을 정리하고 메뉴판(README)부터 쓰는 것
- **① 왜 폴더로**: Day 4 에 Jetson 으로 옮길 때 폴더째 복사한다
- **② 왜 `__init__.py`**: 그 파일이 있어야 폴더를 import 할 수 있다
- **③ 왜 `exist_ok=True`**: 셀을 여러 번 실행해도 오류가 안 난다
- ⚠ 노트북 셀은 실험용 — 제품은 `.py` 파일 (5교시)

#### 개념 2 · 프레임을 꺼내고 숫자 배열로 보기
책에서 쪽을 찾듯 열고(`VideoCapture`), 쪽수를 넘기고(`set`), 읽고(`read`), 덮는다(`release`). `read` 는 값 두 개 `ok, frame` 을 돌려주고, 영상 길이를 넘는 번호를 읽으면 `ok = False · frame = None` 을 **조용히** 돌려준다.

<<CODE 1-c2 | 30번 프레임을 꺼내 모양 · 자료형 · 픽셀 값 보기>>

<<CODE 1-1 | get_frame 만들기 — 프레임을 꺼내고 실패하면 ValueError>>

<<CODE 1-c5 | get_frame 사용 예 — 정상 · 없는 번호>>

#### 개념 3 · 첫 탐지 — 사람은 찾지만 안전모는 모른다
`yolo.predict(frame)[0]` — 결과가 리스트(사진 여러 장 가능)라서 `[0]` 으로 첫 번째를 꺼낸다. 사전학습 모델은 COCO 80 클래스만 알아서 `person` 은 찾아도 **안전모는 모른다** — Day 2 에 직접 학습시킨다.

<<CODE 1-c3 | 첫 탐지 — 개수 · 클래스 · 점수>>

<<CODE 1-c4 | 150번 프레임에서 사람 세기 — 빈칸 1>>

#### 한 번에 정리
- Edge AI = 현장 장치 안에서 실행 — 빠르고 · 영상이 밖으로 안 나가고 · 대신 작은 모델
- 영상 = 프레임의 연속 (10 FPS = 0.1초 간격), 프레임 = `(세로, 가로, 3)` BGR `uint8`
- `VideoCapture → set → read → release`, `yolo.predict(frame)[0]`
- ⚠ `read()` 는 실패해도 오류 없이 `ok=False` — `ok` 를 확인한다

**연관 문제**

### 2교시 · YOLO26 의 구조와 크기

**키워드**: `상자 xyxy · 클래스 · 점수`, `Backbone · Neck · Head`, `1-stage`, `YOLOv8 → YOLO26 (NMS-free · DFL 제거 · STAL)`, `n · s · m · l · x`, `파라미터 · GFLOPs`

**개요**: 탐지 결과 하나는 **상자 (x1, y1, x2, y2) · 클래스 · 점수**다. YOLO26 은 사진에서 특징을 뽑고(**Backbone**), 크기가 다른 특징을 섞고(**Neck**), 칸마다 답을 낸다(**Head**). 한 번에 지나가는 **1-stage** 라 빠르고, 처음부터 Edge 장치를 목표로 만들어 NMS 없이도 답을 낸다. 크기는 n(nano)부터 시작한다.

**한눈에 보기**
YOLO26 의 세 부분
> Backbone(특징 뽑기) → Neck(크기 섞기) → Head(답 내기) — 한 번에 지나가는 1-stage 라 Edge 에 알맞다
- **Backbone** → 640 → 320 → 160 → 80 → 40 → 20 으로 줄이며 작은 → 큰 특징
- **Neck** → "무엇인지" 에 강한 지도 + "정확히 어디인지" 에 강한 지도를 섞는다
- **Head** → 칸마다 상자 · 클래스별 점수 (3교시)
- **⚠ 공식 n = 2.4 M, 직접 세면 약 2.57 M** — 파일 안에 Head 가 두 개 들어 있어서

**핵심 용어**
- **xyxy**: 상자를 왼쪽 위 `(x1, y1)` · 오른쪽 아래 `(x2, y2)` 두 꼭짓점으로 적는 방식 — 너비 = x2 − x1
- **1-stage / 2-stage**: 한 번에 답을 내는 방식 / 후보 영역을 먼저 고르고 다시 보는 방식
- **파라미터(parameter)**: 학습으로 정해진 숫자(weight)의 개수 — 파일 크기 · 메모리
- **GFLOPs**: 사진 한 장을 처리하는 계산 횟수(10억 번 단위) — 속도

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `r.boxes.xyxy` | `r.boxes.xyxy` | 상자 꼭짓점 좌표 (N × 4) |
| `r.names` | `r.names[int(c)]` | 클래스 번호 → 이름 표 |
| `Tensor.numel()` | `sum(p.numel() for p in model.parameters())` | 텐서 원소 수 — 파라미터 수 세기 |
| `measure()` | `measure(model_path, frame)` | 모델 하나의 파라미터 수(M) · 추론 시간 중앙값 · 찾은 개수를 딕셔너리로 |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 2-A | 주차장 프레임 탐지 결과를 표(클래스 · 점수 · 상자 · 너비 · 높이)로 |
| 빈칸 2 | `numel` · `names` · `in` 으로 파라미터 수 · 클래스 수 · `car` 아나? |
| 2-B | 층 24개를 Backbone(0 ~ 10) · Neck(11 ~ 22) · Head(23) 로 나눠 파라미터 비율 |
| 직접 구현 2-1 | `measure` — warm-up 3번 후 5번 재서 파라미터(M) · 추론 시간 중앙값 · 찾은 개수, n 과 s 비교 |

**핵심 내용**

#### 탐지 결과 하나 = 상자 · 클래스 · 점수
> 클래스(무엇) + 점수(얼마나 확실, 0 ~ 1) + 상자(어디, 픽셀)
- **상자** → `xyxy`: 왼쪽 위 · 오른쪽 아래, 너비 = x2 − x1, 높이 = y2 − y1
- **클래스** → 모델 안에서는 번호(0 person · 1 bicycle · 2 car …), `names` 로 이름
- **예** → `(12, 160, 248, 300)` → 너비 236 · 높이 140
- ⚠ 3교시에 다른 방식 `xywh`(중심 · 크기) 도 나온다 — 서로 변환 가능

#### Backbone · Neck · Head
> 눈으로 보고(Backbone) → 가까운 곳 · 먼 곳을 함께 살피고(Neck) → "저기 사람 있다!" 라고 말한다(Head)
- **Backbone** → 사진을 줄이며 앞쪽은 선 · 모서리, 뒤쪽은 "사람 모양" 같은 큰 특징
- **Neck** → 많이 줄인 지도(무엇) + 덜 줄인 지도(어디)를 섞어 작은 사람 · 큰 사람 모두 찾게
- **Head** → 지도 칸마다 상자 · 클래스 점수
- ⚠ 2-stage 보다 빠르다 — 후보 영역을 먼저 고르는 단계가 없다

#### YOLOv8 → YOLO26 — 무엇이 바뀌었나
> 사용법(`YOLO(...)` · `predict` · `train`)은 그대로, 모델 속이 Edge 에 맞게 바뀌었다
- **NMS-free 헤드** → 겹친 상자 정리 단계 불필요 → 후처리가 줄고 사람이 많아도 시간이 일정
- **DFL 제거** → 상자 크기를 바로 예측 → Head 가 가벼워 TensorRT · ONNX 로 바꾸기 쉽다
- **STAL** → 작은 물체에 학습 점수를 더 줌 → 멀리 있는 작업자 · 안전모에 유리
- **공식 CPU 속도** → YOLO11n 보다 최대 43% 빠름 (Ultralytics 발표)
- ⚠ 오늘 꼭 기억할 것은 "NMS 없이 답을 낼 수 있다"

#### 크기 n · s — 크면 정확하지만 느리다
> Edge 에서는 가장 작은 n 부터 시작하고 정확도가 모자랄 때만 키운다
- **파라미터** → 숫자 개수 (파일 크기 · 메모리) / **GFLOPs** → 계산 횟수 (속도) / **mAP** → 정확도 (Day 3)
- **n** → 공식 2.4 M, 직접 세면 약 2.57 M (Head 가 두 개 들어 있어서)
- ⚠ 실행할 때는 Head 하나만 쓴다 — 공식 표는 하나만 센다

**기본 사용형태**
```python
r = yolo.predict(img, verbose=False)[0]
for box, c, s in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
    x1, y1, x2, y2 = [round(float(v)) for v in box]
    print(r.names[int(c)], round(float(s), 2), x2 - x1, y2 - y1)   # 이름 · 점수 · 너비 · 높이
n_params = sum(p.numel() for p in yolo.model.parameters())
```

**연결**
- [NN D5·2교시 합성곱 연산](#/nn/5/2) — Backbone 이 줄이며 특징을 뽑는 것은 합성곱이 하는 일
- [VB D2·2교시 Conv 다시 보기](#/vb/2/2) — 파라미터 수를 세는 법
- [YE D1·3교시 모델의 출력 읽기](#/ye/1/3) — Head 가 내놓는 8,400 후보

**상세 학습**

#### 이 교시에서 답하는 질문
1교시의 `predict` 한 줄 안에서는 무슨 일이 일어날까? 그리고 "YOLO26" 은 이전 YOLO 와 무엇이 다르기에 Edge 장치용이라 할까? 이 교시는 탐지 결과의 모양을 읽고 모델 속(Backbone · Neck · Head)을 열어 파라미터를 직접 센다.

#### 개념 1 · 탐지 결과를 표로 읽기
결과 하나는 클래스 번호 · 점수 · `xyxy` 상자다. `x2 − x1` 이 너비, `y2 − y1` 이 높이다.

##### 🔎 왜 이렇게 되나
- **비유**: "무슨 물건이(클래스) · 어느 칸에(상자) · 얼마나 확신하는지(점수)" 를 한 줄로 적은 접수표
- **① 번호로 다루는 이유**: 모델 출력은 클래스별 점수 → 번호가 위치
- **② 두 꼭짓점**: 왼쪽 위와 오른쪽 아래만 알면 사각형이 정해진다
- ⚠ 좌표는 픽셀이고 소수다 — 그릴 때는 `int` 로 바꾼다

<<CODE 2-c1 | 주차장 프레임 탐지 결과를 표로 보기>>

#### 개념 2 · 모델 속 — 세 부분의 크기
`yolo.model.model` 은 층 24개의 목록이다. 0 ~ 10 번이 Backbone, 11 ~ 22 번이 Neck, 23 번(마지막 층)이 Head 이고, Head 안에는 one-to-many · one-to-one 두 헤드가 들어 있다(3교시).

<<CODE 2-c2 | 파라미터 수 · 클래스 수 세기 — 빈칸 2>>

<<CODE 2-c3 | Backbone · Neck · Head 의 파라미터 비율>>

<<CODE 2-1 | measure 만들기 — warm-up 후 파라미터 · 추론 시간 재기 (직접 구현 2-1)>>

<<CODE 2-c4 | measure 사용 예 — yolo26n>>

#### 한 번에 정리
- 결과 = 상자 `xyxy` + 클래스 번호 + 점수 (너비 = x2 − x1)
- Backbone 특징 뽑기 → Neck 크기 섞기 → Head 답 내기, 1-stage 라 빠르다
- YOLO26 = NMS-free · DFL 제거 · 작은 물체(STAL) — 처음부터 Edge 목표
- ⚠ 공식 파라미터(2.4 M)와 직접 센 값(약 2.57 M)이 다른 이유는 Head 가 두 개 들어 있어서

**연관 문제**

### 3교시 · 모델의 출력 읽기: 두 개의 헤드

**키워드**: `letterbox`, `8,400 후보 (80² + 40² + 20²)`, `one-to-many (84 × 8400) + NMS`, `one-to-one (300 × 6, NMS-free)`, `IoU`, `e2e_filter`

**개요**: `predict` 가 대신 해 주는 일을 한 번 뜯어 본다. ① 사진을 비율을 지키며 640 × 640 으로 맞추고(**letterbox**) ② 격자 칸 8,400 개가 후보가 되며 ③ YOLO26 의 헤드 두 개를 비교한다 — **one-to-many** 는 점수로 거른 뒤 **NMS** 가 필요하고, **one-to-one** 은 점수로 거르면 끝이다. Day 4 · 5 에 TensorRT 로 바꾸면 날것 출력만 나오므로 그때 이 순서를 코드로 쓴다.

**한눈에 보기**
두 헤드의 후처리
> one-to-many: 8,400 후보 → 점수로 거르기 → NMS(겹침 정리) / one-to-one: 300 후보 → 점수로 거르기 → 끝 — YOLO26 은 후자(NMS-free)
- **letterbox** → 768 × 432 → 640 × 360 + 위아래 회색 140 px 씩 → 입력 `(1, 3, 640, 640)`
- **후보 수** → 6,400 + 1,600 + 400 = **8,400**
- **one-to-many 출력** → `(1, 84, 8400)` (상자 4 + 클래스 80)
- **one-to-one 출력** → `(1, 300, 6)` = `[x1, y1, x2, y2, 점수, 클래스]`
- **⚠ NMS 는 상자를 하나씩 비교** — 사람이 많을수록 시간이 늘어 Edge 에서 들쭉날쭉

**핵심 용어**
- **letterbox**: 비율을 지키며 줄이고 남는 곳을 회색(114)으로 채워 정사각형 640 × 640 을 만드는 전처리
- **NMS(Non-Maximum Suppression)**: 겹친 상자 중 점수가 가장 높은 것만 남기는 후처리
- **IoU(Intersection over Union)**: 겹친 넓이 ÷ 합친 넓이 (0 ~ 1) — 같은 물체인지 판단
- **NMS-free**: NMS 없이 거르기만으로 최종 결과가 나오는 방식

**이 교시에서 만드는 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `e2e_filter()` | `e2e_filter(out, conf, names)` | one-to-one 출력 `(1, 300, 6)` 에서 conf 이상인 물체만 골라 딕셔너리 리스트로 |
| `torchvision.ops.batched_nms()` | `batched_nms(boxes, scores, idxs, 0.7)` | 클래스별로 NMS 를 한 번에 |
| `cv2.copyMakeBorder()` | `cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=…)` | 사진 둘레를 색으로 채우기 (letterbox 회색 띠) |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 빈칸 3 | letterbox 직접 — 비율 `min(640/h, 640/w)` · 줄이기 · 회색 채우기 · `(1, 3, 640, 640)` 입력 |
| 3-A | one-to-many `(84, 8400)` → conf 0.25 이상 → xywh → xyxy → NMS(IoU 0.7) |
| 3-B | one-to-one `(1, 300, 6)` 앞 8줄 표 — 점수 0.25 이상만 남기면 끝 |
| 직접 구현 3-1 | `e2e_filter` — 4번 열(점수) ≥ conf 인 줄만 |

**핵심 내용**

#### letterbox — 비율을 지키며 640 × 640 으로
> r = min(640 / 세로, 640 / 가로) — 작은 쪽 비율로 줄이고, 남는 곳을 회색 띠로 채운다
- **식** → 768 × 432: r = min(640/432, 640/768) = 0.833, 새 크기 640 × 360, 남는 높이 640 − 360 = 280 → 위아래 **140 px** 씩 (값 114)
- **모델 입력** → BGR → RGB, 0 ~ 255 → 0 ~ 1, (세로, 가로, 색) → (색, 세로, 가로), 맨 앞에 "사진 수" 차원 → `(1, 3, 640, 640)`
- **왜** → 억지로 늘리면 사람이 찌그러져 못 찾는다
- ⚠ 모델이 내는 좌표는 letterbox 된 640 기준 — 원본으로 바꾸려면 패딩을 빼고 비율로 나눠야 한다 (`predict` 는 이것까지 해 준다)

#### 격자와 8,400 — 칸 하나 = 후보 하나
> Head 는 640 사진을 세 가지 격자로 나눠, 칸마다 "내 칸에 물체 중심이 있나?" 에 답한다
- **80 × 80 (칸 8 px)** → 6,400 후보, 작은 물체(멀리 있는 사람 · 안전모)
- **40 × 40 (칸 16 px)** → 1,600 후보, 중간
- **20 × 20 (칸 32 px)** → 400 후보, 큰 물체(가까운 사람)
- **합계** → 6,400 + 1,600 + 400 = **8,400**
- ⚠ 대부분은 배경이라 점수가 0 에 가깝다

#### one-to-many 헤드 + NMS
> 사람 하나에 여러 칸이 "찾았다" 고 답한다 → 점수로 거른 뒤 겹친 상자를 NMS 로 정리
- **출력** → `(1, 84, 8400)`: 0 ~ 3 줄 = 상자(xywh), 4 ~ 83 줄 = 클래스 80 개 점수. 후보의 점수 = 80 개 중 최댓값, 그 위치 = 클래스
- **거르기** → 점수 ≥ conf(기본 0.25), **NMS** → IoU ≥ 0.7 인 겹침은 점수 최고만
- **IoU** → 겹친 넓이 ÷ 합친 넓이 — 같은 사람의 두 상자 0.8 ~ 0.95, 옆 사람은 작음
- ⚠ 사람이 많을수록 NMS 시간이 늘어난다

#### one-to-one 헤드 — NMS-free
> 사람 하나에 딱 한 칸만 답한다 — 출력이 이미 정리된 표라 점수로 거르면 끝
- **출력** → `(1, 300, 6)`, 열: x1 · y1 · x2 · y2 · 점수 · 클래스 번호, 점수 높은 순 300 개
- **후처리** → 점수 ≥ conf 인 줄만 남긴다 → 단순하고 빠르고 시간이 일정
- **`predict`** → `nms=False` 가 이 헤드 (SafetyCam 이 쓰는 방식)
- ⚠ 열 번호는 0 부터 — 점수는 4 번 열, 클래스는 5 번 열

**기본 사용형태**
```python
rows = out[0]                                  # (300, 6)
keep = rows[:, 4] >= conf                      # 4번 열 = 점수
for x1, y1, x2, y2, s, c in rows[keep].tolist():
    print(names[int(c)], round(s, 2), (x1, y1, x2, y2))
```

**연결**
- [OT D5·2교시 YOLOv8n 엔진 만들기 · 후처리 연결](#/ot/5/2) — TensorRT 의 날것 출력에서 오늘 배운 후처리를 직접 한다
- [VB D5·2교시 세그멘테이션: Encoder-Decoder · mIoU](#/vb/5/2) — IoU 의 같은 식
- [YE D1·4교시 결과 다루기와 conf](#/ye/1/4) — 4교시부터는 `nms=False` 로 탐지

**상세 학습**

#### 이 교시에서 답하는 질문
`predict` 는 사진 한 장을 받아 상자 목록을 내놓는다. 그 사이에 **전처리(letterbox) · 모델 · 후처리(거르기 · NMS)** 가 있다. Day 4 · 5 에 TensorRT 엔진으로 바꾸면 모델의 날것 출력만 나오므로 후처리를 직접 해야 한다. 이 교시는 그 흐름을 이해하는 것이 목표다.

#### 개념 1 · letterbox 와 모델 입력
768 × 432 사진은 r = 640 ÷ 768 = 0.833 으로 줄여 640 × 360 이 되고, 위아래 140 px 씩 회색으로 채운다. 마지막에 모델 입력 모양 `(1, 3, 640, 640)` 으로 바꾼다.

##### 🔎 왜 이렇게 되나
- **비유**: 영화를 TV 에 틀 때 위아래에 검은 띠를 두는 것과 같다
- **① 정사각형으로**: 모델은 640 × 640 만 보고 학습했다
- **② 비율 유지**: 늘리면 사람이 홀쭉해져 못 찾는다
- **③ 채움 값 114**: 회색 — 학습 때와 같은 값
- ⚠ `(세로, 가로)` 순서 — `cv2.resize` 는 `(가로, 세로)` 라 헷갈린다

<<CODE 3-c1 | letterbox 직접 하기 — 비율 · 줄이기 · 회색 채우기 · 입력 모양 (빈칸 3)>>

#### 개념 2 · one-to-many 와 one-to-one 의 후처리
같은 특징을 받는 헤드가 둘이다. 학습 때는 둘 다 배우고 실행 때 하나를 고른다.

| | one-to-many | one-to-one |
|---|---|---|
| 학습 방식 | 사람 하나에 여러 칸이 답 | 사람 하나에 한 칸만 답 |
| 출력 | `(1, 84, 8400)` | `(1, 300, 6)` |
| 후처리 | 점수로 거르기 → NMS | 점수로 거르기 → 끝 |
| 쓰는 곳 | YOLOv8 · YOLO11 | YOLO26 (SafetyCam) |

##### 🔎 왜 이렇게 되나
- **비유**: 교실에서 "철수 어디 있어?" — one-to-many 는 철수 주변 친구들이 다 같이 손을 들고(그중 한 명을 골라야 = NMS), one-to-one 은 철수 바로 옆 한 명만 손을 든다
- **① 겹침의 원인**: 한 사람의 중심 근처 칸 여러 개가 비슷한 상자를 냄
- **② NMS 의 일**: IoU 로 같은 사람인지 판단해 점수 최고만 남김
- **③ one-to-one 이 NMS 를 없애는 이유**: 학습 때부터 한 칸만 답하게 배웠다
- ⚠ NMS 는 상자를 하나씩 비교해야 해서 사람이 많을수록 느려지고 시간이 들쭉날쭉해진다

<<CODE 3-c2 | one-to-many — 8,400 → 거르기 → NMS>>

<<CODE 3-c3 | one-to-one 출력 (1, 300, 6) 의 앞 8줄>>

<<CODE 3-1 | e2e_filter 만들기 — 점수 열로 거르기 (직접 구현 3-1)>>

<<CODE 3-c4 | e2e_filter 사용 예 — people_walk 170번 프레임>>

#### 한 번에 정리
- letterbox: r = min(640/h, 640/w), 768 × 432 → 640 × 360 + 위아래 140 px 회색, 입력 `(1, 3, 640, 640)`
- 후보 = 80² + 40² + 20² = 8,400
- one-to-many: 거르기 → NMS(IoU 0.7) / one-to-one: 거르기만 (`e2e_filter`)
- ⚠ 모델 좌표는 letterbox 640 기준 — 원본 좌표로 되돌리는 것은 `predict` 가 해 준다

**연관 문제**

### 4교시 · 결과 다루기와 conf

**키워드**: `r.boxes (xyxy · conf · cls)`, `.cpu().numpy()`, `r.names`, `r.speed`, `classes=[0]`, `conf (오탐 vs 놓침)`, `nms=False`

**개요**: `predict` 결과 `r` 에서 상자 · 점수 · 클래스를 꺼내 쓴다. GPU 결과는 `.cpu().numpy()` 로 옮겨야 한다. `classes=[0]` 으로 사람만 남기고, **conf** 는 "얼마나 확실해야 찾았다고 하나" 의 손잡이다 — 낮추면 오탐이 늘고 높이면 놓침이 는다. SafetyCam 은 놓침이 더 위험하므로 0.35 에서 시작한다.

**한눈에 보기**
결과 꺼내기와 conf
> `r.boxes.xyxy / conf / cls` 를 `.cpu().numpy()` 로 꺼내 쓴다 — conf 는 결과를 거르는 손잡이일 뿐 모델 계산은 안 바꾼다
- **cls** → 소수(0.0, 56.0 …)로 들어 있다 → `int` 로 바꾼 뒤 `r.names[번호]`
- **사람만** → `classes=[0]` (COCO 0 = person)
- **conf ↓** → 먼 · 가려진 것까지 찾지만 **오탐(FP)** ↑ / **conf ↑** → **놓침(FN)** ↑
- **⚠ 안전 제품의 놓침 = 경보 없는 사고, 오탐 = 헛경보** — 놓침이 더 위험하니 너무 높이지 않는다

**핵심 용어**
- **오탐(False Positive)**: 없는 것을 있다고 함 / **놓침(False Negative)**: 있는 것을 못 찾음
- **conf**: 이 점수 이상인 것만 "찾았다" 고 하는 기준
- **Results**: `predict` 가 돌려주는 결과 상자(객체) — `boxes` · `names` · `speed` · `plot()`

**이 교시에서 만드는 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `r.boxes.xyxy` | `r.boxes.xyxy.cpu().numpy()` | 상자 좌표를 numpy 로 |
| `r.speed` | `r.speed` | 단계별 처리 시간 (ms) — 전처리 · 추론 · 후처리 |
| `avg_count()` | `avg_count(model, frames, conf, classes=None)` | 여러 프레임의 평균 탐지 개수 |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 4-A | 강의실 프레임 결과의 모양 · 점수 · 클래스 · 처리 시간 (NMS-free 라 후처리가 짧음) |
| 4-B | `classes=[0]` — 전체 개수 vs 사람만 |
| 빈칸 4 | `.cpu()` · `int` · `names` 로 사람 상자 · 점수 · 이름 출력 |
| 직접 구현 4-1 | `avg_count` — conf 를 바꿔 가며 평균 개수 (모든 클래스 약 15 · 사람만 약 4) |

**핵심 내용**

#### Results 에서 값 꺼내기
> `r.boxes` 안에 `xyxy`(N × 4) · `conf`(N) · `cls`(N) 가 있고, 꺼낼 때 `.cpu().numpy()`
- **`.cpu()`** → GPU 메모리의 값을 CPU 로 옮긴다 (numpy 는 CPU 메모리만) — CPU 실행이면 아무 일도 안 하므로 **항상 붙인다**
- **cls** → 소수로 들어 있다 → `int` 로 바꾼 뒤 `r.names[번호]`
- **`r.speed`** → 전처리 · 추론 · 후처리 ms
- ⚠ `cls` 를 `int` 로 안 바꾸고 `names[56.0]` 하면 오류

#### classes=[0] — 사람만
> `predict(..., classes=[0])` 이면 처음부터 사람만 남는다
- **여러 클래스** → `classes=[0, 2]` (사람 · 자동차)
- **예** → 강의실 프레임: 전체 개수 → 사람만 (약 15 → 약 4 의 평균)
- **Day 2 이후** → 직접 학습한 person · helmet · head 번호
- ⚠ COCO 의 0 번이 person 이라는 것은 사전학습 모델에서만 — 직접 학습하면 번호가 달라진다

#### conf — 오탐과 놓침 사이의 손잡이
> 점수가 conf 이상인 것만 "찾았다" — 낮추면 오탐 ↑, 높이면 놓침 ↑
- **0.05** → 멀리 · 가려진 것까지 찾지만 없는 것을 있다고 함
- **0.6** → 확실한 것만, 있는 것을 못 찾음
- **잘 보이는 물체** → 점수가 높아 conf 를 바꿔도 그대로 (사람 4명 유지, 의자 · 책상만 줄어듦)
- **SafetyCam v0.1** → 0.35 에서 시작, Day 3 에서 정확도를 재서 다시 정함
- ⚠ conf 는 모델 계산을 바꾸지 않는다 — 결과를 거르는 기준일 뿐

**기본 사용형태**
```python
r = yolo.predict(frame, classes=[0], conf=0.35, nms=False, verbose=False)[0]
xyxy = r.boxes.xyxy.cpu().numpy()
conf = r.boxes.conf.cpu().numpy()
names = [r.names[int(c)] for c in r.boxes.cls.cpu().numpy()]
```

**연결**
- [YE D1·3교시 모델의 출력 읽기](#/ye/1/3) — `nms=False` 가 one-to-one 헤드
- [YE D1·5교시 Detector 모듈 만들기](#/ye/1/5) — 꺼낸 값을 `Detection` 으로 묶는다
- [YE D2·1교시 클래스와 라벨링 기준](#/ye/2/1) — 직접 학습하면 클래스 번호가 바뀐다

**상세 학습**

#### 이 교시에서 답하는 질문
탐지 결과를 화면에 그려 보는 것을 넘어, **값으로 꺼내 써야** 제품이 된다(사람 수 세기 · 위치 계산). 그리고 "얼마나 확실해야 찾았다고 할까" 는 누가 정할까? 이 교시는 결과에서 값을 꺼내고, 안전 제품에서 conf 를 어떻게 정할지 생각해 본다.

#### 개념 1 · Results 에서 상자 · 점수 · 클래스 꺼내기
`.cpu().numpy()` 로 numpy 배열을 만든다. 클래스는 소수로 들어 있어 `astype(int)` 로 바꾼다.

##### 🔎 왜 이렇게 되나
- **비유**: 은행 금고(GPU)에서 꺼낸 서류를 내 책상(CPU)으로 가져와야 펼쳐 볼 수 있다
- **① GPU 결과는 GPU 메모리에**: numpy 가 못 읽는다
- **② `.cpu()` 는 항상 안전**: CPU 에서는 아무 일도 안 한다
- **③ cls 가 소수인 이유**: 상자 · 점수 · 클래스를 한 표로 저장해서
- ⚠ 한 번에 `.cpu()` 하고 numpy 로 만든 뒤에 쓰자 — 반복해서 옮기면 느리다

<<CODE 4-c1 | 강의실 프레임 결과의 모양 · 점수 · 처리 시간>>

<<CODE 4-c3 | 사람 상자 · 점수 · 이름 꺼내기 — 빈칸 4>>

#### 개념 2 · 사람만 남기기와 conf 정하기
`classes=[0]` 으로 사람만 남기고, `avg_count` 로 conf 를 바꿔 가며 평균 개수의 변화를 본다. 안전 제품에서는 놓침(경보 없는 사고)이 오탐(헛경보)보다 위험해서 conf 를 너무 높이지 않는다.

<<CODE 4-c2 | classes=[0] — 전체 vs 사람만>>

<<CODE 4-1 | avg_count 만들기 — conf 를 바꿔 가며 평균 탐지 개수>>

<<CODE 4-c4 | avg_count 사용 예>>

#### 한 번에 정리
- `r.boxes.xyxy / conf / cls` → `.cpu().numpy()`, cls 는 `int` 로 바꿔 `r.names[번호]`
- `classes=[0]` — 사람만 (Day 2 이후엔 직접 학습한 번호)
- conf ↓ = 오탐 ↑, conf ↑ = 놓침 ↑ — 안전 제품은 놓침이 더 위험, v0.1 은 0.35
- ⚠ conf 는 모델 계산을 안 바꾼다 — 결과 거르기 기준

**연관 문제**

### 5교시 · Detector 모듈 만들기

**키워드**: `%%writefile`, `load()`, `Detection (@dataclass frozen)`, `wh · foot`, `Detector.detect(frame)`, `__init__ vs detect`

**개요**: 노트북 셀은 실험용이고 Jetson 에 옮기려면 `.py` 파일이 있어야 한다. `%%writefile` 로 셀 내용을 파일로 저장해 `import` 한다. 탐지 결과 하나는 **`Detection`**(상자 · 클래스 · 이름 · 점수 + 너비높이 `wh` · 발 위치 `foot`)으로 묶고, 프레임을 넣으면 `Detection` 목록을 돌려주는 **`Detector`** 를 만든다. 겉(약속)이 같으면 안(Ultralytics → TensorRT)을 바꿔도 영상 루프를 고칠 필요가 없다.

**한눈에 보기**
Detector — "프레임 넣으면 Detection 목록" 이라는 약속
> `detect(frame) → Detection 목록` 하나가 약속(인터페이스) — 안을 Ultralytics → TensorRT 로 바꿔도 6교시의 루프는 그대로
- **`Detection`** → `xyxy · cls · name · conf` + `wh = (x2−x1, y2−y1)` + `foot = ((x1+x2)/2, y2)`
- **발 위치** → 위험 구역은 바닥에 그리므로 상자 가운데가 아니라 **아래 가운데**
- **`__init__`** → 만들 때 한 번 (모델 불러오기) / **`detect`** → 프레임마다
- **⚠ import 한 파일은 기억된다** — 고친 뒤에는 `load()` 로 다시 불러온다

**핵심 용어**
- **모듈(module)**: `.py` 파일 — `import safetycam.detector` 로 불러 쓴다
- **dataclass**: 필드만 적으면 생성자 · 출력 · 비교가 자동으로 생기는 클래스
- **frozen**: 만든 뒤 값을 바꿀 수 없게 막는 옵션 — 다른 단계가 결과를 실수로 고치는 일 방지
- **인터페이스(약속)**: 겉모양이 같으면 속을 바꿔 끼울 수 있다 — 콘센트 모양이 같은 가전

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `%%writefile` | `%%writefile safetycam-edge/safetycam/detector.py` | 셀 내용을 실행하지 않고 파일로 저장 (`-a` 는 덧붙이기) |
| `load()` | `load("safetycam.detector")` | 파일을 (다시) 불러옴 — 환경 셀의 함수 |
| `Detection` | `Detection(xyxy=(…), cls=0, name="person", conf=0.87)` | 탐지 결과 하나 (frozen dataclass) |
| `Detector` | `Detector(model_path, conf=0.25, classes=None, device=None)` | 모델을 불러두고 `detect(frame)` 로 탐지 |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 5-c1 | `Detection` 의 `wh` `(114, 195)` · `foot` `(548.0, 354)` · 값을 바꾸면 `FrozenInstanceError` |
| 빈칸 5 | `dataclass` · `wh` 의 `y2 − y1` · `foot` 의 `y2` 를 채워 `Detection` 완성 → `detector.py` 저장 |
| 직접 구현 5-1 | `Detector.detect` — `predict(nms=False)` → `.cpu().numpy()` 로 꺼내기 → `Detection` 목록 |

**핵심 내용**

#### 노트북 셀을 제품 파일로
> `%%writefile 경로` 가 첫 줄이면 셀이 실행되지 않고 그 파일로 저장된다
- **`%%writefile -a`** → 같은 파일에 덧붙임 (한 파일을 여러 셀로 만들 때)
- **`load("safetycam.detector")`** → 파일을 다시 불러옴 — 파이썬은 import 한 파일을 기억한다
- **`safetycam.detector`** → "safetycam 폴더의 detector.py" — 폴더에 `__init__.py` 가 있어야 한다 (1교시)
- ⚠ 고친 뒤 그냥 import 하면 옛날 내용이 쓰인다

#### Detection — 결과 하나를 담는 상자
> 상자 · 점수 · 이름을 따로 들고 다니면 순서가 섞인다 — 하나로 묶고 너비높이 · 발 위치를 계산해 둔다
- **wh** → `(x2 − x1, y2 − y1)` — `(491, 159, 605, 354)` → `(114, 195)`
- **foot** → `((x1 + x2) / 2, y2)` → `(548.0, 354)`
- **왜 발** → 위험 구역은 바닥에 그린다 — 비스듬히 내려다볼 때 가운데를 쓰면 구역 밖의 키 큰 사람이 안으로 잘못 판정될 수 있다
- **문법** → `@dataclass`(필드만 적으면 자동), `frozen=True`(바꿀 수 없음), `@property`(괄호 없이 `d.foot`)
- ⚠ `d.conf = 0.5` 는 `FrozenInstanceError`

#### Detector — 프레임을 넣으면 Detection 목록
> `detect(frame)` 하나가 약속 — 안을 TensorRT 로 바꿔도 겉은 같다
- **`__init__(model_path, conf, classes, device)`** → 만들 때 한 번 모델을 불러오고 설정 저장 (몇 초 걸림)
- **`detect(frame)`** → 프레임마다 탐지 → `Detection` 목록
- **Day 4 · 5** → 안을 TensorRT 엔진 + 3교시 `e2e_filter` 로 바꾼다
- ⚠ 모델 불러오기를 `detect` 안에 두면 프레임마다 몇 초씩 걸린다

**기본 사용형태**
```python
d = Detection(xyxy=(491, 159, 605, 354), cls=0, name="person", conf=0.87)
d.wh      # (114, 195)
d.foot    # (548.0, 354)
detector = Detector("yolo26n.pt", conf=0.35, classes=[0])
dets = detector.detect(frame)      # Detection 목록
```

**연결**
- [YE D1·6교시 영상 루프와 그리기](#/ye/1/6) — `detector.detect(frame)` 를 루프 안에서 부른다
- [OT D5·2교시 YOLOv8n 엔진 만들기 · 후처리 연결](#/ot/5/2) — 같은 약속으로 안을 TensorRT 로 교체
- [YE D1·3교시 모델의 출력 읽기](#/ye/1/3) — 교체할 때 쓰는 `e2e_filter`

**상세 학습**

#### 이 교시에서 답하는 질문
지금까지는 노트북 셀에서 바로 실험했다. 제품은 `.py` 파일이어야 Jetson 에 옮길 수 있다. 그리고 결과를 상자 · 점수 · 이름으로 따로 들고 다니면 섞이기 쉽다. 이 교시는 **파일로 만들고, 결과를 묶고, 안을 바꿔 끼울 수 있는 탐지기**를 만든다.

#### 개념 1 · Detection — 결과 묶기와 발 위치
`@dataclass(frozen=True)` 로 필드만 적으면 `Detection(...)` 생성 · 출력 · 비교가 자동이다. `wh` 와 `foot` 은 `@property` 로 필요할 때 계산한다.

##### 🔎 왜 이렇게 되나
- **비유**: 택배 상자에 보낸 사람 · 받는 사람 · 내용물 라벨을 한 장에 붙이는 것
- **① 묶는 이유**: 순서가 섞이는 실수를 막는다
- **② 발인 이유**: 위험 구역은 바닥 — 서 있는 위치는 아래 가운데가 가장 잘 나타낸다
- **③ frozen**: 단계 사이에서 결과가 몰래 바뀌는 것을 막는다
- ⚠ 카메라 각도가 크게 다르면 발 위치도 오차가 있다 (Day 6 에서 구역을 바닥 좌표로)

<<CODE 5-c1 | Detection 사용 — wh · foot · 바꿀 수 없음>>

<<CODE 5-c2 | detector.py 만들기 — dataclass · wh · foot (빈칸 5)>>

<<CODE 5-c4 | Detector 클래스 — detect 완성 (직접 구현 5-1: 예측 → 꺼내기 → Detection 목록)>>

<<CODE 5-c3 | Detector 사용 예 — 매장 통로 프레임>>

#### 개념 2 · Detector — 겉은 같고 속은 바꿀 수 있다
Detector 의 약속은 `detect(frame) → Detection 목록` 뿐이다. 오늘은 안에서 Ultralytics `predict(nms=False)` 를 쓰고, Day 4 · 5 에 TensorRT 로 바꿔도 6교시의 영상 루프는 한 줄도 안 고친다.

#### 한 번에 정리
- `%%writefile` 로 셀 → 파일, 고친 뒤에는 `load()` 로 다시 불러옴
- `Detection` = `xyxy · cls · name · conf` + `wh` + `foot`(아래 가운데)
- `Detector.__init__` 은 한 번 · `detect` 는 프레임마다
- ⚠ 약속(`detect(frame) → Detection 목록`)을 지켜야 안을 바꿔 끼울 수 있다

**연관 문제**

### 6교시 · 영상 루프와 그리기

**키워드**: `읽기 → 탐지 → 그리기 → 저장`, `while True · break`, `원점 왼쪽 위 (y 는 아래로)`, `cv2.rectangle · putText`, `frame.copy()`, `VideoWriter`, `release`

**개요**: 영상 처리 프로그램은 거의 모두 **읽기 → 탐지 → 그리기 → 저장**을 영상이 끝날 때까지 반복한다. OpenCV 좌표는 원점이 **왼쪽 위**이고 y 가 아래로 커진다. 상자 · 라벨은 **복사본**에 그리고, 결과는 `VideoWriter` 로 영상 파일로 저장한다.

**한눈에 보기**
영상 루프 = 컨베이어 벨트
> 프레임 한 장이 읽기 → 탐지 → 그리기 → 저장 네 단계를 지나면 다음 프레임이 들어온다 — `ok` 가 False 면 영상 끝이라 `break`
- **좌표** → (0, 0) 은 왼쪽 위, x 오른쪽 · y 아래 → 상자 위쪽 `y1` < 아래쪽 `y2`
- **색** → `(B, G, R)`: `(0, 0, 255)` = 빨강
- **그리기는 `frame.copy()` 에** → 원본은 깨끗하게 (Day 6 판단 · 기록이 원본을 본다)
- **⚠ `VideoWriter` 크기 ≠ 프레임 크기면 오류 없이 빈 영상** — 입력 영상의 W, H 를 그대로

**핵심 용어**
- **영상 루프**: 프레임을 한 장씩 처리하며 반복하는 구조
- **코덱(codec)**: 영상 압축 방식 — `mp4v`
- **VideoWriter**: 프레임을 영상 파일로 저장하는 객체 — 끝나면 `release()` 필수

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `cv2.rectangle()` | `cv2.rectangle(그림, (x1, y1), (x2, y2), 색, 두께)` | 사각형 (두께 −1 이면 안을 채움) |
| `cv2.putText()` | `cv2.putText(그림, 글자, (x, y), 글꼴, 크기, 색, 두께)` | 글자 — `(x, y)` 는 글자 왼쪽 아래 |
| `cv2.VideoWriter()` | `cv2.VideoWriter(경로, fourcc, fps, (W, H))` | 영상 파일 저장 준비 (크기는 가로, 세로) |
| `draw_detections()` | `draw_detections(frame, dets, info="")` | 상자 · 라벨을 복사본에 그려 돌려줌 |
| `run_video()` | `run_video(source, out_path, detector, max_frames=None, timer=None)` | 영상 루프 전체 — 결과 영상 저장 |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 6-c1 | 루프 구조 — `read` → `break` → `detect` → `draw` → `write` |
| 빈칸 6 | `copy` · `rectangle` · 채우기 두께 `-1` 을 채워 `draw_detections` 완성 |
| 6-c3 | `run_video(one_by_one …, max_frames=3)` — 처음 3장은 빈 방이라 `people: 0` |
| 직접 구현 6-1 | `run_video` 루프 안 네 칸 — `detect` · `draw_detections` · `writer.write` · `log.append({"frame", "people"})` |

**핵심 내용**

#### 영상 루프
> 읽기 → 탐지 → 그리기 → 저장을 `ok` 가 False 가 될 때까지 반복
- **`while True` + `break`** → 조건 없이 반복, 영상 끝(`ok = False`)에서 `break` 로 빠져나감
- **`set` 없이 `read`** → 차례로 다음 장
- **`max_frames`** → 수업에서는 앞부분 N장만 (`while i < max_frames`)
- ⚠ `break` 가 없으면 영상이 끝나도 무한 반복

#### 좌표계와 그리기
> OpenCV 는 원점이 왼쪽 위 — 상자 위쪽 `y1` 이 아래쪽 `y2` 보다 작다
- **`cv2.rectangle`** → 상자 테두리(두께 2), 두께 −1 이면 채우기(라벨 배경)
- **`cv2.putText`** → `(x, y)` = 글자 왼쪽 아래(기준선)
- **라벨은 3번에 나눠** → ① 테두리 ② 라벨 배경(채우기) ③ 그 위에 흰 글자
- **정수 좌표** → `Detection` 좌표는 소수 → `map(int, d.xyxy)`
- ⚠ 원본에 그리면 다음 단계가 상자가 그려진 사진을 본다 — `frame.copy()` 에 그린다

#### 영상으로 저장
> `fps · W · H` 를 입력 영상에서 읽어 `VideoWriter` 에 그대로 넘기고, 끝나면 `release()`
- **`cap.get(cv2.CAP_PROP_FPS)`** → 입력 영상의 속도 (W · H 도 `CAP_PROP_FRAME_WIDTH/HEIGHT`)
- **`VideoWriter(경로, fourcc("mp4v"), fps, (W, H))`** → 크기는 (가로, 세로)
- **`writer.release()`** → 안 닫으면 파일 끝 정보가 안 써져 **깨진 파일**
- ⚠ 크기가 다르면 오류 없이 빈 영상이 만들어진다

**기본 사용형태**
```python
while True:
    ok, frame = cap.read()
    if not ok: break
    dets = detector.detect(frame)
    vis = draw_detections(frame, dets)      # 복사본에 그림
    writer.write(vis)
writer.release()
```

**연결**
- [YE D1·5교시 Detector 모듈 만들기](#/ye/1/5) — 루프 안의 `detector.detect(frame)`
- [VB D1·7교시 영상 파일 파이프라인](#/vb/1/7) — 영상을 프레임별로 처리하는 같은 구조
- [YE D1·7교시 설정 · 시간 측정](#/ye/1/7) — `run_video` 의 `with t("read"):` 자리에 진짜 타이머를 넣는다

**상세 학습**

#### 이 교시에서 답하는 질문
한 프레임을 탐지하는 것은 되었다. **영상 전체**를 처리해서 상자가 그려진 결과 영상을 만들려면? 프로그램은 어떤 모양이어야 하고, OpenCV 에서 그림을 그릴 때 무엇을 조심해야 할까?

#### 개념 1 · 영상 루프와 그리기
영상 처리는 컨베이어 벨트다. 읽기 · 탐지 · 그리기 · 저장을 네 칸으로 두고, 그리기는 복사본에서 한다. 그림 좌표는 정수여야 하고 색은 `(B, G, R)` 이다.

##### 🔎 왜 이렇게 되나
- **비유**: 공장 컨베이어 벨트 — 부품(프레임) 하나가 네 공정을 지나면 다음 부품이 온다
- **① 복사본에 그리는 이유**: 원본은 다음 단계(판단 · 기록)가 쓴다
- **② 좌표가 왼쪽 위인 이유**: 이미지는 줄(위→아래) 순서로 저장
- **③ 정수 변환**: 픽셀 위치는 소수가 없다
- ⚠ `cv2.putText` 의 `(x, y)` 는 글자의 왼쪽 **아래**라 상자 위쪽 바로 위에 두려면 y 를 올려야 한다

<<CODE 6-c1 | 영상 루프의 구조 — 읽기 → 탐지 → 그리기 → 저장>>

<<CODE 6-c2 | draw.py 만들기 — copy · rectangle · 채우기 (빈칸 6)>>

#### 개념 2 · 영상 저장과 run_video
`run_video` 는 `VideoCapture` 와 `VideoWriter` 를 열고 루프를 돌며 프레임마다 `{'frame': 번호, 'people': 사람 수}` 를 기록한다.

<<CODE 6-c4 | app.py — run_video 의 루프 안 네 칸 채우기 (직접 구현 6-1: 탐지 · 그리기 · 저장 · 로그)>>

<<CODE 6-c3 | run_video 사용 예 — 처음 3장>>

#### 한 번에 정리
- 영상 루프 = 읽기 → 탐지 → 그리기 → 저장, `ok = False` 에서 `break`
- 좌표 원점은 왼쪽 위, 색은 BGR, 정수 좌표, `frame.copy()` 에 그린다
- `VideoWriter` 의 크기는 입력 영상의 (W, H) 그대로, 끝에 `release()`
- ⚠ 안 닫거나 크기가 다르면 깨진 · 빈 영상

**연관 문제**

### 7교시 · 설정 · 시간 측정 → v0.1 완성

**키워드**: `config.yaml`, `yaml.safe_load`, `Detector(**cfg["detector"])`, `time.perf_counter`, `warm-up`, `평균 · p95`, `FPS = 1000 ÷ ms`, `StageTimer`

**개요**: 자주 바뀌는 값(모델 · conf)은 코드에서 빼 **config.yaml** 로 관리한다. 속도는 느낌이 아니라 숫자로 — `perf_counter` 로 **단계별(읽기 · 탐지 · 그리기 · 저장)**, **warm-up 후** 잰다. **평균 · p95 · FPS** 로 정리하면(`StageTimer`) Day 4 · 5 에 Jetson · TensorRT 와 비교할 기준이 된다. 모두 묶어 v0.1 을 완성한다.

**한눈에 보기**
설정과 시간 측정
> 설정은 코드 밖(YAML), 속도는 숫자(평균 · p95 · FPS) — 오늘 기준을 제대로 재 둬야 Day 4 · 5 에 "얼마나 빨라졌는지" 비교한다
- **FPS** → 1000 ÷ 한 프레임 처리 시간(ms): 50 ms → 20 FPS, 목표 15 FPS = 66.7 ms 이내
- **원칙** → `perf_counter` · warm-up 후 · 단계별 · 평균 + p95
- **`Detector(**cfg["detector"])`** → 딕셔너리를 이름=값 인자로 풀기
- **⚠ YAML 은 들여쓰기가 의미** — Tab 대신 공백, 같은 단계는 칸을 맞춘다

**핵심 용어**
- **YAML**: 사람이 읽고 쓰기 쉬운 설정 파일 형식 — `키: 값`, 들여쓰기 = 딕셔너리 안의 딕셔너리
- **warm-up**: 처음 몇 번은 모델을 메모리에 올리는 준비 시간이 섞여 느리다 → 버리고 잰다
- **p95**: 100번 중 95번은 이 시간 안 — 가끔 느린 프레임(화면 끊김)을 잡는다
- **FPS**: 1초에 처리하는 프레임 수

**이 교시에서 만드는 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `yaml.safe_load()` | `cfg = yaml.safe_load(open("config.yaml"))` | YAML 설정 → 딕셔너리 |
| `time.perf_counter()` | `t0 = time.perf_counter()` | 짧은 시간을 정밀하게 재는 시계 |
| `StageTimer` | `with timer("detect"): …` | 단계 이름별 시간을 ms 로 기록 — `summary()` · `fps()` |
| `np.percentile()` | `np.percentile(ms, 95)` | 백분위(p95) — 두 번째 값은 0 ~ 100 |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 7-c1 | `cfg["detector"]` → `Detector(**cfg["detector"])` |
| 7-c2 | `with timer("detect"):` 블록의 시간이 `timer.records["detect"]` 에 ms 로 쌓임 |
| 빈칸 7 | `config.yaml` 작성 — `model_path` · `conf: 0.35` · `classes: [0]` · `video.source` |
| 직접 구현 7-1 | `StageTimer.summary` (mean · p95 표) · `fps` |

**핵심 내용**

#### config.yaml — 값은 코드 밖으로
> 자주 바뀌는 값(모델 · conf)을 설정 파일로 빼면 코드는 그대로, 설정만 바꾼다
- **YAML 문법** → `conf: 0.35`(숫자), 들여쓰기 = 안쪽 딕셔너리, `[0]` = 리스트, `#` = 주석
- **읽기** → `yaml.safe_load(파일)` → 딕셔너리 (`safe_` 는 안전한 방식)
- **풀어 넘기기** → `Detector(**cfg["detector"])` = `Detector(model_path=…, conf=0.35, classes=[0])`
- **Day 2 에서** → `model_path` 한 줄만 새 모델로 바꾸면 v0.2
- ⚠ 들여쓰기가 의미다 — Tab 대신 공백

#### 시간을 올바르게 재기
> 숫자로 말한다 — `perf_counter` · warm-up 후 · 단계별 · 평균과 p95
- **FPS** → 1000 ÷ ms (50 ms = 20 FPS, 목표 15 FPS = 한 프레임 66.7 ms 이내)
- **warm-up** → 처음 몇 번은 준비 시간이 섞여 느리다
- **단계별** → 읽기 · 탐지 · 그리기 · 저장 중 어디가 느린지 알아야 고친다
- **평균 + p95** → 평균은 보통 속도, p95 는 가끔 느린 프레임
- ⚠ `time.time()` 보다 `perf_counter()` 가 짧은 시간에 정확하다

#### with 로 시간 재기 — StageTimer
> `with timer("detect"):` 블록에 들어갈 때 시계를 누르고 나올 때 다시 눌러 그 사이를 기록
- **`records`** → `{"read": [1.2, 1.1, …], "detect": [52.3, …], …}` (ms 목록)
- **`summary()`** → 단계별 `mean_ms` · `p95_ms` 표 / **`fps()`** → 1000 ÷ (단계별 평균의 합)
- **예** → 10 ms + 20 ms 단계 → 평균 합 30.2 ms → 약 33 FPS
- ⚠ `np.percentile(목록, 95)` — 0.95 가 아니라 95

**기본 사용형태**
```python
cfg = yaml.safe_load(open("config.yaml"))
detector = Detector(**cfg["detector"])
timer = StageTimer()
with timer("detect"):
    dets = detector.detect(frame)
print(timer.summary(), timer.fps())
```

**연결**
- [OT D3·2교시 시간을 재는 법: warm-up · 평균 · p95 · FPS](#/ot/3/2) — 같은 측정 원칙을 ONNX Runtime 에서
- [YE D2·7교시 학습 결과 읽기 → v0.2 완성](#/ye/2/7) — `config.yaml` 의 `model_path` 한 줄로 v0.2
- [YE D1·6교시 영상 루프와 그리기](#/ye/1/6) — `with t("read"):` 자리에 진짜 타이머

**상세 학습**

#### 이 교시에서 답하는 질문
v0.1 은 돌아가지만 두 가지가 아쉽다. 모델 · conf 를 바꿀 때마다 코드를 고쳐야 하고, "빠르다" 를 느낌으로만 말한다. Day 4 · 5 에 Jetson · TensorRT 로 바꿨을 때 얼마나 빨라졌는지 말하려면 오늘의 기준 속도가 필요하다.

#### 개념 1 · 설정 파일로 빼기
`config.yaml` 에 `detector`(모델 · conf · classes) · `video`(source) 를 적고 코드는 읽어서 쓴다.

##### 🔎 왜 이렇게 되나
- **비유**: 게임 프로그램은 그대로 두고 "설정 메뉴" 만 바꾸는 것
- **① 코드를 안 고친다**: 실수가 줄고 Jetson 에 다시 옮길 필요가 없다
- **② `**` 풀기**: 딕셔너리의 키 이름이 곧 인자 이름
- **③ YAML 을 쓰는 이유**: 사람이 읽고 고치기 쉽다
- ⚠ 키 이름이 `Detector.__init__` 인자와 다르면 `TypeError`

<<CODE 7-c3 | config.yaml 만들기 — 빈칸 7>>

<<CODE 7-c1 | cfg["detector"] 를 Detector 로 풀어 넘기기>>

#### 개념 2 · 단계별 시간 재기와 StageTimer
평균은 보통 속도, p95 는 가끔 느린 프레임을 잡는다. `fps = 1000 ÷ 단계별 평균의 합`.

<<CODE 7-c2 | with timer("detect") — 단계별 시간 기록>>

<<CODE 7-c5 | timer.py — StageTimer 의 summary · fps 채우기 (직접 구현 7-1)>>

<<CODE 7-c4 | StageTimer 사용 예 — 10 ms · 20 ms 단계>>

<<CODE 7-c6 | v0.1 실행 — worker_zone 영상으로 결과 영상 · 시간 표>>

#### 한 번에 정리
- 설정은 `config.yaml` 로, `Detector(**cfg["detector"])`
- 시간 = `perf_counter` · warm-up 후 · 단계별 · 평균 + p95, FPS = 1000 ÷ ms
- v0.1 = 영상 → 탐지(YOLO26n · conf 0.35 · 사람만) → 그리기 → 저장 + 시간 표
- ⚠ 이 기준을 기록해 두어야 Day 4 · 5 에 비교한다

**연관 문제**

### 8교시 · 복습

**키워드**: `v0.1 점검 셀`, `직접 구현 정답 열람 횟수`, `저장소 zip`

**개요**: 새 내용은 없다. 24문항 복습 워크시트 → 틀린 교시를 애니메이션으로 다시 보기 → **v0.1 점검 셀**(6개 항목 ✅/❌) 실행 → 저장소 zip 을 Drive 에 저장한다. Day 2 에서 이어서 쓴다.

**핵심 내용**

#### Day 1 한눈에
> 프레임 → 첫 탐지 → 구조 → 출력 읽기 → 결과 다루기 → Detector → 영상 루프 → 설정 · 시간 → v0.1
- **1** → `get_frame` · `predict` / **2** → Backbone · Neck · Head, YOLOv8 → 26
- **3** → letterbox · 8,400 · 두 헤드(NMS vs NMS-free) / **4** → `r.boxes` · `classes=[0]` · conf
- **5 ~ 6** → `Detection` · `Detector` · 영상 루프 / **7** → `config.yaml` · `StageTimer` · FPS
- ⚠ Day 2 예고 — v0.2: 사전학습 모델은 안전모를 모른다 → 데이터를 모아 직접 학습

**기본 사용형태**
```python
checks = []
def _chk(name, fn):
    try: checks.append((name, bool(fn())))
    except Exception as e: checks.append((name, False))
```

**연결**
- [YE D2·8교시 복습](#/ye/2/8) — Day 2 의 v0.2 점검 셀

**연관 문제**
