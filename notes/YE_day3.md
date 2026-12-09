## Day 3 — 재고 · 고치고 · 내보내기: SafetyCam Edge v0.3

### 1교시 · 탐지 지표 깊이 읽기 — AP · PR 곡선 · 혼동 행렬

**키워드**: `Precision · Recall`, `PR 곡선 → AP`, `mAP50 vs mAP50-95`, `혼동 행렬`, `head 의 Recall`

**개요**: Day 2 에서 본 Precision(정밀도) · Recall(재현율)은 **conf 기준에 따라 바뀐다**. conf 를 0 → 1 로 움직이며 점을 이으면 PR 곡선이고, 그 아래 넓이가 AP 다. 전체 숫자(mAP) 하나보다 **제품이 가장 두려워하는 실수** — 미착용(head)을 놓치는 것 — 의 Recall 을 먼저 본다.

**한눈에 보기**
지표 읽기 — 숫자 하나가 아니라 "무엇을 놓쳤나" 를 본다
> Precision = TP ÷ (TP + FP) (찾았다는 것 중 맞은 비율), Recall = TP ÷ (TP + FN) (정답 중 찾아낸 비율) — conf 를 내리면 Recall ↑ · Precision ↓
- **AP** → PR 곡선 아래 넓이 (1 에 가까울수록 좋음) / **mAP** → 클래스마다 AP 를 구해 평균
- **mAP50** → IoU 0.5 이상이면 맞힘 / **mAP50-95** → IoU 0.5 ~ 0.95 (10단계) 평균 — 상자를 얼마나 정확히 그렸나
- **혼동 행렬** → 대각선 = 맞힘, background 행 = 놓침(FN), 대각선 밖 = 클래스를 착각
- **⚠ SafetyCam 은 전체 mAP 보다 head 의 Recall 을 먼저 본다** — 미착용을 놓치면 경고가 안 울린다

**핵심 용어**
- **Precision(정밀도)**: 모델이 "찾았다" 한 것 중 진짜 맞은 비율 — 낮으면 헛경보가 많다
- **Recall(재현율)**: 실제 정답 중 모델이 찾아낸 비율 — 낮으면 놓치는 게 많다
- **AP(Average Precision)**: PR 곡선 아래 넓이. 클래스마다 하나씩 나옴
- **mAP**: AP 를 클래스마다 구해 평균 (m = mean)
- **혼동 행렬(confusion matrix)**: 정답 클래스 × 예측 클래스 표 — 무엇을 무엇으로 착각했나

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `YOLO.val()` | `YOLO(path).val(data=..., imgsz=640, batch=16, plots=True)` | val 묶음 전체에 탐지를 돌려 정답과 비교 → 지표 묶음(`metrics`) |
| `metrics.box.ap50` | `metrics.box.ap50[i]` | 클래스별 AP50 배열 (순서는 `ap_class_index`) |
| `metrics.box.ap_class_index` | `for i, c in enumerate(metrics.box.ap_class_index)` | 위 클래스별 배열의 순서 = 클래스 번호 |
| `val_table()` | `val_table(metrics)` | 평가 결과를 행 = 클래스 · 열 = P · R · AP50 · AP50-95 표로 정리 (`tools/metrics_table.py`) |
| `DataFrame.T` | `pd.DataFrame(rows).T` | 행 · 열 바꾸기 (전치) |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 예제 1-A | v0.2 를 val 206장으로 평가 — mAP50 · mAP50-95 · 추론 시간 |
| 빈칸 1 | 클래스별 AP50 · AP50-95 · Recall 꺼내기 |
| 직접 구현 1-1 | `val_table` — 클래스마다 한 행 + `all` 행 |
| 예제 1-B | people_walk 영상에서 head 가 한 번이라도 나온 프레임 비율 |

**핵심 내용**

#### Precision · Recall · AP
> AP = PR 곡선 아래 넓이 — conf 기준을 0 → 1 로 움직이며 (Recall, Precision) 점을 이은 곡선이 오른쪽 위로 꽉 찰수록 1
- **식** → Precision = TP ÷ (TP + FP), Recall = TP ÷ (TP + FN)
- **왜 곡선** → conf 를 내리면 더 많이 찾아 Recall ↑ · Precision ↓, 올리면 반대 — 한 기준에서의 점수가 아니라 전체를 한 숫자로
- **비유** → 그물을 넓게 던지면 물고기를 많이 잡지만(Recall ↑) 쓰레기도 올라온다(Precision ↓)
- ⚠ 한 conf 에서의 P · R 과 AP 는 다르다 — AP 는 모든 conf 를 한꺼번에 본 값

#### mAP50 vs mAP50-95
> AP50 = IoU 0.5 이상을 맞힘으로 센 AP, AP50-95 = IoU 0.5, 0.55, … 0.95 (10단계)에서 각각 구해 평균 — 뒤쪽이 상자 정확도에 더 엄격
- **mAP50** → "물체를 찾았나" 중심
- **mAP50-95** → "상자를 얼마나 정확히 그렸나" 까지
- **예** → v0.2 (강사 실행) mAP50 0.800 · mAP50-95 0.599, head 의 AP50 0.611 이 가장 낮음
- ⚠ 모델끼리 비교는 같은 방법 · 같은 imgsz 로 잰 숫자끼리 — `val()` 기본은 one-to-many 헤드 + NMS (NMS-free 로 잰 숫자는 6교시)

#### 혼동 행렬과 제품 관점
> 세로 = 예측, 가로 = 정답 (Ultralytics 그림) — 대각선이 맞힘, 대각선 밖이 착각, background 행이 놓침
- **background 행** → 정답은 있는데 아무것도 예측 안 함 = FN (놓침)
- **background 열** → 정답이 없는데 예측함 = FP (헛것)
- **실수의 값** → head 놓침(FN) = 사고 위험 가장 큼 · 배경을 head 로(FP) = 헛경보 · helmet 놓침 = 판단 불가
- ⚠ 축이 문서마다 반대일 수 있다 — 그림의 축 이름을 먼저 읽는다

**기본 사용형태**
```python
metrics = YOLO(str(V02)).val(data=str(DATA_YAML), imgsz=640, batch=16, plots=True, device=DEVICE)
for i, c in enumerate(metrics.box.ap_class_index):
    print(OURS[int(c)], metrics.box.ap50[i], metrics.box.r[i])
print("전체 mAP50", metrics.box.map50)
```

**연결**
- [YE D2·7교시 학습 결과 읽기 → v0.2 완성](#/ye/2/7) — 거기서 본 precision · recall · mAP 를 클래스별 · 곡선으로 깊이 읽는다
- [YE D2·5교시 데이터 나누고 점검하기](#/ye/2/5) — head 가 가장 적은 데이터 → AP 가 가장 낮은 이유
- [YE D3·2교시 오류 분석](#/ye/3/2) — 지표가 "얼마나" 를 알려 주면, 오류 분석은 "왜" 를 찾는다
- [NN D4·5교시 과적합](#/nn/4/5) — val 지표가 학습 지표와 다를 때를 읽는 눈

**상세 학습**

#### 이 교시에서 답하는 질문
Day 2 끝에서 v0.2 의 mAP 를 한 번 봤다. 그런데 "mAP50 0.800" 은 좋은 숫자일까, 그리고 **어디가 약한가?** 이 교시는 숫자를 클래스별로 쪼개고, 곡선과 혼동 행렬로 "무엇을 놓치나" 를 읽어 제품에 가장 중요한 숫자(head 의 Recall)를 고른다.

#### 개념 1 · Precision · Recall 과 PR 곡선
**무엇인가**: 탐지는 두 가지로 틀린다 — 없는 걸 있다고 하거나(FP), 있는 걸 못 찾거나(FN). 두 틀림을 각각 비율로 만든 것이 Precision 과 Recall 이다.

| 기호 | 뜻 |
|---|---|
| TP | 맞힌 것 (정답과 IoU 0.5 이상 · 같은 클래스) |
| FP | 헛것 (짝이 될 정답 없음) |
| FN | 놓친 것 (아무 예측과도 짝이 안 된 정답) |

식: Precision = TP ÷ (TP + FP), Recall = TP ÷ (TP + FN). **왜 필요한가**: 모든 사람을 "head" 라고 찍으면 Recall 은 1 이지만 Precision 이 무너진다 — 한쪽만으로는 속일 수 있어 둘을 함께 본다. conf 를 0 → 1 로 움직이며 (Recall, Precision) 점을 이으면 PR 곡선이고, 그 아래 넓이가 AP 다.

예제 숫자: 예측 10개 중 8개가 맞고(TP 8, FP 2) 정답이 10개면 Precision = 8 ÷ 10 = 0.8, Recall = 8 ÷ 10 = 0.8. conf 를 올려 예측이 5개(모두 TP)로 줄면 Precision = 1.0, Recall = 0.5 — 올리면 "깨끗하지만 놓침" 이 된다.

##### 🔎 왜 이렇게 되나
- **비유**: 그물을 넓게 던지면(conf ↓) 많이 잡지만 쓰레기도 올라온다
- **① conf 를 내리면**: 점수가 낮은 예측도 남아 TP 와 FP 가 함께 늘어난다
- **② Recall ↑ · Precision ↓**: TP 가 늘어 Recall 은 오르고, FP 가 더 빨리 늘면 Precision 은 내려간다
- **③ AP**: 모든 conf 를 한 번에 요약 — "깨끗하게, 많이" 잡을수록 넓이가 커진다
- ⚠ AP 하나로는 "어느 conf 에서 쓸지" 를 못 정한다 → 7교시 권장 conf

<<CODE 1-c1 | v0.2 평가 — mAP50 · mAP50-95 · 추론 시간 (예제 1-A)>>

#### 개념 2 · mAP50 과 mAP50-95
mAP50 은 "정답과 IoU 0.5 이상이면 맞힘" 한 기준으로 AP 를 구한다. mAP50-95 는 기준을 0.5 · 0.55 · … · 0.95 의 10단계로 올려 가며 AP 를 구해 평균한다 — 상자가 조금만 어긋나도 점수가 깎인다. v0.2 는 mAP50 0.800 인데 mAP50-95 는 0.599 로 낮다: **찾기는 하지만 상자가 아주 정밀하지는 않다.** head 는 AP50 0.611 로 가장 낮다 — 머리 상자가 작아 IoU 를 맞추기 어렵고 데이터도 가장 적다.

![v0.2 의 클래스별 AP50 — head 가 가장 낮다](assets/fig/ye/d3-ap-by-class.svg)

<<CODE 1-c2 | 클래스별 AP50 · AP50-95 · Recall 꺼내기 (빈칸 1)>>

<<CODE 1-c3 | v0.2 지표 표 — 강사 실행 값>>

#### 개념 3 · 혼동 행렬 읽기와 제품 관점
혼동 행렬은 "정답이 무엇이었고 모델은 무엇이라 했나" 의 표다. 대각선이 맞힘이고, background 행은 놓침(FN), background 열은 헛것(FP)이다.

| 실수 | 제품에서 일어나는 일 | 무게 |
|---|---|---|
| head 를 놓침 (FN) | 미착용 작업자에게 경고 안 울림 | 가장 나쁨 |
| 배경 · 모자를 head 로 (FP) | 헛경보 → 경고를 무시하게 됨 | 중간 |
| helmet 을 놓침 | 착용 여부 판단 불가 | 비교적 작음 |

그래서 SafetyCam 은 **head 의 Recall** 을 먼저 보고, 그다음 헛경보가 견딜 만한지 Precision 을 본다 (Day 6 의 지속 시간 규칙이 헛경보를 한 번 더 거른다). v0.2 의 head Recall 은 0.492 — 미착용 약 두 명 중 한 명을 놓친다는 뜻이라, 오늘 고칠 1순위다.

#### 개념 4 · 평가 결과를 표로 — val_table
`model.val()` 이 돌려준 `metrics.box` 의 클래스별 배열(`p` · `r` · `ap50` · `ap`)은 모두 `ap_class_index` 순서다. 클래스마다 한 행씩 쌓고 `all` 행(`mp` · `mr` · `map50` · `map`)을 더한 뒤 `.T` 로 뒤집으면 표가 된다.

<<CODE 1-c4 | val_table 만들기 — 클래스마다 한 행 + 전체 행 (직접 구현 1-1)>>

<<CODE 1-c5 | people_walk 에서 head 가 나온 프레임 비율 (예제 1-B)>>

#### 한 번에 정리
- Precision = 맞은 비율, Recall = 찾아낸 비율 — conf 를 내리면 Recall ↑ Precision ↓, PR 곡선 넓이 = AP
- mAP50 = 찾았나 · mAP50-95 = 상자를 얼마나 정확히 그렸나
- 혼동 행렬의 background 행 = 놓침. 제품 기준으로는 head 의 Recall 이 1순위 (v0.2 는 0.492)
- ⚠ `ap_class_index` 의 `i` 와 클래스 번호 `c` 는 다르다 — 배열은 `i`, 이름은 `c`

**연관 문제**

### 2교시 · 오류 분석 — 틀린 예 모아 보기

**키워드**: `TP · FP · FN`, `IoU ≥ 0.5 짝짓기`, `점수 높은 순`, `오류 유형`, `원인별 개선`

**개요**: 지표는 "얼마나" 틀렸는지만 알려 준다. **왜** 틀렸는지는 틀린 예를 직접 모아 봐야 한다. 예측을 점수 높은 순으로 정답과 짝지어 TP · FP · FN 으로 나누고, FN 은 크기별로 · FP 는 유형별(클래스 혼동 · 배경 · 모자)로 센다. 원인이 다르면 고치는 방법도 다르다.

**한눈에 보기**
오류 분석 — 예측과 정답을 짝지으면 세 가지가 남는다
> 같은 클래스 정답과 IoU ≥ 0.5 이고 그 정답이 아직 안 쓰였으면 TP, 짝이 없으면 FP, 끝까지 짝이 없는 정답은 FN
- **순서** → 점수(conf) 높은 예측부터 — 같은 사람에게 상자가 둘이면 높은 쪽 TP, 낮은 쪽 FP(중복)
- **FN 원인** → 작은 물체(머리 짧은 변 16 px 미만) · 가림 · 역광 · 흐림
- **FP 원인** → head ↔ helmet 혼동 · 배경 오인 · 모자 오인
- **⚠ 정답 하나에는 예측 하나만** — `used` 집합으로 막는다

**핵심 용어**
- **TP · FP · FN**: 맞힘 · 헛것 · 놓침
- **IoU(Intersection over Union)**: 겹친 넓이 ÷ 합친 넓이 (Day 1)
- **클래스 혼동**: 다른 클래스 정답과 IoU ≥ 0.5 인 FP (head 를 helmet 으로)
- **중복 예측**: 같은 사람에게 상자가 둘 — 낮은 점수 쪽이 FP

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `iou()` | `iou(a, b)` | 상자 둘 `[x1, y1, x2, y2]` 의 IoU |
| `match_errors()` | `match_errors(preds, gts, iou_thr=0.5)` | 예측 · 정답 짝짓기 → `{"tp", "fp", "fn"}` (`tools/error_gallery.py`) |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 2-c1 | IoU 식 (겹친 가로 · 세로 · 넓이) |
| 빈칸 2 | `iou` 의 `inter` · `union` 을 채워 첫 예측이 TP 인지 확인 |
| 직접 구현 2-1 | `match_errors` — 점수순 · 같은 클래스 · 안 쓴 정답 중 IoU 최대 |
| 예제 2-A | val 206장 전체의 클래스별 TP · FP · FN · P · R, 놓친 head 의 크기 |
| 예제 2-B | 매장 영상 `store_aisle` (학습에 없던 장면) 에서 모자 · 머리 확인 |

**핵심 내용**

#### TP · FP · FN 짝짓기
> 예측을 conf 높은 순으로 놓고, 같은 클래스 · 안 쓴 정답 중 IoU 가 가장 큰 것과 짝 — 그 IoU 가 0.5 이상이면 TP
- **식** → IoU = ix × iy ÷ (a 넓이 + b 넓이 − ix × iy), ix = max(0, min(a.x2, b.x2) − max(a.x1, b.x1))
- **예** → 정답 head `[0, 0, 10, 10]` · 예측 0.9 `[1, 1, 10, 10]` (IoU 0.81) → TP, 예측 0.6 `[0, 0, 9, 9]` (IoU 0.81) → 정답이 이미 쓰여 FP(중복)
- **FN** → 짝이 안 된 정답 (위 예에서 helmet 정답 하나)
- ⚠ IoU 가 0.5 를 넘어도 정답이 이미 짝지어졌으면 FP — 정답 하나에 TP 하나

#### 오류 유형 — 틀린 예를 모으면 패턴이 보인다
> FN 은 "왜 못 봤나", FP 는 "무엇으로 착각했나" 로 나눠 센다
- **FN 작은 물체** → 640 사진에서 머리 짧은 변 16 px 미만
- **FP 클래스 혼동** → 다른 클래스 정답과 IoU ≥ 0.5 (head ↔ helmet)
- **FP 배경 · 모자** → 어떤 정답과도 안 겹침 / 매장 영상의 모자를 helmet 으로
- ⚠ 숫자만 보지 말고 틀린 사진을 실제로 본다 — `store_aisle` 처럼 학습에 없던 장면에서 가장 잘 드러난다

#### 원인별 개선 방향
> 원인이 다르면 처방이 다르다 — 헛경보가 잦다고 무조건 conf 를 올리면 Recall 이 깎인다
- **작은 머리를 놓침** → imgsz ↑ · scale 증강 · 작은 물체 사진 (3 · 4교시)
- **head 데이터 부족 · 모자 오인** → head 사진 추가 · 모자 쓴 사진을 head 로 라벨링 (실무 과제)
- **조명 · 역광** → 밝기(hsv_v) 증강 · 현장 프레임 추가 (3교시)
- **헛경보** → conf ↑ (Recall 과 맞바꿈) · Day 6 지속 시간 규칙 · 7교시 권장 conf

**기본 사용형태**
```python
res = match_errors(preds, gts)                 # preds: [x1, y1, x2, y2, conf, cls] · gts: [x1, y1, x2, y2, cls]
print(len(res["tp"]), len(res["fp"]), len(res["fn"]))
recall = len(res["tp"]) / max(1, len(res["tp"]) + len(res["fn"]))
```

**연결**
- [YE D1·4교시 결과 다루기와 conf](#/ye/1/4) — 오늘의 IoU 는 Day 1 에서 본 식 그대로
- [YE D3·1교시 탐지 지표](#/ye/3/1) — 1교시의 TP · FP · FN 을 이 교시가 직접 센다
- [YE D2·1교시 클래스와 라벨링 기준](#/ye/2/1) — 모자 · 두건은 head 라는 기준이 FP 를 줄이는 쪽
- [YE D6·1교시 추적이란](#/ye/6/1) — 같은 IoU 로 프레임 사이를 잇는다

**상세 학습**

#### 이 교시에서 답하는 질문
1교시에서 head 의 Recall 이 0.492 로 낮다는 걸 알았다. 그런데 **어떤 head 를 놓칠까?** 그리고 헛경보는 무엇을 잘못 본 걸까? 이 교시는 예측과 정답을 코드로 짝지어 틀린 예를 모으고, 원인에 맞는 개선 방향을 고른다.

#### 개념 1 · 예측과 정답을 짝짓는 규칙
짝짓기의 규칙은 세 개다. ① **점수 높은 예측부터** (확신이 큰 것이 먼저 정답을 차지한다) ② **같은 클래스** 정답만 후보 ③ **이미 짝지어진 정답은 제외**. 후보 중 IoU 가 가장 큰 것의 IoU 가 0.5 이상이면 TP, 아니면 FP. 마지막에 짝이 없는 정답이 FN 이다.

| 판정 | 조건 | 그림 색 |
|---|---|---|
| TP | 같은 클래스 · IoU ≥ 0.5 · 정답이 안 쓰임 | 초록 |
| FP | 짝이 될 정답 없음 (배경 · 다른 클래스 · 이미 쓰인 정답) | 빨강 |
| FN | 끝까지 짝이 없는 정답 | 주황 점선 |

예제 숫자: 정답 `[0, 0, 10, 10]` (넓이 100) 과 예측 `[1, 1, 10, 10]` (넓이 81) — 겹침 9 × 9 = 81, 합집합 100 + 81 − 81 = 100 → IoU = 81 ÷ 100 = 0.81. 예측 `[0, 0, 9, 9]` 도 81 ÷ 100 = 0.81 이지만 정답이 이미 쓰여 FP.

##### 🔎 왜 이렇게 되나
- **비유**: 한 자리에 한 명만 앉을 수 있는 좌석 배정 — 확신이 큰 사람부터 앉힌다
- **① 점수순**: 점수가 낮은 중복 상자가 정답을 가로채지 않게
- **② 같은 클래스**: head 정답을 helmet 예측이 가져가면 클래스 오류가 숨는다
- **③ `used`**: 정답 하나에 예측 하나 — 중복 예측은 FP 로 드러남
- ⚠ IoU 함수가 틀리면 모든 판정이 흔들린다 — 빈칸 2 의 `inter` · `union` 이 핵심

<<CODE 2-c1 | IoU 식 — 겹친 가로 · 세로 · 넓이>>

<<CODE 2-c2 | iou 완성하고 첫 예측이 TP 인지 보기 (빈칸 2)>>

<<CODE 2-c3 | match_errors 호출 예 — tp 1 · fp 2 · fn 1>>

<<CODE 2-c4 | match_errors 만들기 — 점수순 · 같은 클래스 · 안 쓴 정답 (직접 구현 2-1)>>

#### 개념 2 · 틀린 예를 유형별로 모으기
val 206장 전체에 `match_errors` 를 돌려 클래스별 TP · FP · FN 을 세고 (예제 2-A), 놓친 head 를 **짧은 변 16 px** 기준으로 나눈다. FP 는 다른 클래스 정답과 겹치면 "클래스 혼동", 아니면 "배경 · 중복" 으로 센다. 학습에 없던 매장 영상(`store_aisle`)은 모자 · 머리를 무엇으로 보는지 눈으로 확인한다 (예제 2-B).


<<CODE 2-c5 | val 전체 오류 모으기 — 클래스별 TP · FP · FN · 놓친 head 크기 (예제 2-A)>>

<<CODE 2-c6 | store_aisle 에서 v0.2 결과 (예제 2-B)>>

#### 한 번에 정리
- 점수 높은 예측부터 같은 클래스 정답과 IoU ≥ 0.5 → TP, 짝 없음 → FP, 남은 정답 → FN
- FN 은 작은 머리가 많다 → imgsz · scale · 작은 물체 데이터
- FP 는 클래스 혼동 · 배경 · 모자 — 원인별로 고칠 방법이 다르다
- ⚠ 정답 하나에는 예측 하나만 — 중복 예측은 FP

**연관 문제**

### 3교시 · 증강 · 하이퍼파라미터 — 한 번에 하나씩

**키워드**: `증강 (hsv · fliplr · scale · mosaic)`, `lr0 · freeze · epochs`, `optimizer=auto`, `한 번에 하나만 바꾸기`, `노이즈`

**개요**: 학습할 때 Ultralytics 는 사진을 매번 무작위로 조금씩 바꿔 넣는다(**증강**). 사진을 더 모으지 않고도 조명 · 거리 변화를 보여 주지만 부작용이 있다. 학습 방법을 정하는 손잡이(`lr0` · `freeze` · `epochs`)도 있다. 어느 것이 효과인지 알려면 **출발점 · 데이터 · epoch · seed 를 같게 두고 하나만** 바꿔 비교한다.

**한눈에 보기**
증강 · 하이퍼파라미터 — 손잡이는 한 번에 하나만 돌린다
> 증강은 사진과 상자를 함께 무작위로 바꿔 보여 주는 것, 하이퍼파라미터는 학습 방법을 정하는 값 — 둘 다 "하나 바꾸고 비교" 해야 효과를 안다
- **hsv_h · hsv_s · hsv_v** → 색상 · 채도 · 밝기를 흔든다 (조명에 강해짐)
- **fliplr** → 좌우 뒤집기 0.5 / **scale** → ±50% 확대 · 축소 0.5 / **mosaic** → 사진 4장 붙이기 1.0
- **lr0 · freeze · epochs** → 처음 학습률 0.01 · 앞쪽 N 층 얼리기 · 데이터 몇 바퀴 100
- **⚠ 짧은 실험의 작은 차이는 우연일 수 있다** — seed 를 바꾸거나 길게 확인

**핵심 용어**
- **증강(augmentation)**: 학습 사진을 무작위로 조금씩 바꿔 다양한 조건을 보여 주는 것
- **하이퍼파라미터(hyperparameter)**: 학습 방법을 정하는 값 (학습률 · epoch …) — 가중치처럼 학습되는 값이 아님
- **freeze**: 앞쪽 N 층을 학습하지 않게 얼림 (예: `freeze=10` → Backbone)
- **seed**: 난수의 출발값 — 같으면 같은 순서로 섞임 (재현성)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `compare_runs()` | `compare_runs(run_dirs)` | 결과 폴더들의 `results.csv` 에서 best 행을 뽑아 표로 비교 (`tools/compare_runs.py`) |
| `DataFrame.sort_values()` | `df.sort_values("mAP50-95", ascending=False)` | 열 값으로 정렬 — 기본은 작은 순, 큰 순은 `ascending=False` |

**새로 나온 인자**
| 인자 | 기본형 | 용도 |
|---|---|---|
| `hsv_v` | `train(hsv_v=0.4)` | 밝기를 흔드는 폭 — 조명 변화에 강해짐 |
| `scale` | `train(scale=0.5)` | 사진을 ±(값) 만큼 확대 · 축소 — 멀고 가까운 사람 |
| `mosaic` | `train(mosaic=1.0)` | 사진 4장을 한 장으로 붙임 (`close_mosaic=10` 이면 마지막 10 epoch 은 끔) |
| `lr0` | `train(lr0=0.01)` | 처음 학습률 — `optimizer="auto"` 면 무시됨 |
| `freeze` | `train(freeze=10)` | 앞쪽 N 층을 학습하지 않음 |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 빈칸 3 | 같은 출발점 · 같은 seed 로 기준 실험(`e1_base`)과 `scale=0.9` 실험(`e2_scale`) 두 번 학습 |
| 직접 구현 3-1 | `compare_runs` — `results.csv` 의 best 행 모아 mAP50-95 높은 순 표 |

**핵심 내용**

#### 데이터 증강
> 학습 때마다 사진과 라벨 상자를 함께 무작위로 바꿔 넣는다 — 사진을 더 모으지 않고 다양한 조건을 보여 주는 방법
- **hsv** → 색 · 채도 · 밝기 흔들기 → 조명 변화에 강해짐
- **fliplr 0.5 · flipud 0** → 좌우 뒤집기는 절반 확률로, 위아래는 안 함 (사람은 거꾸로 서지 않음)
- **scale 0.5 · mosaic 1.0** → 확대 · 축소 → 멀고 가까운 사람 / 4장 붙이기 → 다양한 배경 · 작은 물체
- ⚠ 부작용 — `hsv_h` 를 크게 하면 노란 안전모가 다른 색이 됨 · `scale` 이 너무 크면 작은 머리가 사라질 만큼 작아짐 · mosaic 은 실제 장면과 달라 마지막 10 epoch 은 끔

#### 하이퍼파라미터 — 학습 방법의 손잡이
> 학습 방법을 정하는 값 — 처음에는 기본값으로 시작해 하나씩 바꾼다
- **lr0 0.01** → 한 번에 가중치를 얼마나 크게 고칠지 (이미 잘 학습된 모델을 고칠 때 ↓)
- **freeze** → 앞쪽 층을 얼려 학습 안 함 — 데이터가 아주 적을 때
- **epochs 100 · patience** → 데이터 전체를 몇 바퀴 / 안 나아지면 멈춤 (Day 2)
- ⚠ `optimizer="auto"` (기본) 이면 `lr0` 가 무시되고 자동 선택 — 직접 정하려면 `optimizer="SGD"` 처럼 함께 지정

#### 한 번에 하나만 바꾸는 실험
> 출발점 · 데이터 · epoch · seed 를 같게 두고 딱 하나만 바꿔 비교 — 아니면 좋아져도 무엇 덕분인지 모른다
- **왜** → 두 가지를 동시에 바꾸면 효과를 나눌 수 없다
- **기록** → `args.yaml` 로 실제로 달랐던 인자를 확인
- **판단** → 차이가 작으면 우연(노이즈) 가능 — seed 를 바꿔 한 번 더, 또는 더 길게
- ⚠ 짧은 실험(몇 epoch)의 작은 차이로 결론 내지 않는다

**기본 사용형태**
```python
EXP_BASE = dict(data=str(DATA_YAML), epochs=5, imgsz=640, batch=16, seed=0)
model = YOLO("yolo26n.pt")                      # 같은 출발점
model.train(**EXP_BASE, scale=0.9, project=str(RUNS), name="e2_scale", exist_ok=True)   # 딱 하나만 바꿈
```

**연결**
- [YE D2·6교시 전이학습: YOLO26n 을 안전모 모델로](#/ye/2/6) — `model.train()` 인자 · `patience` 를 그대로 쓴다
- [YE D3·2교시 오류 분석](#/ye/3/2) — "작은 머리를 놓침" 의 처방이 scale 증강
- [YE D3·5교시 최종 학습과 재현성](#/ye/3/5) — 여기서 더 나았던 쪽을 최종 학습에 가져간다
- [NN D4·7교시 하이퍼파라미터 탐색](#/nn/4/7) — 하나씩 바꾸며 비교하는 같은 원칙

**상세 학습**

#### 이 교시에서 답하는 질문
2교시에서 원인이 보였으니 고쳐 볼 차례다. 그런데 사진을 더 모으기는 어렵다. 같은 사진을 **조금씩 바꿔 여러 번** 보여 주면 어떨까(증강)? 그리고 손잡이를 여러 개 한꺼번에 돌리면 무엇 덕분에 좋아졌는지 알 수 없다 — 이 교시는 증강의 효과 · 부작용과 실험의 원칙을 다룬다.

#### 개념 1 · 증강 — 같은 사진을 조금씩 바꿔 보여 주기
**무엇인가**: 사진을 회전 · 확대 · 밝기 변화 등으로 매번 무작위로 바꿔 넣는 것. 라벨 상자도 함께 바뀐다. **왜 필요한가**: 현장 사진이 적어도 조명 · 거리 변화를 모델이 겪게 해 처음 보는 조건에서도 덜 틀리게 한다.

| 증강 | 기본값 | 하는 일 | 부작용 |
|---|---|---|---|
| 색 (hsv_h · hsv_s · hsv_v) | 0.015 · 0.7 · 0.4 | 색상 · 채도 · 밝기를 흔든다 | `hsv_h` 크면 노란 안전모가 다른 색이 됨 |
| 좌우 뒤집기 (fliplr) | 0.5 | 절반 확률로 거울상 | 위아래(flipud)는 기본 0 |
| 크기 (scale) | 0.5 | ±50% 확대 · 축소 | 크게 하면 작은 머리가 사라짐 |
| mosaic | 1.0 · close_mosaic 10 | 사진 4장을 한 장으로 | 실제 장면과 달라 마지막 10 epoch 은 끔 |

##### 🔎 왜 이렇게 되나
- **비유**: 같은 문제집이라도 문제 순서 · 글자 크기를 바꿔 풀면 답만 외우기 어렵다
- **① 사진과 상자를 함께**: 사진만 바꾸면 정답 상자가 어긋난다
- **② 매번 무작위**: 같은 사진도 epoch 마다 조금씩 달라 외우기 어렵다
- **③ 부작용**: 현실에서 일어나지 않는 변화(거꾸로 선 사람 · 파란 안전모)까지 보여 주면 오히려 헷갈린다
- ⚠ 증강은 "많을수록 좋다" 가 아니다 — 현장에서 실제로 있을 변화만

<<CODE 3-c1 | 같은 출발점 · 같은 seed 로 짧은 실험 2번 — 기준 vs scale (빈칸 3)>>

#### 개념 2 · 하이퍼파라미터 — lr0 · freeze · epochs
`lr0` 는 한 번에 가중치를 얼마나 크게 고칠지(처음 학습률), `freeze` 는 앞쪽 N 층을 얼려 학습하지 않게 하는 값, `epochs` 는 데이터를 몇 바퀴 볼지다. `optimizer` 의 기본 `auto` 는 학습 길이를 보고 자동으로 고르며 그때는 `lr0` 를 무시한다 — `lr0` 를 직접 쓰려면 `optimizer="SGD"` 처럼 함께 지정해야 한다.

#### 개념 3 · 실험 원칙 — 한 번에 하나만
기준 실험(`e1_base`)과 하나만 바꾼 실험(`e2_scale`)을 같은 출발점 · 데이터 · epoch · seed 로 돌려 `results.csv` 를 비교한다. `compare_runs` 는 폴더마다 val mAP50-95 가 가장 높은 행(best)을 뽑아 큰 순으로 정렬한다. 차이가 아주 작으면 우연일 수 있으니 결론은 조심한다.


<<CODE 3-c3 | compare_runs 만들기 — results.csv 의 best 행 · 정렬 (직접 구현 3-1)>>

<<CODE 3-c2 | compare_runs 호출 예 — 기준 vs scale>>

#### 한 번에 정리
- 증강은 사진과 상자를 함께 무작위로 바꾼다 — hsv · fliplr · scale · mosaic, 각각 부작용이 있다
- `lr0` · `freeze` · `epochs` — 처음에는 기본값에서 하나씩
- 출발점 · 데이터 · epoch · seed 를 같게 두고 하나만 바꾼다
- ⚠ `optimizer="auto"` 면 `lr0` 는 무시된다 · 짧은 실험의 작은 차이는 노이즈일 수 있다

**연관 문제**

### 4교시 · Edge 모델 크기 고르기 — n vs s · imgsz

**키워드**: `YOLO26n vs YOLO26s`, `imgsz`, `작은 머리가 사라짐`, `정확도 · 속도 맞바꿈`, `후보 2개`

**개요**: 정확도가 좋은 모델은 보통 무겁다. Edge(Jetson)는 **한 프레임 66.7 ms 이내(15 FPS)** 가 목표라 크기를 마음대로 키울 수 없다. 모델 크기(n vs s)와 입력 크기(imgsz)가 정확도 · 속도를 어떻게 맞바꾸는지 표로 재고, **정확도 우선 · 속도 우선 후보 2개**를 골라 Day 5 Jetson 에서 최종 결정한다.

**한눈에 보기**
크기 고르기 — 정확도와 속도는 맞바꾼다
> imgsz 를 절반(640 → 320)으로 줄이면 계산은 약 1/4 이지만 멀리 있는 머리도 절반 크기가 된다 — 작은 머리부터 사라진다
- **n vs s** → n 2.4 M · 5.5 GFLOPs / s 9.5 M · 20.9 GFLOPs (약 4배 무거움)
- **imgsz 와 머리 크기** → 640 에서 16 px 인 머리: 480 → 12 px · 320 → 8 px
- **후보** → 정확도 우선 = head AP50 최고 / 속도 우선 = head AP50 이 크게(예 0.05) 안 떨어지는 가장 빠른 설정
- **⚠ ms 는 장치마다 크게 다르다** — 같은 장치 안에서만 비교

**핵심 용어**
- **imgsz**: 모델에 넣기 전에 사진을 줄이는 크기 (정사각 기준 한 변)
- **GFLOPs**: 한 장을 계산하는 데 드는 연산량 (클수록 느림)
- **파라미터(Params)**: 모델이 가진 학습되는 숫자의 수 (M = 백만)
- **후보 모델**: 최종 결정 전에 보드에서 재 볼 설정 (정확도 우선 · 속도 우선)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `size_table()` | `size_table(model_path, data, sizes=(320, 480, 640), device="cpu")` | imgsz 별 mAP50 · head AP50 · head Recall · 추론 ms 표 (`tools/size_table.py`) |
| `metrics.speed` | `metrics.speed["inference"]` | 사진 한 장당 단계별 시간 (ms) |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 빈칸 4 | imgsz 320 · 480 · 640 으로 같은 모델 평가 — mAP50 과 추론 ms |
| 직접 구현 4-1 | `size_table` — head 의 위치(`ap_class_index.index(2)`)를 찾아 표 만들기 |

**핵심 내용**

#### n vs s — 모델 크기
> 같은 구조에서 층 · 채널을 키운 것이 s — 더 정확하지만 약 4배 무겁다
- **YOLO26n** → 2.4 M · 5.5 GFLOPs · COCO mAP50-95 40.1 · CPU ONNX 38.9 ms · T4 TensorRT 1.7 ms
- **YOLO26s** → 9.5 M · 20.9 GFLOPs · mAP 47.8 · CPU ONNX 87.2 ms · T4 TensorRT 2.5 ms
- **Edge 기본** → n 에서 시작해 정확도가 모자라면 키운다
- ⚠ 공식 표는 imgsz 640 · NMS-free e2e 기준 — 우리 데이터 · 장치의 숫자는 직접 잰다

#### imgsz 와 작은 물체
> 모델은 사진을 imgsz 로 줄여서 본다 — 줄이면 계산은 (비율)² 로 줄지만 작은 머리는 몇 픽셀밖에 안 남는다
- **식** → 계산량 ∝ imgsz², 머리 크기 = 원래 크기 × imgsz ÷ 640
- **예** → 320: 계산 0.25배 · 16 px 머리 → 8 px / 480: 0.5625배 · 12 px / 640: 1배 · 16 px
- **결과** → head Recall 이 먼저 떨어진다 (v0.2 · CPU: head AP50 0.611 → 0.447)
- ⚠ 계산이 1/4 이어도 실제 시간이 1/4 은 아니다 (v0.2 · CPU: 58.4 ms → 15.6 ms ≈ 1/3.7)

#### 후보 2개 고르기
> 15 FPS 는 한 프레임 66.7 ms (= 1000 ÷ 15) — 정확도 우선 1개 + 속도 우선 1개를 골라 Day 5 Jetson FPS 로 최종 결정
- **정확도 우선** → head AP50 이 가장 높은 설정 (예: 640)
- **속도 우선** → head AP50 이 크게 안 떨어지면서(0.05 이내) 가장 빠른 설정 (예: 480)
- **예** → 표에서 640 head AP50 0.611, 480 0.591 (차이 0.020 ≤ 0.05) → 후보 480 · 640
- ⚠ 오늘의 ms 는 CPU — Jetson 에서는 다시 잰다

**기본 사용형태**
```python
for s in (320, 480, 640):
    m = YOLO(str(V02)).val(data=str(DATA_YAML), imgsz=s, batch=16, plots=False, verbose=False, device="cpu")
    k = list(m.box.ap_class_index).index(2)            # head = 2번 클래스의 위치
    print(s, round(m.box.map50, 3), round(float(m.box.ap50[k]), 3), round(m.speed["inference"], 1))
```

**연결**
- [YE D1·7교시 설정 · 시간 측정 → v0.1 완성](#/ye/1/7) — 15 FPS = 66.7 ms 예산의 출처
- [YE D3·1교시 탐지 지표](#/ye/3/1) — 비교의 기준은 전체 mAP 가 아니라 head 의 AP50 · Recall
- [YE D3·2교시 오류 분석](#/ye/3/2) — "작은 머리를 놓침" 이 여기서 imgsz 로 설명된다
- [NN D5·7교시 모델 비용 계산](#/nn/5/7) — 크기에 따라 계산이 늘어나는 이유

**상세 학습**

#### 이 교시에서 답하는 질문
2 · 3교시에서 "작은 머리를 놓친다" 가 문제임을 알았다. 그렇다면 imgsz 를 키우거나 큰 모델을 쓰면 되지 않을까? 하지만 Jetson 에는 **프레임 시간 예산(66.7 ms)** 이 있다. 이 교시는 정확도와 속도를 맞바꾸는 표를 만들어 후보를 고른다.

#### 개념 1 · 모델 크기 — n 과 s
**무엇인가**: 같은 구조에서 층 · 채널 수를 키운 것이 s 다. 파라미터는 9.5 ÷ 2.4 ≈ 3.96배, 연산량은 20.9 ÷ 5.5 = 3.8배라 "약 4배 무겁다" 고 말한다. 공식 CPU 속도는 87.2 ÷ 38.9 ≈ 2.2배, T4 TensorRT 는 2.5 ÷ 1.7 ≈ 1.5배 — **연산량 비율만큼 시간이 늘지는 않는다.** **왜 필요한가**: 정확도 +7.7 (40.1 → 47.8) 을 얻는 대가를 속도 예산에 비춰 따진다.

| 모델 | 파라미터 | 연산량 | COCO mAP50-95 | CPU ONNX | T4 TensorRT |
|---|---|---|---|---|---|
| YOLO26n | 2.4 M | 5.5 GFLOPs | 40.1 | 38.9 ms | 1.7 ms |
| YOLO26s | 9.5 M | 20.9 GFLOPs | 47.8 | 87.2 ms | 2.5 ms |

##### 🔎 왜 이렇게 되나
- **비유**: 큰 트럭은 더 많이 싣지만 좁은 골목(Edge)에는 못 들어간다
- **① 파라미터 ↑**: 모델이 더 많은 패턴을 담는다 → 정확도 ↑
- **② 연산량 ↑**: 한 장을 보는 데 더 오래 걸린다 → ms ↑
- **③ 장치마다 다름**: GPU 는 병렬이라 연산량 4배여도 시간은 덜 늘어난다
- ⚠ 공식 숫자는 COCO 80 클래스 기준 — 우리 head 의 정확도와는 다르다

#### 개념 2 · imgsz — 작은 머리가 사라지는 이유
모델은 어떤 사진이든 imgsz × imgsz 로 줄여 본다. 한 변이 절반이면 넓이는 1/4, 계산도 약 1/4 이다. 하지만 사진 속 사람도 절반 크기가 된다. 640 에서 짧은 변 16 px 인 머리는 480 에서 12 px, 320 에서 8 px — **8 px 는 거의 안 보인다.**

| imgsz | 계산량 (640 = 1) | 16 px 머리 |
|---|---|---|
| 320 | 0.25 | 8 px — 거의 안 보임 |
| 480 | 0.5625 | 12 px |
| 640 | 1 | 16 px |

![imgsz 를 줄이면 머리가 작아진다](assets/fig/ye/d3-imgsz-head.svg)

<<CODE 4-c1 | imgsz 를 바꿔 같은 모델 평가 — mAP50 · 추론 ms (빈칸 4)>>

#### 개념 3 · 표로 후보 2개 고르기
`size_table` 로 imgsz 별 mAP50 · head AP50 · head Recall · ms 를 한 표로 만든다. 강사 CPU 실행(v0.2):

| imgsz | mAP50 | mAP50-95 | head_AP50 | head_R | ms |
|---|---|---|---|---|---|
| 320 | 0.662 | 0.484 | 0.447 | 0.408 | 15.6 |
| 480 | 0.770 | 0.573 | 0.591 | 0.489 | 32.2 |
| 640 | 0.800 | 0.599 | 0.611 | 0.492 | 58.4 |

정확도 우선 = head AP50 이 가장 높은 640. 속도 우선 = 640 의 head AP50 0.611 에서 0.05 이내 (≥ 0.561) 이면서 가장 빠른 480 (0.591). 320 은 0.447 로 0.164 떨어져 탈락. **후보 [480, 640]** — 최종은 Day 5 에서 Jetson FPS 로 정한다.

<<CODE 4-c3 | size_table 만들기 — imgsz 마다 평가 · head 위치 · 한 줄 기록 (직접 구현 4-1)>>

<<CODE 4-c2 | 강사 실행 표 — v0.2 · CPU>>

#### 한 번에 정리
- YOLO26s 는 n 보다 약 4배 무겁다 — Edge 는 n 에서 시작, 모자라면 키운다
- imgsz 를 절반으로 → 계산 1/4, 하지만 작은 머리도 절반 → head Recall 이 먼저 떨어진다
- 정확도 우선 · 속도 우선 후보 2개를 고르고 최종은 Jetson FPS 로
- ⚠ ms 는 장치마다 다르다 — 같은 장치 안에서만 비교

**연관 문제**

### 5교시 · 최종 학습과 재현성 → v0.3 모델

**키워드**: `fine-tune (v0.2 에서 이어 학습)`, `patience`, `seed`, `train_record.yaml`, `args.yaml`, `v0.2 보다 나을 때만`

**개요**: Day 2 는 COCO 가중치에서 출발했다. 오늘은 이미 안전모를 아는 **v0.2 에서 출발**해 현장 프레임이 섞인 helmet3 로 조금 더 학습한다. 학습이 끝나면 **무엇으로 · 어떻게 만들었는지** (출발점 · 인자 · 라이브러리 버전 · 날짜)를 `train_record.yaml` 에 남겨 누구나 같은 결과를 다시 만들 수 있게 하고, v0.2 보다 나을 때만 `helmet_v0.3.pt` 로 교체한다.

**한눈에 보기**
최종 학습 — 이어서 배우고, 기록하고, 나을 때만 교체
> 출발점이 좋을수록 적은 epoch 로 좋아진다 — v0.2 에서 출발, `patience` 로 알맞을 때 멈추고, 설정 · 버전 · 날짜를 기록
- **설정** → epochs 30(T4) · patience 10 · imgsz 640(4교시 정확도 우선) · seed 0
- **재현성 기록** → 출발점 · 학습 인자 전체 · Ultralytics · torch 버전 · 날짜 · 데이터
- **교체 기준** → `pick_model(..., min_map50=v0.2 의 mAP50)` — 못하면 강사 기준 모델
- **⚠ 전체 숫자 하나만 보지 말고 head 가 좋아졌는지** 를 본다

**핵심 용어**
- **fine-tune(이어 학습)**: 이미 학습된 모델에서 출발해 새 데이터로 조금 더 학습하는 것
- **patience**: val 이 안 나아져도 기다리는 epoch 수 — 넘으면 멈춤
- **재현성(reproducibility)**: 같은 기록으로 같은 결과를 다시 만들 수 있는 성질
- **seed**: 난수의 출발값 — 같은 seed 면 같은 순서로 섞임

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `train_final()` | `train_final(start, args, project, name="helmet_v03", device="cpu")` | 출발점에서 학습하고 `train_record.yaml` 을 남김 (`tools/train_final.py`) |
| `yaml.safe_dump()` | `yaml.safe_dump(record, allow_unicode=True, sort_keys=False)` | 기록 딕셔너리 → YAML 글 |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 빈칸 5 | `FINAL_ARGS` (imgsz · patience) 와 출발점 `START` 정하기 |
| 직접 구현 5-1 | `train_final` — 학습 → 결과 폴더 → 기록 딕셔너리 → `train_record.yaml` 저장 |
| 예제 5-A | `pick_model` 로 `helmet_v0.3.pt` 고르고 v0.2 와 지표 표 비교 |

**핵심 내용**

#### v0.2 에서 이어 학습 (fine-tune)
> 이미 3 클래스를 아는 v0.2 에서 출발해 helmet3 (현장 프레임 포함)로 조금 더 — 출발점이 좋으면 첫 epoch 부터 높다
- **설정** → T4: epochs 30 · CPU 맛보기: epochs 1 / 공통: patience 10 · imgsz 640 · seed 0
- **초반 train loss 가 오름** → warmup 에 학습률이 커지며 이미 배운 가중치가 흔들림 — 그래서 이미 잘 학습된 모델은 학습률을 낮춘다 (3교시)
- **예 (강사 실행, imgsz 640)** → mAP50 0.800 → 0.807 · head AP50 0.611 → 0.644 · head Recall 0.49 → 0.55
- ⚠ mAP50-95 는 0.599 → 0.588 로 조금 낮아졌다 — 전체 숫자 하나가 아니라 제품에 중요한 head 를 본다

#### 재현성 — 같은 결과를 다시 만들 수 있게
> "지난주 그 모델 어떻게 만들었지?" 에 답하려면 무엇으로 · 어떻게 만들었는지 기록해야 한다
- **기록할 것** → 출발점 모델 · 학습 인자 전체 · 라이브러리 버전(Ultralytics 8.4.226 · torch) · 날짜 · 데이터
- **어디에** → `train_record.yaml`(우리가 만듦) + `args.yaml`(Ultralytics 자동)
- **주의** → `yaml.safe_dump` 는 `Path` 같은 객체를 못 저장 — `str(...)` 로 바꿔 넣는다
- ⚠ GPU 연산은 같은 seed 라도 소수 셋째 자리 정도 다를 수 있다 — 그 정도는 정상

#### v0.3 고르기 — v0.2 보다 나을 때만
> Day 2 의 `pick_model` 을 그대로 — 기준(`min_map50`)을 v0.2 의 mAP50 으로 두면 못한 모델은 강사의 기준 v0.3 으로 대체
- **기준** → v0.2 의 mAP50 0.800 (1교시 표)
- **통과** → `best.pt` → `models/helmet_v0.3.pt` 로 복사
- **미달** → 강사의 기준 모델(`helmet_v03_base.pt`)을 대신 사용
- ⚠ 짧은 CPU 학습은 v0.2 보다 못할 수 있다 — 그래서 기준 모델이 있다

**기본 사용형태**
```python
run03 = train_final(START, FINAL_ARGS, RUNS, device=DEVICE)       # 학습 + train_record.yaml
print((run03 / "train_record.yaml").read_text())                  # start · args · ultralytics · torch · date
choice = pick_model(run03, V03, BASE03, min_map50=0.800)          # v0.2 보다 나을 때만 교체
```

**연결**
- [YE D2·6교시 전이학습: YOLO26n 을 안전모 모델로](#/ye/2/6) — 같은 `train()` 모양, 출발점만 COCO → v0.2
- [YE D2·7교시 학습 결과 읽기 → v0.2 완성](#/ye/2/7) — `pick_model` · `best.pt` 를 그대로 재사용
- [YE D3·3교시 증강 · 하이퍼파라미터](#/ye/3/3) — 실험에서 더 나았던 쪽(`scale`)을 가져오는 자리
- [YE D3·4교시 Edge 모델 크기 고르기](#/ye/3/4) — imgsz 640 은 정확도 우선 후보

**상세 학습**

#### 이 교시에서 답하는 질문
1 ~ 4교시에서 약점(작은 head)과 처방 후보를 알았다. 이제 **최종 모델을 만든다.** 처음부터가 아니라 v0.2 에서 이어 학습하고, 학습 결과가 나아졌을 때만 교체하며, 나중에 누구나(내일의 나 포함) 같은 모델을 다시 만들 수 있게 기록을 남긴다.

#### 개념 1 · fine-tune — 이미 아는 것에서 이어서
**무엇인가**: Day 2 는 사람 · 사물을 아는 COCO 모델에서 출발했다. 오늘은 안전모까지 아는 v0.2 에서 출발한다. **왜 필요한가**: 출발점이 좋을수록 적은 epoch 로 좋아지고, 현장 프레임(helmet3)이라는 새 조건을 더 배울 수 있다.

| 설정 | T4 | CPU 맛보기 | 이유 |
|---|---|---|---|
| 출발점 | `models/helmet_v0.2.pt` | 같음 | 이미 3 클래스를 앎 |
| epochs | 30 | 1 | 짧게 이어서 |
| patience | 10 | 10 | 10 epoch 안 나아지면 멈춤 |
| imgsz | 640 | 640 | 4교시 정확도 우선 |
| seed | 0 | 0 | 재현성 |

##### 🔎 왜 이렇게 되나
- **비유**: 이미 한 학기 공부한 학생에게 보충수업을 하는 것 — 처음부터 가르칠 때보다 훨씬 짧게 끝난다
- **① 출발점**: v0.2 가중치가 이미 helmet · head 의 모양을 안다
- **② 초반 loss ↑**: warmup 으로 학습률이 올라가며 가중치가 잠깐 흔들린다
- **③ patience**: 더 안 나아지는데 계속 돌리면 과적합 — 알맞을 때 멈춘다
- ⚠ 전체 mAP 가 올라도 mAP50-95 가 내려갈 수 있다 (0.599 → 0.588) — 제품 지표(head)를 본다

<<CODE 5-c1 | 최종 학습 인자와 출발점 정하기 (빈칸 5)>>

#### 개념 2 · 재현성 기록 — train_record.yaml
기록 딕셔너리는 `start` · `args` · `ultralytics`(버전) · `torch`(버전) · `date` 다섯 칸이다. `yaml.safe_dump` 로 저장하는데 `Path` · 버전 객체는 저장 못 하므로 `str(...)` 로 바꾼다 (빈칸 5 에서 `data` 를 `str` 로, `torch.__version__` 도 `str(...)` 로 하는 이유).


<<CODE 5-c3 | train_final 만들기 — 학습 · 결과 폴더 · 기록 · 저장 (직접 구현 5-1)>>

<<CODE 5-c2 | train_final 호출과 train_record.yaml 모양>>

#### 개념 3 · v0.2 보다 나을 때만 교체
`pick_model` 은 `best.pt` 의 mAP50 이 `min_map50` 이상일 때만 `helmet_v0.3.pt` 로 복사하고, 아니면 강사의 기준 모델을 쓴다. 기준을 v0.2 의 mAP50 (1교시 표의 `all` 행 AP50)으로 두면 "나빠진 모델이 v0.3 이 되는 일" 을 막는다.

<<CODE 5-c4 | helmet_v0.3.pt 고르기와 v0.2 · v0.3 지표 비교 (예제 5-A)>>

#### 한 번에 정리
- v0.2 에서 출발해 helmet3 로 더 학습 (fine-tune) — `patience` 로 알맞을 때 멈춘다
- 재현성: seed · 출발점 · 인자 · 버전 · 날짜를 `train_record.yaml` 에 기록
- v0.2 보다 나을 때만 `helmet_v0.3.pt` — 아니면 기준 모델
- ⚠ `yaml.safe_dump` 는 `Path` 를 못 저장한다 — `str(...)` 로

**연관 문제**

### 6교시 · ONNX 로 내보내고 결과 비교

**키워드**: `ONNX`, `model.export`, `imgsz 고정`, `nms=False`, `(1, 3, 640, 640) → (1, 300, 6)`, `NMS-free val`

**개요**: `.pt` 는 PyTorch 가 있어야만 돈다. **ONNX** 는 모델의 계산 그래프를 표준 형식으로 적은 파일이라 ONNX Runtime · TensorRT · OpenVINO 가 모두 읽는다. Jetson 에서는 이 ONNX 로 TensorRT 엔진을 만든다(Day 4 · 5). `export(format="onnx", imgsz=640, nms=False, simplify=True)` 로 내보내고, 입출력 모양을 확인하고, `.pt` 와 같은 물체를 찾는지 두 방식으로 시험한다.

**한눈에 보기**
ONNX — 어디서든 읽는 표준 모델 파일
> `.pt` (PyTorch 필요) → `.onnx` (표준 계산 그래프, 아무 실행기) → `.engine` (그 GPU 전용 TensorRT) — 배포 단위는 `.onnx`
- **export 인자** → `imgsz=640` 고정 · `nms=False` (NMS-free 헤드) · `simplify=True` (그래프 정리) · opset 기본 18
- **입력** → `images` (1, 3, 640, 640) / **출력** → `output0` (1, 300, 6) = 후보 300개 × `[x1, y1, x2, y2, score, cls]`
- **같은 결과인가** → 프레임 비교(`compare_backends`) + 같은 조건의 val mAP 비교
- **⚠ `nms` 를 안 주면 (1, 7, 8400)** 이 나와 보드에서 NMS 를 따로 해야 한다

**핵심 용어**
- **ONNX**: 모델 계산 그래프의 표준 파일 형식 — 실행기가 달라도 읽을 수 있다
- **ONNX Runtime**: `.onnx` 를 실행하는 라이브러리
- **opset**: ONNX 연산 버전 — 보드의 TensorRT 가 읽을 수 있어야 함
- **NMS-free(one-to-one) 헤드**: 후처리 NMS 없이 곧바로 최종 상자 300개를 내는 YOLO26 의 출력

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `YOLO.export()` | `model.export(format="onnx", imgsz=640, nms=False, simplify=True)` | 모델을 다른 형식 파일로 저장 → 파일 경로 |
| `ort.InferenceSession()` | `ort.InferenceSession(path, providers=["CPUExecutionProvider"])` | ONNX Runtime 으로 `.onnx` 열기 — 입출력 이름 · 모양 확인 |
| `compare_backends()` | `compare_backends(dets_a, dets_b, iou_thr=0.5)` | 두 실행 방식의 탐지 목록을 IoU 로 짝지어 비교 (`tools/backend_check.py`) |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 6-c1 | export 한 줄 — `format · imgsz · nms · simplify` |
| 빈칸 6 | 형식 `"onnx"` · `imgsz` 를 채워 내보내고 `inp.shape` · `out.shape` 출력 |
| 직접 구현 6-1 | `compare_backends` — a 의 상자마다 b 의 같은 클래스 · 안 쓴 것 중 IoU 최대 짝 |
| 예제 6-A | one_by_one 20프레임에서 `.pt` vs ONNX Detector 비교 + NMS-free val mAP |

**핵심 내용**

#### 왜 ONNX 인가
> `.pt` 는 PyTorch 가 있어야 돈다 — ONNX 는 표준 그래프라 실행기를 가리지 않고, TensorRT 엔진의 재료가 된다
- **.pt** → 학습 · 실험 (Colab) / **.onnx** → 배포 단위 (오늘 만듦) / **.engine** → Jetson 전용 (Day 4 · 5)
- **Detector 는 그대로** → `YOLO(경로)` 가 `.onnx` 를 열면 ONNX Runtime 으로 실행 — 코드를 안 고친다
- **그래프 보기** → Netron 에 `.onnx` 를 끌어다 놓는다
- ⚠ 엔진을 Colab 에서 만들어 가져가면 안 열린다 (7교시)

#### export 인자와 입출력
> 입력은 고정 (1, 3, 640, 640), 출력은 NMS-free 후보 (1, 300, 6) — 엔진은 고정 크기가 빠르다
- **imgsz 640** → 입력 크기 고정 / `dynamic=False`(기본) / **simplify True** → 불필요한 계산 정리
- **nms False** → YOLO26 의 NMS-free 헤드로 내보냄 — Day 1 one-to-one 헤드와 같은 모양
- **입력 images** → RGB 3채널, 0 ~ 1 로 나눈 사진 1장 / **출력 output0** → 후보 300개 × 6값
- ⚠ `nms` 를 안 주면(기본 None) one-to-many 의 (1, 7, 8400) — 보드에서 NMS 를 따로 해야 한다

#### 같은 결과인가 — 프레임 비교 + val 비교
> 프레임 비교는 "대부분 같은 물체를 찾는가", 모델 자체가 같은지는 같은 조건의 val mAP 로
- **프레임 비교** → `.pt` 는 비율대로 직사각형(예 640 × 384) 입력, ONNX 는 고정 640 × 640 → 점수가 조금 다르고 conf 근처 상자는 한쪽에만
- **val 비교** → `.pt` 도 `nms=False, rect=False` 로 재서 ONNX 와 맞춘다
- **예 (강사 실행, v0.3)** → 기본 val(one-to-many + NMS) 0.807 → NMS-free 0.771 · `.pt` 0.771 vs ONNX 0.771
- ⚠ 기본 `val()` 숫자와 NMS-free 숫자를 섞어 비교하지 않는다

**기본 사용형태**
```python
onnx_path = YOLO(str(V03)).export(format="onnx", imgsz=640, nms=False, simplify=True)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
print(sess.get_inputs()[0].shape, sess.get_outputs()[0].shape)     # (1, 3, 640, 640) (1, 300, 6)
det_onnx = Detector(onnx_path, conf=0.35, classes=[0, 1, 2])         # 경로만 .onnx
```

**연결**
- [YE D1·3교시 모델의 출력 읽기: 두 개의 헤드](#/ye/1/3) — (1, 300, 6) 의 one-to-one 헤드가 바로 이 출력
- [YE D1·5교시 Detector 모듈 만들기](#/ye/1/5) — 경로만 `.onnx` 로 바꿔도 같은 `Detector` 가 돈다
- [YE D3·1교시 탐지 지표](#/ye/3/1) — `val()` 기본은 NMS 를 쓴다는 주의가 오늘 숫자 차이의 이유
- [OT D1·4교시 ONNX Runtime 실행하기](#/ot/1/4) — 같은 `InferenceSession` 으로 입출력 확인
- [OT D4·4교시 Python 으로 엔진 빌드](#/ot/4/4) — 오늘의 `.onnx` 가 엔진의 재료

**상세 학습**

#### 이 교시에서 답하는 질문
v0.3 모델(`.pt`)은 학습한 환경(Colab)에서만 돈다. Jetson 에서는 **TensorRT 엔진**으로 돌릴 텐데, 그 재료가 ONNX 다. 이 교시는 `.pt` 를 ONNX 로 내보내고, "내보낸 뒤에도 같은 결과인가" 를 시험하는 방법을 다룬다.

#### 개념 1 · 형식 세 가지 — pt · onnx · engine
| 형식 | 만드는 곳 | 실행에 필요한 것 | 어디서 |
|---|---|---|---|
| `.pt` | 학습 (Colab) | PyTorch + Ultralytics | 학습 · 실험 |
| `.onnx` | `model.export(format="onnx")` | ONNX Runtime 등 아무 실행기 | 배포 단위 — 오늘 만든다 |
| `.engine` | TensorRT (보드에서) | 같은 GPU · 같은 TensorRT | Jetson (Day 4 · 5) |

##### 🔎 왜 이렇게 되나
- **비유**: `.pt` 는 한 회사 전용 문서 파일, `.onnx` 는 PDF 처럼 어디서나 열리는 형식
- **① 표준 그래프**: 연산(Conv · 더하기 …)과 연결만 적어 실행기가 달라도 읽는다
- **② 엔진의 재료**: TensorRT 가 이 그래프를 그 GPU 에 맞게 최적화
- **③ 고정 입력**: 크기가 정해져 있으면 엔진이 더 빠르게 최적화된다
- ⚠ 형식을 바꾸면 전처리 · 후처리 경로가 달라질 수 있다 — 그래서 결과 비교가 필요

<<CODE 6-c1 | export 한 줄 — 인자 네 개>>

#### 개념 2 · 내보내고 입출력 확인
`export` 는 만든 파일의 경로를 돌려준다. `ort.InferenceSession` 으로 열어 `get_inputs()[0]` · `get_outputs()[0]` 의 이름 · 모양을 본다: 입력 `images` (1, 3, 640, 640), 출력 `output0` (1, 300, 6). 300 = 후보 상자 수, 6 = `[x1, y1, x2, y2, score, cls]`.


<<CODE 6-c2 | ONNX 로 내보내고 입력 · 출력 모양 확인 (빈칸 6)>>

#### 개념 3 · 같은 결과인가 — compare_backends 와 val
`compare_backends(dets_a, dets_b)` 는 a 의 상자마다 b 의 같은 클래스 · 안 쓴 상자 중 IoU 가 가장 큰 것을 찾아, 기준(0.5) 이상이면 짝으로 센다. 돌려주는 값: `matched`(짝 수) · `only_a` · `only_b` · `mean_iou` · `max_conf_diff`. 예제 6-A 는 one_by_one 영상 20프레임을 두 Detector 로 돌려 비교하고, val 도 같은 조건(NMS-free · 640 × 640)으로 맞춘다.

<<CODE 6-c4 | compare_backends 만들기 — 짝짓기 · 점수 차 (직접 구현 6-1)>>

<<CODE 6-c3 | compare_backends 호출 예>>

<<CODE 6-c5 | .pt vs ONNX — 프레임 20장 비교와 NMS-free val mAP (예제 6-A)>>

#### 한 번에 정리
- ONNX = 표준 교환 형식 → 보드에서 TensorRT 엔진의 재료
- `export(format="onnx", imgsz=640, nms=False, simplify=True)` → 입력 (1, 3, 640, 640) · 출력 (1, 300, 6)
- Detector 는 경로만 `.onnx` — `compare_backends` 와 같은 조건의 val mAP 로 같은 결과인지 시험
- ⚠ `val()` 기본(NMS)과 NMS-free 숫자(0.807 vs 0.771)를 섞어 비교하지 않는다

**연관 문제**

### 7교시 · 엔진은 보드에서 — 배포 패키지 · 모델 카드 → v0.3 완성

**키워드**: `TensorRT 엔진 이식성`, `배포 패키지 deploy/`, `보정 이미지 calib 100장`, `MODEL_CARD.md`, `bench.csv`, `config.yaml v0.3`

**개요**: TensorRT 엔진은 ONNX 를 **그 GPU 에 맞게 최적화한 결과물**이라 만든 장치에 묶인다 — Colab(T4)에서 만든 엔진은 Jetson 에서 안 열린다. 그래서 보드로 가져갈 것은 ONNX 와 그 곁의 자료(클래스 이름 · 보정 이미지 · 테스트 영상 · 모델 카드 · 성능 기록)를 묶은 **배포 패키지**다. 오늘은 이를 만들고 v0.3 을 완성한다.

**한눈에 보기**
배포 패키지 — 엔진이 아니라 "엔진의 재료와 설명서"
> 엔진은 GPU 세대 · TensorRT 버전 · CPU 구조가 같아야 열린다 → 배포 단위는 ONNX, 엔진은 보드에서 직접 만든다
- **deploy/** → `helmet_v0.3.onnx` · `data.yaml` · `calib/` 100장 · `videos/` · `MODEL_CARD.md` · `bench.csv`
- **모델 카드** → 모델 · 데이터 · 지표 · 알려진 한계 · 권장 설정(conf 0.35 · imgsz 640)
- **bench.csv** → 오늘 Colab 행 → Day 4 · 5 에 Jetson 행을 이어서
- **⚠ 보정 이미지는 train 에서 고르게** — 현장과 비슷한 사진이 섞여야 INT8 보정이 정확하다

**핵심 용어**
- **TensorRT 엔진(.engine)**: ONNX 를 특정 GPU 에 맞게 최적화한 실행 파일 — 만든 장치에 묶인다
- **보정 이미지(calibration)**: INT8 엔진을 만들 때 값의 범위를 재는 데 쓰는 사진 (Day 5)
- **모델 카드(model card)**: 모델의 데이터 · 지표 · 한계 · 권장 설정을 적은 설명서
- **bench.csv**: 성능 기록 표 — 날짜 · 장치 · 모델 · 형식 · 시간 · FPS

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `write_model_card()` | `write_model_card(path, info)` | 정보 딕셔너리로 `MODEL_CARD.md` 쓰기 (`tools/model_card.py`) |
| `Random.sample()` | `random.Random(0).sample(train_imgs, 100)` | 목록에서 중복 없이 N 개 뽑기 (seed 고정) |
| `DataFrame.iterrows()` | `for name, r in df.iterrows():` | 표를 (행 이름, 행) 로 한 줄씩 돌기 |
| `shutil.copy()` | `shutil.copy(src, dst)` | 파일 복사 (보정 이미지 · ONNX · 영상) |

**예제 코드가 하는 일**
| 예제 | 하는 일 |
|---|---|
| 빈칸 7 | seed · 개수 · `copy` 를 채워 train 에서 보정 이미지 100장을 `deploy/calib` 로 복사 |
| 직접 구현 7-1 | `write_model_card` — 다섯 절(모델 · 데이터 · 지표 · 알려진 한계 · 권장 설정) |
| 예제 7-A | worker_zone 150프레임을 `.pt` · ONNX 로 돌려 `bench.csv` 의 Colab 행 쓰기 |
| 예제 7-B | `config.yaml` 을 v0.3 으로 바꾸고 배포 패키지 마무리 |

**핵심 내용**

#### TensorRT 엔진은 왜 보드에서 만드나
> 엔진은 "그 GPU 에서 가장 빠른 계산 방법" 을 직접 재 보고 고른 결과라, 만든 장치에 묶인다
- **GPU 세대** → Colab T4 는 Turing(7.5), Jetson Orin Nano 는 Ampere(8.7) — 다르면 안 열림
- **TensorRT 버전** → Colab 설치 버전과 JetPack 6 의 TensorRT 10.x — 달라도 안 열림
- **CPU 구조** → x86-64 와 ARM64 — 실행 환경 자체가 다름
- ⚠ 그래서 배포 단위는 ONNX — Day 4 첫 엔진(FP32), Day 5 FP16 · INT8

#### 배포 패키지 — 보드로 가져갈 것
> ONNX + 클래스 이름 + 보정 이미지 + 테스트 영상 + 설명서 + 성능 기록
- **helmet_v0.3.onnx** → 엔진의 재료 (ONNX Runtime 으로 바로도 실행) / **data.yaml** → 클래스 이름 · 번호
- **calib/ 100장** → INT8 보정용 — train 에서 seed 로 고르게 뽑음 (Quantization · Pruning 과목의 PTQ)
- **videos/** → worker_zone · people_walk — 보드에서 같은 영상으로 결과 비교
- ⚠ 보정 이미지에 현장 사진이 섞여야 보정이 정확하다

#### 모델 카드와 bench.csv
> 모델 카드 = 이 모델을 어디까지 믿어도 되는지 적은 설명서, bench.csv = 장치별 속도의 기록
- **모델 카드 다섯 절** → 모델 · 데이터 · 지표(1교시 표) · 알려진 한계(작은 머리 · 모자 · 현장 프레임에 head 없음) · 권장 설정(conf 0.35 · imgsz 640)
- **bench.csv 열** → date · platform · model · format · imgsz · detect_ms · detect_p95_ms · fps
- **v0.3 설정** → `config.yaml` 의 `model_path` 만 helmet_v0.3.pt 로 (Jetson 에서는 보드에서 만든 엔진으로 Day 4)
- ⚠ 속도 숫자는 장치마다 다르다 — platform 열로 구분한다

**기본 사용형태**
```python
picked = random.Random(0).sample(train_imgs, 100)          # 보정 이미지 100장 (seed 로 고정)
for p in picked:
    shutil.copy(p, CALIB / p.name)
write_model_card(DEPLOY / "MODEL_CARD.md", info)           # 다섯 절의 설명서
BENCH.to_csv(DEPLOY / "bench.csv", index=False)
```

**연결**
- [YE D1·7교시 설정 · 시간 측정 → v0.1 완성](#/ye/1/7) — `StageTimer` 로 bench.csv 의 시간을 잰다 · warm-up 이유
- [YE D2·4교시 현장 영상에서 학습 프레임 고르기](#/ye/2/4) — 모델 카드의 "현장 프레임에 head 없음" 한계의 출처
- [YE D3·6교시 ONNX 로 내보내고 결과 비교](#/ye/3/6) — 오늘 패키지에 넣는 ONNX
- [OT D4·4교시 Python 으로 엔진 빌드](#/ot/4/4) — 이 ONNX 로 엔진을 빌드하는 방법
- [QP D2·4교시 Static 양자화: CalibrationDataReader](#/qp/2/4) — 보정 이미지가 INT8 정확도를 좌우

**상세 학습**

#### 이 교시에서 답하는 질문
6교시에서 ONNX 를 만들었다. 그럼 **엔진도 Colab 에서 만들어 가져가면 되지 않나?** 안 된다. 이 교시는 그 이유를 알고, 보드에서 이어서 일하는 데 필요한 것을 한 폴더(`deploy/`)로 묶고, 나중에 이 모델을 쓰는 사람이 어디까지 믿을지 알 수 있게 모델 카드를 쓴다.

#### 개념 1 · 엔진 이식성
**무엇인가**: TensorRT 는 ONNX 의 각 층을 그 GPU 에서 직접 재 보고 가장 빠른 계산 방법을 골라 엔진 파일에 굳힌다. **왜 문제인가**: 다른 GPU 세대 · 다른 TensorRT 버전 · 다른 CPU 구조에서는 그 선택이 맞지 않아 파일이 열리지 않는다.

| 묶이는 것 | Colab (T4) | Jetson Orin Nano |
|---|---|---|
| GPU 세대 (compute capability) | Turing · 7.5 | Ampere · 8.7 |
| TensorRT 버전 | Colab 설치 버전 | JetPack 6 의 TensorRT 10.x |
| CPU 구조 | x86-64 | ARM64 |

##### 🔎 왜 이렇게 되나
- **비유**: 내 몸에 맞춰 지은 맞춤 양복 — 다른 사람에게는 맞지 않는다. 옷감(ONNX)을 가져가 현장에서 다시 짓는다
- **① 측정해서 고름**: 같은 층도 GPU 마다 가장 빠른 방법이 다르다
- **② 결과를 파일에 굳힘**: 엔진은 그 선택의 기록
- **③ 그래서**: 가져갈 것은 옷감(ONNX), 옷(엔진)은 보드에서
- ⚠ "엔진이 안 열린다" 의 첫 의심은 GPU · TensorRT 버전 불일치

#### 개념 2 · 배포 패키지 만들기
`deploy/` 에 ONNX · `data.yaml` · `calib/` · `videos/` · 모델 카드 · bench.csv 를 모은다. 보정 이미지는 train 묶음에서 **seed 를 정해** 100장을 뽑아 복사한다 — seed 가 같으면 언제 다시 만들어도 같은 100장이다.


<<CODE 7-c1 | 보정 이미지 100장을 train 에서 뽑아 복사 (빈칸 7)>>

#### 개념 3 · 모델 카드 — 모델의 설명서
모델 카드는 다섯 절이다. 지표는 1교시의 `val_table` 결과를 마크다운 표로 옮기고, 알려진 한계는 2교시 오류 분석의 결과(작은 머리를 놓침 · 모자를 helmet 으로 볼 수 있음 · 현장 프레임에 head 가 없음)를 적는다. 권장 설정은 conf 0.35 · imgsz 640.

| 절 | 적을 내용 |
|---|---|
| 모델 | 이름 · 버전 · 출발점 · 입력 크기 · 파일 |
| 데이터 | 무엇으로 학습했나 (construction-ppe 리매핑 + 현장 프레임) · 클래스 |
| 지표 | 클래스별 P · R · AP50 · AP50-95 (1교시 표) |
| 알려진 한계 | 작은 머리 · 모자 오인 · 현장 프레임에 head 없음 |
| 권장 설정 | conf 0.35 · imgsz 640 |

<<CODE 7-c3 | write_model_card 만들기 — 다섯 절 (직접 구현 7-1)>>

<<CODE 7-c2 | write_model_card 호출 예 — info 딕셔너리>>

#### 개념 4 · v0.3 통합 — bench.csv · config.yaml
Day 1 의 `StageTimer` 로 worker_zone 150프레임을 `.pt` · ONNX 로 돌려 `bench.csv` 에 한 행씩 쓴다 (첫 프레임은 warm-up 으로 제외). `config.yaml` 은 `model_path` 만 helmet_v0.3.pt 로 바꾸면 Day 1 의 `Detector(**cfg["detector"])` 가 그대로 읽는다.

<<CODE 7-c4 | bench.csv 의 Colab 행 쓰기 — .pt vs ONNX (예제 7-A)>>

<<CODE 7-c5 | config.yaml v0.3 · 배포 패키지 마무리 (예제 7-B)>>

#### 한 번에 정리
- TensorRT 엔진은 GPU 세대 · TensorRT 버전 · CPU 구조에 묶인다 → 배포 단위는 ONNX, 엔진은 보드에서
- `deploy/` = ONNX · data.yaml · 보정 이미지 100장 · 테스트 영상 · `MODEL_CARD.md` · `bench.csv`
- 모델 카드 = 데이터 · 지표 · 알려진 한계 · 권장 설정 — 어디까지 믿어도 되는지
- ⚠ 보정 이미지는 train 에서 seed 를 고정해 뽑는다 — 그래야 다시 만들어도 같다

**연관 문제**

### 8교시 · 복습

**키워드**: `v0.3 점검 셀`, `직접 구현 정답 열람 횟수`, `저장소 zip · 배포 zip`, `Day 4 예고 (Jetson)`

**개요**: 새 내용은 없다. 24문항 복습 워크시트 → 틀린 문제의 교시를 애니메이션으로 다시 보기 → **v0.3 점검 셀**(7개 항목 ✅/❌) 실행 → 저장소 zip · 배포 패키지 zip 을 Drive 에 저장한다. 내일(Day 4)부터는 Jetson Orin Nano Super 에서 터미널(PuTTY) + vi + python3 로 수업하며, 오늘의 기준 v0.3 에서 출발한다.

**핵심 내용**

#### Day 3 한눈에
> 지표 읽기 → 오류 분석 → 증강 · 실험 → 크기 고르기 → 최종 학습 → ONNX → 배포 패키지 · 모델 카드 → v0.3
- **1 ~ 2** → head Recall 이 1순위 (v0.2: 0.492) · `match_errors` 로 TP · FP · FN
- **3 ~ 4** → 한 번에 하나만 바꾸기 · imgsz 와 작은 머리 · 후보 [480, 640]
- **5** → v0.2 에서 이어 학습 · `train_record.yaml` · 나을 때만 `helmet_v0.3.pt`
- **6 ~ 7** → `export(format="onnx", nms=False)` · (1, 300, 6) · `deploy/` + 모델 카드 + `bench.csv`
- ⚠ Day 4 예고 — v0.4: 보드에서 TensorRT 엔진을 만들어 파이썬으로 직접 돌린다

**기본 사용형태**
```python
checks = []
def _chk(name, fn):
    try: checks.append((name, bool(fn())))
    except Exception: checks.append((name, False))
_chk("models/helmet_v0.3.onnx · tools/backend_check.py (6교시)", lambda: ONNX03.exists() and (TOOLS / "backend_check.py").exists())
```

**연결**
- [YE D2·8교시 복습](#/ye/2/8) — 같은 구조의 v0.2 점검 셀
- [YE D3·7교시 엔진은 보드에서](#/ye/3/7) — 점검 셀의 마지막 항목 `deploy/`

**상세 학습**

#### 이 교시에서 답하는 질문
오늘 만든 것이 모두 제자리에 있는지 어떻게 확인할까? 점검 셀이 일곱 개 항목(교시마다 하나)을 ✅ / ❌ 로 보여 주고, ❌ 가 나오면 그 교시로 돌아가 고친다.

#### 개념 1 · v0.3 점검 셀
점검 셀은 교시별 산출물을 확인한다: 1교시 `tools/metrics_table.py` · `docs/metrics_v0.2.csv`, 2교시 `tools/error_gallery.py`, 3교시 `tools/compare_runs.py` · 실험 2개, 4교시 `docs/size_table_v0.2.csv`, 5교시 `helmet_v0.3.pt` · `train_record.yaml`, 6교시 ONNX · `backend_check.py`, 7교시 `deploy/` 전체(보정 이미지 정확히 100장). 마지막에 직접 구현 정답을 몇 번 열어 봤는지 보여 주고, 저장소 zip · 배포 zip 을 만든다.

<<CODE 8-c1 | v0.3 점검 셀 — 항목 7개 ✅ / ❌ 와 zip 저장>>

#### 한 번에 정리
- 점검 셀 = 교시마다 산출물이 있는지 확인 — ❌ 면 그 교시로
- 저장소 zip · 배포 zip 은 Drive 에 보관 (내일 Jetson 은 강사의 기준 v0.3 으로 시작)
- ⚠ 7교시의 `deploy/calib` 은 정확히 100장이어야 ✅

**연관 문제**
