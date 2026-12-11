## Day 6 — 같은 사람을 이어 보고 규칙으로 판단하기: SafetyCam Edge v0.6

### 1교시 · 추적이란 — IoU 로 프레임 사이를 잇기

**키워드**: `추적 (tracking · ID)`, `IoU`, `IoU 행렬`, `탐욕 매칭 (greedy matching)`, `새 ID · 사라진 트랙`

**개요**: 탐지(Detector)는 프레임을 한 장씩 따로 봐서 "같은 사람" 을 모른다. 경보 한 번 · 지속 시간 · 구역 체류는 모두 ID 가 필요하다. 이웃 프레임(10 FPS 면 0.1초 차이)의 같은 사람은 거의 같은 자리라 **IoU 가 큰 상자끼리 같은 사람** 으로 잇고, 이것이 추적이다.

**한눈에 보기**
추적 = IoU 가 큰 짝부터 잇기
> IoU = 겹친 넓이 ÷ (두 넓이의 합 − 겹친 넓이) — 이웃 프레임의 같은 사람은 IoU 가 1 에 가깝다
- **IoU 행렬** → 앞 프레임 트랙(행) × 이번 탐지(열) 의 IoU 표
- **탐욕 매칭** → 큰 칸부터, 기준 미만이면 멈춤, 쓴 행 · 열은 건너뜀
- **남은 것** → 짝 없는 탐지 = 새 ID · 짝 없는 트랙 = 사라짐
- **⚠ 가장 단순한 추적기는 한 사람에게 ID 10개** (one_by_one) → 2교시

**핵심 용어**
- **추적(tracking)**: 이웃 프레임의 상자를 이어 같은 사람에게 같은 번호(ID) 를 붙이는 일 — 탐지 뒤에 붙는 단계
- **IoU(Intersection over Union)**: 두 상자의 겹침 정도 (0 = 안 겹침 · 1 = 똑같음)
- **탐욕 매칭(greedy matching)**: 전체 최적을 찾지 않고 가장 큰 짝부터 하나씩 확정하는 방법
- **트랙(track)**: 한 사람을 이어 온 상자들의 기록 (ID · 현재 상자)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `iou_matrix()` | `iou_matrix(a, b)` | 상자 N 개 × M 개 → (N, M) IoU 행렬 |
| `greedy_match()` | `greedy_match(iou, thr)` | IoU 큰 짝부터 잇기 → (짝 목록, 남은 행, 남은 열) |

**핵심 내용**

#### IoU — 이웃 프레임에서 같은 사람 찾기
> 겹친 사각형 = (왼쪽 위는 큰 쪽, 오른쪽 아래는 작은 쪽), 너비 · 높이가 음수면 0
- **식** → x1 = max(a.x1, b.x1), x2 = min(a.x2, b.x2) → 겹친 넓이 ÷ 합집합
- **예** → one_by_one 100 → 101번째 프레임 사람 상자 (378, 8, 518, 394) 둘 → IoU 0.995
- ⚠ 빠르게 움직임 · 낮은 FPS · 프레임 건너뜀(drop) 이면 IoU 가 작아진다 → 2교시

#### 탐욕 매칭
> IoU 행렬의 큰 칸부터 하나씩 짝으로 확정 — 기준(`thr`) 미만이면 그 뒤는 더 작으니 멈춘다
- **순서** → `np.argsort(-iou, axis=None)` 로 큰 칸부터 → 기준 미만 `break` → 행 · 열이 이미 쓰였으면 `continue` → 아니면 짝
- **예** → `[[0.9, 0.1], [0.3, 0.6]]` 에서 thr 0.2 → 짝 (0,0)·(1,1) / thr 0.7 → 짝 (0,0), 남은 행 [1] · 열 [1]
- **남은 것** → 짝 없는 탐지 = 새 ID, 짝 없는 트랙 = 사라짐 (1교시는 바로 삭제)
- ⚠ 사람이 0명인 프레임 — `np.asarray(a).reshape(-1, 4)` 로 받아야 빈 목록도 (0, 4) 가 된다

**기본 사용형태**
```python
iou = iou_matrix(track_boxes, det_boxes)          # (N, M)
matches, left_tracks, left_dets = greedy_match(iou, 0.2)
```

**연결**
- [YE D1·4교시 결과 다루기와 conf](#/ye/1/4) — `Detection.foot` · IoU 를 Day 1 에서 만들어 둠
- [YE D6·2교시 ByteTrack](#/ye/6/2) — 단순 추적기의 ID 10개 문제를 고친다

**연관 문제**

### 2교시 · ByteTrack — 낮은 점수 · 잠깐 사라짐 견디기

**키워드**: `ByteTrack`, `2단계 매칭 (high · low)`, `buffer`, `속도 예측`, `min_hits`, `dup_iou`

**개요**: 1교시의 단순 추적기는 점수가 잠깐 낮아지거나(뒤돌아섬) 한두 장 안 보이면 트랙을 지워 새 ID 를 만든다. ByteTrack 은 **낮은 점수 상자도 기존 트랙을 잇는 데만 쓰고**, 못 맞춘 트랙은 `buffer` 프레임 기다린다. SafetyCam 은 이를 numpy 로 직접 만든다(`Tracker`).

**한눈에 보기**
ByteTrack 방식 한 프레임 — ① 예측 → ② 높은 점수 ↔ 모든 트랙 → ③ 낮은 점수 ↔ 남은 트랙 → ④ 정리
> 낮은 점수 상자로는 **새 ID 를 만들지 않는다** — 원래 있던 사람이 잠깐 흐려진 경우(기존 트랙과 겹칠 때)만 믿는다
- **high 0.35 · low 0.10** → 1단계 · 새 트랙 기준 / 2단계 하한
- **iou_thr 0.2** → 이보다 작은 짝은 잇지 않음
- **buffer 30** → 못 맞춘 트랙을 지우기 전 기다리는 **프레임 수** (10 FPS 에서 3초)
- **min_hits 2** → 두 번 이상 맞춘 트랙만 내보냄 (한 장짜리 헛탐지 거름)
- **dup_iou 0.5** → 이미 이어진 트랙과 이만큼 겹치는 남은 상자는 중복 → 새 ID 안 줌

**핵심 용어**
- **ByteTrack**: 점수가 낮은 상자도 버리지 않고 기존 트랙과 이어 보는 추적 방법 (2022)
- **buffer**: 매칭 실패한 트랙을 지우기 전에 기다리는 프레임 수
- **lost**: 트랙이 연속으로 매칭 못 한 프레임 수 (buffer 를 넘으면 삭제)
- **예측(predicted)**: 트랙마다 프레임당 중심 이동(vx, vy) 을 기억해 못 맞춘 프레임 수만큼 밀어 둔 위치

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `Tracker()` | `Tracker(high=0.35, low=0.10, iou_thr=0.2, buffer=30, min_hits=2, dup_iou=0.5, cls=0)` | ByteTrack 방식 추적기 만들기 |
| `Tracker.update()` | `tr.update(dets)` | 한 프레임의 탐지를 넣고 확정된 트랙 목록 받기 |

**핵심 내용**

#### 두 가지 끊김 원인과 ByteTrack 의 답
> 점수 낮아짐 → 낮은 점수 상자도 잇는 데 사용 / 잠깐 안 보임 → buffer 만큼 기다림 + 속도로 위치 예측
- **1단계** → 점수 ≥ high 탐지 ↔ 모든 트랙 (예측 위치 기준)
- **2단계** → low ≤ 점수 < high 탐지 ↔ 1단계에서 남은 트랙만
- **남은 것 처리** → 남은 높은 점수 탐지 = 새 ID · 남은 트랙 lost + 1 (buffer 초과 시 삭제)
- **예** → one_by_one 단순 추적기 ID 10개 → Tracker 로 1개 · people_walk 기본 6개
- ⚠ `detector.conf` 를 0.35 로 두면 낮은 점수 상자가 아예 안 들어와 1단계만 돈다 → v0.6 설정은 0.10 (7교시)

#### 설정을 바꿔 보면 (people_walk, 같은 탐지)
> 설정 하나를 바꾸면 ID 수 · 보인 트랙 × 프레임이 달라진다 — 어느 설정이 무엇을 막는지 보는 표
| 설정 | ID 수 | 읽는 법 |
|---|---|---|
| 기본 | 6 | 기준 |
| 1단계만 (low = 0.35) | 7 | 트랙이 끊겨 보인 프레임 180 → 145 |
| 기다리지 않음 (buffer = 0) | 13 | 한 장만 놓쳐도 새 ID |
| 중복 거르기 없음 (dup_iou = 1.01) | 10 | 한 사람에게 상자 둘 → ID 둘 |
| 바로 확정 (min_hits = 1) | 6 | 이 영상에선 차이 작음 |
- ⚠ buffer 는 프레임 수 — FPS 가 달라지면 시간이 바뀐다 (30 프레임 = 10 FPS 3초 · 30 FPS 1초)

#### 낮은 FPS 는 이웃 IoU 를 줄인다
> 프레임을 건너뛰어 넣으면(= Day 4 의 drop) 이웃 상자가 덜 겹쳐 짝짓기가 위태로워진다
- **예** → 8장마다 넣기(1.25 FPS) 이웃 IoU 평균 0.776 → 0.274, 최소 0.031
- **그래서** → Day 5 프로파일은 balanced 이상(≥ 15 FPS) 을 요구
- ⚠ ID 수만 보지 말고 IoU 여유를 함께 본다 (이 영상은 사람이 적어 ID 수는 안 늘었음)

**기본 사용형태**
```python
tr = Tracker()                          # high 0.35 · low 0.10 · buffer 30 · min_hits 2
for i in range(n_frames):
    visible = tr.update(dets_at(video, i))   # 확정된 트랙 (ID · 상자 · foot)
```

**연결**
- [YE D6·1교시 추적이란](#/ye/6/1) — 이 교시가 고치는 단순 추적기
- [YE D6·5교시 지속 시간 규칙](#/ye/6/5) — 규칙의 상태를 트랙 ID 마다 따로 기억

**연관 문제**

### 3교시 · 사람 ↔ 안전모 · 머리 짝짓기

**키워드**: `짝짓기 (association)`, `머리 자리`, `중심점 검사`, `helmet · head · unknown`, `assign_ppe`

**개요**: 모델은 person · helmet · head 상자를 따로 낸다 — "이 helmet 이 저 사람 것" 이라고 알려 주지 않는다. 트랙(사람)마다 **상자 위쪽의 머리 자리** 안에 중심이 든 helmet · head 를 찾아 붙이면, 사람마다 착용 상태를 얻는다.

**한눈에 보기**
머리 자리 = 사람 상자의 위쪽
> x: x1 ~ x2, y: (y1 − 0.10h) ~ (y1 + 0.35h) — 부품 상자의 **중심** 이 이 자리 안이면 그 사람의 것 (여럿이면 점수 최고)
- **helmet** → 정상(착용)
- **head** → 미착용 의심 → 5교시 지속 시간 규칙으로 판단
- **unknown** → 판단 안 함 — 안 보이는 것은 미착용의 증거가 아니다
- **⚠ 모델이 모자를 helmet 으로 착각하면 짝짓기로 못 고친다** — 데이터 보강이 답

**핵심 용어**
- **짝짓기(association)**: 따로 나온 상자(사람 · 부품)를 "누구의 것" 으로 묶는 일
- **머리 자리(head region)**: 사람 상자 위쪽, 부품 중심을 받아들이는 사각형 (`top` 0.10 · `bottom` 0.35)
- **unknown**: 머리 자리에 부품이 없음 (가림 · 너무 작음 · 뒤돌아섬)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `head_region()` | `head_region(box, top=0.10, bottom=0.35)` | 사람 상자 → 머리 자리 사각형 |
| `assign_ppe()` | `assign_ppe(tracks, dets, part_conf=0.35, top=0.10, bottom=0.35)` | 트랙마다 {ID: helmet · head · unknown} |

**핵심 내용**

#### 머리 자리와 중심점 검사
> 부품 상자 전체가 들어올 필요 없이 **중심 한 점** 만 본다 — 안전모가 상자 위로 삐져나와도, 고개를 숙여도 잘 맞는다
- **top** → 위로 0.10h 여유 (상자 위로 삐져나온 안전모)
- **bottom** → 아래로 0.35h (고개 숙인 머리까지)
- **예** → 키 h = 100 px 사람 y1 = 50 → 머리 자리 y 는 40 ~ 85
- ⚠ 넓게 잡으면 겹친 사람의 뒤 사람 머리를 가져오고, 좁게 잡으면 고개 숙인 머리를 놓친다

#### 착용 상태 세 가지
> helmet = 정상 · head = 미착용 의심 · unknown = 판단 보류 — Day 1 원칙: 증거(head) 가 있을 때만 경보 쪽으로
- **예** → store_aisle: ID 2 는 head 80 · unknown 20 프레임 (bottom 0.35) — 사이사이 unknown 이 섞여 **깜빡임** → 5교시
- **예** → bottom 0.20 이면 ID 2 의 head 가 80 → 73 으로 줄고 unknown 이 20 → 27 로 늚
- ⚠ ID 1 (챙 넓은 모자 쓴 남자) 이 대부분 helmet — 모델의 착각, 짝짓기가 아니라 데이터 문제 (Day 3 오류 분석과 같은 종류)

**기본 사용형태**
```python
states = assign_ppe(tracks, dets)       # {트랙 ID: "helmet" | "head" | "unknown"}
```

**연결**
- [YE D2·1교시 클래스와 라벨링 기준](#/ye/2/1) — head = 드러난 맨머리로 정한 이유
- [YE D6·5교시 지속 시간 규칙](#/ye/6/5) — 프레임마다 깜빡이는 head 를 거른다

**연관 문제**

### 4교시 · 위험 구역 — 발 위치로 침입 판정

**키워드**: `구역 = 바닥 위 다각형`, `비율 좌표 (0 ~ 1)`, `발 (foot)`, `cv2.pointPolygonTest`, `Zone`

**개요**: 들어가면 안 되는 바닥(지게차 통로 · 적재 구역)을 화면 위 다각형으로 정한다. 좌표는 **0 ~ 1 비율** 로 config 에 적어 해상도가 달라도 같은 카메라면 그대로 쓰고, 침입 판정은 상자 중심이 아니라 **바닥에 닿은 발(상자 아래쪽 가운데)** 으로 한다.

**한눈에 보기**
구역 침입 = 발이 다각형 안
> foot = ((x1 + x2) / 2, y2) 가 `cv2.pointPolygonTest(poly, foot, False) >= 0` 이면 구역 안 (선 위도 안)
- **비율 좌표** → `(0.55, 0.60)` × (너비, 높이) = 픽셀 — 768 × 432 와 1280 × 720 에 같은 `points`
- **왜 발** → 비스듬한 카메라에서 중심(허리)은 바닥보다 위에 찍힘
- **예** → worker_zone: 중심으로 판정하면 침입 0 프레임 · 발이면 ID 1 이 28 프레임
- **⚠ 사람이 화면 아래에서 잘리면 foot 이 실제보다 위** → 구역을 화면 아래 끝에 붙여 그리지 않는다

**핵심 용어**
- **구역(zone)**: 이름 + 비율 좌표 다각형 (config 의 `zones:`)
- **foot**: 상자 아래쪽 가운데 — 사람이 바닥에 닿은 점
- **pointPolygonTest**: 점이 다각형 안 · 위 · 밖인지 돌려주는 OpenCV 함수

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `cv2.pointPolygonTest()` | `cv2.pointPolygonTest(poly, (x, y), False)` | 안 = +1 · 선 = 0 · 밖 = −1 (True 면 변까지 거리) |
| `Zone()` | `Zone(name, points, width, height)` | 비율 좌표 → 픽셀 다각형, `contains(pt)` 로 판정 |
| `load_zones()` | `load_zones(cfg_zones, width, height)` | config 의 구역 목록 → Zone 목록 |

**핵심 내용**

#### 비율 좌표 구역
> 구역을 0 ~ 1 비율로 적으면 해상도가 바뀌어도 카메라가 같으면 다시 찍지 않아도 된다
- **config** → `{name: loading, points: [[0.55, 0.60], [0.80, 0.55], [0.99, 0.68], [0.99, 0.88], [0.70, 0.82]]}`
- **픽셀로** → `(x × width, y × height)` — worker_zone (768 × 432) · worker_cam (1280 × 720) 은 같은 카메라 · 같은 바닥
- **확인** → `tools/zone_preview.py` 로 프레임 위에 그려 점 순서 · 위치를 눈으로 본다
- ⚠ 점은 둘레를 따라 차례로 — 순서가 꼬이면 나비 모양 다각형

#### 발 위치 판정
> 구역은 바닥에 그렸으니 사람도 바닥에 닿은 점(발)으로 판단한다
- **foot** → Day 1 `Detection.foot` · 2교시 `Track.foot`
- **판정** → `cv2.pointPolygonTest(poly, foot, False) >= 0`
- ⚠ `poly` 는 `np.float32`(또는 int32) 배열 (점 수, 2)

**기본 사용형태**
```python
zones = load_zones(cfg["zones"], width, height)
inside = [t.id for t in tracks if zones[0].contains(t.foot)]
```

**연결**
- [YE D1·4교시 결과 다루기와 conf](#/ye/1/4) — `Detection.foot` 을 만든 이유가 이 교시
- [YE D6·5교시 지속 시간 규칙](#/ye/6/5) — 구역 침입도 on_sec 0.5 규칙으로 거른다

**연관 문제**

### 5교시 · 지속 시간 규칙 — 깜빡임을 거른다

**키워드**: `on_sec (켜짐 지연)`, `off_sec (꺼짐 지연)`, `히스테리시스`, `초 단위 기준`, `DurationRule`

**개요**: 프레임마다 판정하면 head 가 깜빡여 경보가 수십 번 울린다. **조건이 `on_sec` 이상 이어져야 시작, `off_sec` 이상 사라져야 끝** 으로 정하고, 트랙 ID 마다 따로 기억한다. 기준은 프레임 수가 아니라 **초** 로 잡는다.

**한눈에 보기**
지속 시간 규칙 = 들어갈 때와 나올 때 기준을 다르게
> 시작 = 조건이 on_sec 이상 이어짐 · 끝 = 조건이 off_sec 이상 사라짐 — 온도 조절기(22 도 켜고 24 도 끄기) 와 같은 히스테리시스
- **on_sec** → 한두 장짜리 헛탐지 · 스침을 거른다
- **off_sec** → 잠깐 고개 돌림으로 한 사건이 둘로 쪼개지는 것을 막는다
- **예** → hallway_walk(26초): 프레임마다 시작 25번 → (on 1.0 · off 1.0) 2번 (ID 4 · ID 7)
- **⚠ 대가 = 늦게 알게 됨** — 사건 시작 시각은 처음 참이 된 시각(`since`) 으로 기록해 기록에는 늦음이 남지 않는다

**핵심 용어**
- **히스테리시스(hysteresis)**: 켤 때와 끌 때의 기준을 다르게 두어 떨림을 막는 방식
- **since**: 조건이 처음 참이 된 시각 — 사건의 시작 시각으로 기록
- **사건(event)**: 규칙이 내는 start · end 한 쌍

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `DurationRule()` | `DurationRule(name, on_sec=1.0, off_sec=1.0)` | 트랙 ID 마다 상태를 기억하는 규칙 |
| `DurationRule.update()` | `rule.update(t, active_keys)` | 시각 t 에 조건이 참인 ID 집합을 넣고 start · end 사건 받기 |
| `DurationRule.close()` | `rule.close(t)` | 영상이 끝날 때 진행 중인 사건 닫기 |

**핵심 내용**

#### on_sec · off_sec
> 시작은 천천히(on_sec), 끝도 천천히(off_sec) — 깜빡임이 사건 하나로 합쳐진다
| 설정 (on, off) | 결과 (hallway_walk) |
|---|---|
| (0, 0) 프레임마다 | 시작 25번 — 대부분 0.1 ~ 0.4초 조각 |
| (1.0, 1.0) 기본 | 2번 |
| (2.0, 2.0) | 1번 — ID 7 (3초 head) 도 놓침 |
| (1.0, 0) | 3번 — ID 7 의 사건이 둘로 쪼개짐 |
- ⚠ 너무 길면 진짜 위험도 놓친다 — 값은 현장 규정이 정한다 (구역은 7교시에서 on_sec 0.5)

#### 프레임 수가 아니라 초
> 10 프레임 기준은 10 FPS 에서 1.0초지만 30 FPS 에서 0.33초 — 초로 정하면 FPS · drop 에 상관없다
- **시각** → `t = 프레임 번호 ÷ FPS` (Day 4 realtime 은 건너뛴 프레임도 번호에 반영)
- **트랙마다** → 규칙의 상태(언제부터 참이었나 · 지금 켜졌나) 는 ID 별 딕셔너리 → 2교시 추적이 있어야 가능
- ⚠ 추적 ID 가 바뀌면 규칙이 새로 시작된다

**기본 사용형태**
```python
rule = DurationRule("no_helmet", on_sec=1.0, off_sec=1.0)
events = rule.update(t, {id for id, s in states.items() if s == "head"})
```

**연결**
- [YE D6·3교시 사람 ↔ 안전모 짝짓기](#/ye/6/3) — 깜빡이는 head 상태를 이 규칙이 거른다
- [YE D6·6교시 경보 · 이벤트 기록](#/ye/6/6) — 사건을 CSV · 경보로

**연관 문제**

### 6교시 · 경보 · 이벤트 기록 — CSV · 스냅샷 · 쿨다운 · 40핀 LED · 부저

**키워드**: `events.csv (start · end 두 줄)`, `스냅샷`, `쿨다운`, `기록 ≠ 경보`, `GPIO 7번 핀 (PQ.06)`, `L293D`

**개요**: 규칙이 낸 사건을 **CSV 두 줄(start · end)** 로 덧붙여 기록하고, 시작 순간의 화면을 **스냅샷** 으로 남긴다. 기록은 모든 사건, **경보는 알릴 것만** — 같은 규칙은 쿨다운(10초) 안에 다시 울리지 않는다. 현장 경보는 40핀 7번 핀 → L293D → LED · 능동 부저.

**한눈에 보기**
기록(EventLog) vs 경보(Alarm)
> 기록 = 모든 사건을 파일로 / 경보 = 지금 사람을 부를 것만 — 경보가 너무 많으면 경보 피로(무시하게 됨)
- **CSV 열** → `time_s · kind · rule · track_id · duration_s · snapshot` (duration 은 end 줄, snapshot 은 start 줄)
- **쿨다운** → `cooldown_sec` 10초 · worker_cam: 시작 사건 2개 → 경보 1번 (두 번째는 기록만)
- **스냅샷** → 영상 전체 대신 증거 한 장 (저장 공간 · 개인정보 부담 ↓)
- **⚠ 젯슨 40핀은 신호만** — 레벨 시프터 뒤라 핀 전류 ±20 µA, LED 직결 불가 → L293D 가 5 V 에서 대신 전류를 낸다

**핵심 용어**
- **쿨다운(cooldown)**: 한 번 울린 뒤 일정 시간 같은 규칙의 경보를 막는 것
- **GPIO**: 프로그램이 HIGH(3.3 V) · LOW(0 V) 로 바꾸는 범용 핀 — 7번 핀 = PQ.06 = T보드 GPIO4
- **pinmux**: 핀을 입력 · 출력 중 무엇으로 쓸지 정하는 설정 (JetPack 6 은 40핀이 기본 입력, 재부팅하면 풀림)
- **libgpiod**: JetPack 6 의 GPIO 도구 (`gpiofind` · `gpioset`)
- **능동 부저(active buzzer)**: 전원만 주면 울림 (수동은 PWM 신호 필요)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `EventLog()` | `EventLog(csv_path, snap_dir)` | 사건 기록기 만들기 |
| `EventLog.log()` | `log.log(ev, frame=None)` | 사건 한 줄 CSV 덧붙이기 + 시작이면 스냅샷 저장 |
| `Alarm()` | `Alarm(cooldown_sec=10.0)` | 쿨다운 판단기 |
| `Alarm.should_ring()` | `alarm.should_ring(ev)` | 시작 사건이 경보를 울릴지 (쿨다운 안이면 False) |
| `GpioAlarm()` | `GpioAlarm(line="PQ.06", on_sec=1.0, enabled=True)` | 40핀 LED · 부저 출력 (없으면 콘솔 🔔) |
| `GpioAlarm.ring()` | `ga.ring(label="")` | 스레드로 on_sec 동안 HIGH — 영상 루프를 막지 않음 |

**핵심 내용**

#### 사건 기록 — CSV · 스냅샷
> 사건 하나 = start 줄 + end 줄, `'a'` 로 덧붙이기만 하면 되고 프로그램이 죽어도 그때까지의 줄은 남는다
- **예** → `10.13 start zone:loading 3` → `12.87 end zone:loading 3 2.23` (길이 = 처음 참 ~ 처음 사라짐)
- **스냅샷 이름** → `evt_0001_zone-loading_id3.jpg` (`:` 는 파일 이름에 못 쓰므로 `-`)
- ⚠ 영상 전체를 저장하지 않는다 — 20초 720p 만 수 MB, 현장은 하루 종일 돈다

#### 쿨다운 — 기록과 경보를 나누기
> 같은 규칙의 경보는 마지막 경보 뒤 `cooldown_sec` 안에는 다시 울리지 않는다 (기록은 그대로)
- **예** → worker_cam: ID 3 시작 10.13초 → 경보 / ID 4 시작 11.70초 → 기록만 (10초 안) · 사건 4줄 · 경보 1번
- **바꾸려면** → 쿨다운 키를 (rule, key) 로 바꾸면 사람마다 울림 (경보 수 ↑)
- **분리 이유** → 판단(`Alarm`) 과 출력(`GpioAlarm`) 을 나눠 두면 출력만 경광등 · 메신저로 바꿀 수 있다

#### 40핀 7번 핀 → LED · 부저
> 핀(3.3 V 신호) → L293D 1A(2번 다리) → 1Y(3번 다리, 5 V 쪽) → 능동 부저 + LED(220 Ω)
- **준비** → `sudo bash data/gpio_setup.sh` (pinmux 는 부팅마다 · gpio 그룹은 처음 한 번 후 다시 로그인) → 후: `0x00000004` 이면 성공
- **손으로 시험** → `gpioset --mode=time --sec=1 $(gpiofind PQ.06)=1`
- **케이블 방향** → 먼저 LED 하나로 확인 (거꾸로 꽂으면 5 V · GND 가 엉뚱한 핀)
- ⚠ `busybox devmem` 은 SoC 레지스터를 직접 쓴다 — 스크립트의 주소 외에는 쓰지 않는다

**기본 사용형태**
```python
elog, alarm = EventLog("outputs/events.csv", "outputs/events"), Alarm(10.0)
for ev in events:
    elog.log(ev, frame)                       # 모든 사건 기록
    if ev["kind"] == "start" and alarm.should_ring(ev):
        ga.ring(ev["rule"])                   # 알릴 것만 LED · 부저
```

**연결**
- [YE D6·5교시 지속 시간 규칙](#/ye/6/5) — 이 교시가 받는 사건(start · end) 을 만든다
- [YE D6·7교시 한 바퀴로 묶기](#/ye/6/7) — `config.yaml` 의 `alarm.gpio` 로 제품에 연결

**연관 문제**

### 7교시 · 한 바퀴로 묶기 → v0.6 완성

**키워드**: `SafetyPipeline.step`, `config.yaml v0.6`, `--replay`, `ReplayDetector`, `run_safety`

**개요**: 오늘 만든 모듈을 프레임마다 차례로 부른다 — **추적 → 짝짓기 → 조건(구역 · 착용) → 규칙** 을 `SafetyPipeline.step(dets, t)` 하나로 묶고, 기록 · 경보 · 그리기 · 저장은 제품 루프(`run_safety`) 가 한다. `--replay` 로 저장한 탐지를 돌리면 GPU · 엔진 없이도 같은 코드로 규칙을 시험한다.

**한눈에 보기**
v0.6 한 바퀴
> Detector → SafetyPipeline.step (추적 → 짝짓기 → 조건 → 규칙) → EventLog · Alarm → draw_safety → 저장
- **config** → `detector.conf 0.10` · `tracker` · `ppe` · `zones`(카메라마다) · `rules` · `alarm`(cooldown · gpio) · `events`
- **replay** → `python3 -m safetycam.app --config config.yaml --replay ~/safetycam-data/dets_v03.json:store_cam`
- **예** → store_cam replay: 시작 사건 5개 · 경보 3번 (no_helmet 3.60초 · zone:display 4.20초 · 16.37초)
- **⚠ `detector.conf` 를 0.35 로 두면 ByteTrack 이 1단계만으로 돈다** — 낮은 점수 상자가 안 들어온다

**핵심 용어**
- **SafetyPipeline**: 추적 · 짝짓기 · 구역 · 규칙을 묶은 한 프레임 처리기
- **replay**: 미리 저장한 탐지를 프레임마다 돌려주는 모드 — 추적 · 규칙 · 기록 · 그리기는 제품과 같은 코드
- **모델 카드 규칙 절**: `MODEL_CARD.md` 에 추적 · 규칙 · 경보 설정을 적어 두는 절

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `SafetyPipeline()` | `SafetyPipeline(cfg, width, height)` | config 로 추적기 · 구역 · 규칙을 만든 처리기 |
| `SafetyPipeline.step()` | `pipe.step(dets, t)` | 한 프레임 → 트랙 · 착용 상태 · 진행 중 조건 · 사건 |
| `ReplayDetector()` | `ReplayDetector(path, video, conf=0.10)` | 저장한 탐지를 `detect()` 마다 다음 프레임으로 돌려줌 |
| `draw_safety()` | `draw_safety(frame, tracks, ppe, zones, active, info="")` | 구역 · ID · 상태 · 경보 띠 그리기 |
| `run_safety()` | `run_safety(src, detector, pipeline, events, alarm, out_path=None, ...)` | 탐지 → step → 경보 · 기록 → 그리기 → 저장 루프 |

**핵심 내용**

#### SafetyPipeline — 한 프레임의 한 바퀴
> 단계마다 앞 단계의 출력을 받는다 — 추적(Detection → 트랙) → 짝짓기(→ {ID: 상태}) → 조건(→ 규칙마다 참인 ID 집합) → 규칙(→ 사건)
- **조건** → `no_helmet` = head 인 ID · `zone:이름` = 발이 구역 안인 ID
- **시각** → `t = 프레임 번호 ÷ FPS` — drop 이 있어도 지속 시간 규칙이 맞는다
- **속도** → 추적 + 규칙은 프레임당 약 0.2 ms (rules mean 0.25 ms, store replay)
- ⚠ replay 는 realtime 을 끈다 — 저장한 탐지는 프레임 번호와 1:1 이라 건너뛰면 어긋남

#### replay 와 보드 실시간 비교
> 같은 탐지로 규칙만 바꿔 보거나(설정 비교) 현장의 이상한 경보를 재현할 때 replay, 진짜 엔진 동작은 보드 실시간으로
- **replay** → GPU · 엔진 없이 개발 PC 에서도 같은 값
- **실시간** → balanced 프로파일 · 탐지가 저장본(.pt)과 조금 달라 사건 시각 · ID 번호가 조금 다를 수 있음 — 종류 · 순서가 비슷하면 정상
- ⚠ 구역 `on_sec` 은 0.5 (들어가는 순간이 중요) · no_helmet 은 1.0

**기본 사용형태**
```python
pipe = SafetyPipeline(cfg, width, height)
res = pipe.step(dets, frame_no / fps)      # 추적 · 짝짓기 · 구역 · 규칙 한 바퀴
```
```bash
cd ~/work/safetycam-edge
python3 -m safetycam.app --config config.yaml --replay ~/safetycam-data/dets_v03.json:store_cam
```

**연결**
- [YE D6·2교시 ByteTrack](#/ye/6/2) — `detector.conf 0.10` 이 2단계 매칭의 전제
- [YE D6·6교시 경보 · 이벤트 기록](#/ye/6/6) — `EventLog` · `Alarm` · `GpioAlarm` 을 제품 루프에 연결

**연관 문제**

### 8교시 · 복습 — 워크시트 · 애니메이션 · 점검 · zip 보관

**키워드**: `셀프 체크`, `ye.py status`, `ye.py zip`, `v0.1 ~ v0.6`, `더 나아가기`

**개요**: 오늘 만든 파일을 `python3 ye.py status` 로 점검하고 `ye.py zip` 으로 보관한다. 6일 동안 같은 저장소(SafetyCam Edge) 하나를 키워 v0.6 까지 왔다.

**한눈에 보기**
SafetyCam Edge 6일 요약
> 카메라 영상 → TensorRT 엔진으로 사람 · 안전모 탐지 → 같은 사람을 이어 보고 → 규칙이 충분히 오래 참이면 → 기록(CSV · 스냅샷) → 불빛 · 소리로 알림
- **Day 1 ~ 3 (Colab)** → v0.1 ~ v0.3: 영상 루프 · 현장 데이터 전이학습 · 평가 · helmet_v0.3 · ONNX
- **Day 4 (보드)** → v0.4: trtexec 엔진 · `TRTModel` · 실시간 입력
- **Day 5** → v0.5: FP16 · INT8 · 입력 크기 · 전원 모드 측정 → 성능 프로파일
- **Day 6** → v0.6: 추적 · 착용 판단 · 구역 · 지속 시간 규칙 · 기록 · 경보(40핀)

**핵심 용어**
- **셀프 체크**: 교시별 "~할 수 있다" 8개 점검 — 1교시 IoU 매칭부터 7교시 replay 비교까지

**핵심 내용**

#### 하루 복습 체크
> 교시별 한 문장 — 막히는 항목은 그 교시로 돌아간다
- **1교시** → IoU 행렬 · 탐욕 매칭 / **2교시** → 두 단계 매칭 · buffer · min_hits
- **3교시** → 머리 자리 · unknown 은 증거 아님 / **4교시** → 비율 좌표 · 발 · pointPolygonTest
- **5교시** → on_sec · off_sec · 초 단위 / **6교시** → 두 줄 CSV · 쿨다운 · 40핀
- **7교시** → SafetyPipeline · replay vs 보드 실시간

**연결**
- [YE D6·7교시 한 바퀴로 묶기](#/ye/6/7) — 복습의 출발점

**연관 문제**
