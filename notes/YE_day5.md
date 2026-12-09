## Day 5 — 엔진을 고르고 재서 성능 프로파일로: SafetyCam Edge v0.5

### 1교시 · 엔진 빌드 옵션 — 파이썬으로 엔진 만들기

**키워드**: `TensorRT Builder (파이썬)`, `정밀도 플래그 (FP16 · INT8)`, `workspace`, `엔진 이름 = 모델_크기_정밀도`, `ensure_engine(extra)`, `build_engine`

**개요**: 오늘은 엔진을 여러 개(FP32 · FP16 · INT8 × 입력 크기) 만들고 INT8 에는 보정기까지 넘겨야 해서, 명령 한 줄(`trtexec`)로는 부족하다. `trtexec` 가 속에서 하던 일을 TensorRT 파이썬 API 로 직접 쓴다(`tools/build_engine.py`). 엔진 이름에 정밀도를 넣고, Day 4 의 캐시 기록에도 `precision` 을 더해 FP16 엔진을 FP32 로 착각하지 않게 한다.

**한눈에 보기**
엔진 만들기 = 읽기 → 설정 → 정밀도 허락 → 저장
> 같은 모델도 어떻게 빌드하느냐(정밀도 · 입력 크기 · 출력 방식)에 따라 속도 · 크기 · 정확도가 달라진다 — 오늘은 이 손잡이를 돌려 현장에 맞는 엔진을 고르는 날
- **① 읽기** → 빈 네트워크 + `OnnxParser` 로 ONNX 를 읽어 채움 (실패하면 `False`)
- **② 설정** → `workspace` 메모리 한도 (2 GiB — 보드 8 GB 를 넘기지 않기)
- **③ 정밀도** → FP16 · INT8 을 "써도 된다" 고 허락 (INT8 은 보정기도)
- **④ 저장** → `build_serialized_network` → 엔진 바이트 → 파일 (몇 분 걸림, 실패하면 `None`)
- **손잡이 3개** → 정밀도(빌드 옵션) · 입력 크기 · 출력 방식(둘은 어느 ONNX 인가가 정함)
- **⚠ FP16 플래그는 "허락"** — 빌더가 층마다 FP16 이 빠르고 안전할 때만 골라 쓰고 나머지는 FP32 로 둔다

**핵심 용어**
- **Builder / Network / Parser**: 엔진을 만드는 TensorRT 객체 — 빈 네트워크에 ONNX 를 읽어 채움 (Day 4 에 실행에 쓴 `tensorrt` 모듈의 빌드 쪽)
- **BuilderConfig**: 빌드 설정 묶음 (메모리 한도 · 정밀도 플래그 · INT8 보정기)
- **workspace**: 빌드 중 쓸 수 있는 임시 메모리 한도 — 너무 작으면 빠른 커널을 못 써 볼 수 있다
- **엔진 이름 규칙**: `모델_입력크기_정밀도.engine` (예: `helmet_v0.3_640_fp16.engine`) + 옆의 `.json` 기록에 `precision: fp16`

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `build_engine()` | `build_engine(onnx, path, precision, workspace_gib, calibrator=None)` | ONNX → 엔진 파일 (읽기 → 설정 → 정밀도 → 저장) |
| `ensure_engine()` | `ensure_engine(onnx, path, …, extra=None)` | 조건이 같으면 캐시, 다르면 다시 빌드 — `extra` 로 precision 등 조건을 더 적음 |
| `config.set_memory_pool_limit()` | `config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 바이트)` | workspace 한도 정하기 |
| `config.set_flag()` | `config.set_flag(trt.BuilderFlag.FP16)` | FP16 · INT8 사용 허락 |
| `builder.build_serialized_network()` | `builder.build_serialized_network(network, config)` | 층 합치기 · 커널 고르기 → 엔진 바이트 |

**핵심 내용**

#### 파이썬 Builder 의 네 단계
> ① ONNX 읽기 → ② workspace → ③ 정밀도 플래그 → ④ 직렬화해 파일 저장 — `trtexec` 가 속에서 하던 일과 같다
- **① 읽기** → `builder.create_network(0)` · `trt.OnnxParser(network, logger)` · `parser.parse(ONNX 바이트)` (`0` = 추가 설정 없음)
- **③ INT8** → `BuilderFlag.INT8` + `config.int8_calibrator = 보정기` (3교시) — 보정기 없는 INT8 은 `ValueError`
- **④ 시간** → 층 합치기 · 커널 고르기(Day 4 3교시)가 여기서 일어난다 → 몇 분
- ⚠ 실패하면 화면에 `[E]` 줄이 찍힌다 — TensorRT 경고 몇 줄은 정상

#### 엔진의 손잡이 세 개
> 정밀도는 빌드가, 입력 크기 · 출력 방식은 ONNX 가 정한다 — 그래서 Day 3 모델을 ONNX 세 가지로 준비
| ONNX | 입력 | 출력 | 쓰는 엔진 |
|---|---|---|---|
| `helmet_v0.3.onnx` | 640 | NMS-free (1, 300, 6) | 640 FP32 · FP16 |
| `helmet_v0.3_480.onnx` | 480 | NMS-free (1, 300, 6) | 480 FP16 (6교시) |
| `helmet_v0.3_o2m.onnx` | 640 | one-to-many (1, 7, 8400) | 640 INT8 (3교시) |
- **보정기** → `deploy/calib/` 100장 — INT8 에만 필요 (3교시)
- ⚠ FP16 엔진도 바깥 입출력은 `float32` 그대로 — 실행 코드를 바꿀 필요 없다

#### 이름 규칙과 캐시
> 조건이 하나라도 다르면 다시 빌드 — Day 4 의 캐시 규칙에 `precision` 을 한 칸 더한 것
- **바뀐 곳** → `ensure_engine(…, extra=None)` 와 `want = {…, **(extra or {})}` 두 줄 (`extra` 가 없으면 Day 4 와 똑같이 동작)
- **명령** → `python3 -m tools.build_engine --precision fp16 --imgsz 640` 을 한 번 더 치면 ♻️ 캐시 (0초)
- **예** → FP16 엔진은 FP32 보다 작다 (숫자 하나가 2바이트)
- ⚠ `build_serialized_network` 는 실패하면 `None` — 파일을 쓰기 전에 확인

**기본 사용형태**
```bash
cd ~/work/safetycam-edge
python3 -m tools.build_engine --precision fp32 --imgsz 640
python3 -m tools.build_engine --precision fp16 --imgsz 640
python3 -m tools.build_engine --precision fp16 --imgsz 640    # 두 번째 → ♻️ 캐시
```

**연결**
- [YE D1·4교시 결과 다루기와 conf](#/ye/1/4) — `Detector` · `Detection` 의 바깥 모양은 오늘도 그대로
- [YE D5·2교시 FP16 엔진](#/ye/5/2) — 방금 만든 FP16 엔진이 정말 빠르고 정확한지 같은 평가기로 잰다

**연관 문제**

### 2교시 · FP16 엔진 — 반 정밀도로 빠르게, 정확도는 그대로인가

**키워드**: `FP32 · FP16 비트`, `65504 · inf`, `Tensor 코어`, `같은 평가기`, `conf 0.001`, `compare_precisions`

**개요**: FP16 은 숫자를 16비트에 담아 옮길 짐이 절반이고 Orin 의 Tensor 코어가 FP16 행렬 곱을 한꺼번에 계산한다. 신경망 값은 대부분 −10 ~ 10 이라 FP16 그릇으로 충분하다. "빠르다" 를 믿으려면 같은 사진 · 같은 기준으로 FP32 와 나란히 재야 한다 — 보드에는 Ultralytics 가 없어 Day 3 의 `val()` 계산을 numpy 로 옮긴 평가기(`tools/evaluate.py`)를 쓴다.

**한눈에 보기**
FP16 = 메모리 절반 + Tensor 코어 → 정확도는 거의 그대로 · 약 1.65배 빠름
> 비교는 같은 val · 같은 conf · 같은 평가기로 — 표의 `d_map50_95` 가 ±0.005 안이고 `speedup` 이 1 보다 크면 "그대로 빨라짐"
- **그릇** → FP32 최대 3.4 × 10³⁸ · 1 근처 간격 약 1.2 × 10⁻⁷ / FP16 최대 65504 · 간격 약 0.001
- **넘침** → 65504 를 넘으면 `inf` — 빌더는 위험한 층을 FP32 로 남긴다
- **공개 벤치마크** (YOLO26n · Orin Nano Super · COCO): FP32 7.53 ms → FP16 4.57 ms, mAP50-95 0.4770 → 0.4800
- **⚠ 평가 conf 는 0.001** (곡선을 그리려고 낮은 점수까지 모두 넣음) — 제품의 0.35 와 다르다

**핵심 용어**
- **FP16 (반 정밀도)**: 16비트 부동소수점 — 메모리 절반, Tensor 코어 사용
- **Tensor 코어**: GPU 안의 행렬 곱 전용 회로 (FP16 · INT8)
- **mAP50 · mAP50-95**: Day 3 와 같은 정의의 정확도 지표 (IoU 0.50 한 단계 · 0.50 ~ 0.95 열 단계 평균)
- **speedup**: FP32 시간 ÷ 비교 엔진 시간 — 1 보다 크면 더 빠름

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `np.finfo()` | `np.finfo(np.float16)` | 그 형식의 비트 수 · 최대값(`max`) · 1 근처 간격(`eps`) |
| `evaluate()` | `evaluate(det, val)` | helmet3 val 206장 탐지 → 클래스별 P · R · AP50 · AP50-95 + 평균 ms |
| `compare_precisions()` | `compare_precisions(rows)` | 정밀도별 결과 → 기준(FP32) 대비 정확도 차이 · 속도 배수 표 |

**핵심 내용**

#### FP16 그릇의 크기
> 비트가 적으면 그릇이 작아 빨리 옮기지만, 아주 크거나 촘촘한 값은 못 담는다 — "우리 모델의 숫자가 이 그릇에 들어가나" 가 먼저
| 형식 | 비트 | 가장 큰 값 | 1 근처 간격 | 메모리 |
|---|---|---|---|---|
| FP32 | 32 | 약 3.4 × 10³⁸ | 약 0.00000012 | 기준 |
| FP16 | 16 | 65504 | 약 0.001 | 절반 |
| INT8 | 8 | 127 (정수 — 3교시) | 눈금 하나 | 1/4 |
- **예** → `0.35 → 0.350098` (차이 0.0001) · `640.7 → 640.5` (512 ~ 1024 구간은 0.5 칸) · `70000 → inf`
- **그래서** → 점수 · 상자 좌표에 0.001 ~ 0.5 px 차이는 탐지 결과에 거의 영향 없음
- ⚠ 값이 65504 를 넘는 층이 있으면 FP16 이 위험 — 빌더가 그 층만 FP32 로 둠

#### 왜 빠른가 — 그리고 공개 벤치마크
> 짐이 절반(메모리) + 행렬 곱 전용 기계(Tensor 코어) — 같은 방향이 우리 모델에서도 나올 것으로 예상
| YOLO26n (Orin Nano Super) | 크기 | mAP50-95 | ms/장 | FP32 대비 |
|---|---|---|---|---|
| TensorRT FP32 | 11.3 MB | 0.4770 | 7.53 | 기준 |
| TensorRT FP16 | 8.1 MB | 0.4800 | 4.57 | 1.65배 · 정확도 +0.003 |
| TensorRT INT8 | 5.3 MB | 0.4490 | 3.80 | 1.98배 · 정확도 −0.028 |
- **결론** → FP16 은 정확도 거의 그대로 + 빠름 → Edge 의 기본 선택, INT8 은 더 빠르지만 정확도가 눈에 띄게 떨어질 수 있음 (3 · 5교시)
- ⚠ COCO 모델 · 전처리 · 후처리 제외 값 — 우리 helmet 데이터와 다르다 (보드에서 직접 재서 확인)

#### 같은 조건으로 재야 비교가 된다
> 같게 둘 것: 데이터 · 점수 기준 · 지표 · 시간 재는 구간 — 하나라도 다르면 차이의 원인을 모른다
- **데이터** → helmet3 val 206장 · 정답 상자 965개 (person 486 · helmet 300 · head 179)
- **평가기 함수** → `load_labels` (YOLO 라벨 → 픽셀) · `match` (IoU 높은 짝부터, 정답 하나에 예측 하나) · `compute_ap` (101점 보간) · `evaluate`
- **시간** → 한 장의 `detect` (전처리 · 엔진 · 후처리) 평균, 첫 장은 warm-up 으로 뺌
- **명령** → `python3 -m tools.eval_engines docs/precision_640.csv 엔진1 엔진2` → 표 + CSV
- **신뢰도** → 개발 PC 같은 ONNX 로: Ultralytics `val()` mAP50-95 0.545 · 우리 `evaluate` 0.553 (letterbox 세부 차이로 ±0.01) → **오늘 비교는 모두 같은 평가기**
- ⚠ 입력 크기는 엔진에서 읽는다 (`det.model.inputs[0]["shape"]`) — 480 엔진도 같은 평가기로 재진다

**기본 사용형태**
```bash
cd ~/work/safetycam-edge
python3 -m tools.eval_engines docs/precision_640.csv models/helmet_v0.3_640_fp32.engine models/helmet_v0.3_640_fp16.engine
python3 -m tools.compare_frame ~/safetycam-data/videos/people_walk.mp4 160 outputs/d5_p2_fp32_fp16.jpg \
    models/helmet_v0.3_640_fp32.engine models/helmet_v0.3_640_fp16.engine   # 같은 프레임을 눈으로 비교
```

**연결**
- [YE D5·1교시 엔진 빌드 옵션](#/ye/5/1) — 비교할 FP32 · FP16 엔진을 만든 곳
- [YE D5·3교시 INT8 엔진](#/ye/5/3) — 같은 표에 INT8 행이 더해진다
- [YE D2·1교시 무엇을 가르칠까: 클래스와 라벨링 기준](#/ye/2/1) — person · helmet · head 세 클래스

**연관 문제**

### 3교시 · INT8 엔진 — 256 칸 정수와 눈금, 보정기

**키워드**: `INT8 (−128 ~ 127)`, `scale (눈금)`, `보정 (calibration)`, `Int8Calibrator.get_batch`, `.calib 캐시`, `one-to-many ONNX`

**개요**: INT8 은 −128 ~ 127 의 정수 256 칸뿐이라, 소수를 담으려면 "정수 1칸 = 실수 얼마" 라는 눈금(scale)을 정해야 한다. 가중치는 파일에 있어 바로 정하지만, 층을 지나며 생기는 중간 값(활성값)은 사진을 넣어 봐야 범위를 안다 — 그래서 빌드 때 TensorRT 가 보정 사진을 차례로 넣어 층마다 눈금을 정하고, 사진을 넘겨 주는 쪽이 우리가 채우는 **보정기**다.

**한눈에 보기**
INT8 = 실수 ÷ 눈금을 반올림한 정수
> scale = 최대 크기 ÷ 127 · INT8 값 = round(실수 ÷ scale) · 되돌린 값 = INT8 값 × scale — 오차는 눈금의 절반 이하
- **예** → 최대 2.54 면 scale = 2.54 ÷ 127 = 0.02 → 0.35 는 round(17.5) = 18 칸 → 되돌리면 0.36 (차이 0.01)
- **보정** → 현장과 비슷한 사진 100장(`deploy/calib/`) · 대상 보드에서 · 제품과 똑같은 전처리(letterbox · RGB · 0 ~ 1)
- **`get_batch`** → 사진 한 장을 GPU 에 올리고 그 주소를 담은 `[주소]` 를 돌려줌 · 다 썼으면 `None`
- **JetPack 6 제약** → INT8 은 NMS-free 출력을 못 만들어 **one-to-many ONNX** 에서 빌드 → 출력 (1, 7, 8400) → 5교시
- **⚠ 평균만 보면 안 된다** — INT8 손실은 고르게 오지 않아 작고 드문 head(미착용)가 더 떨어질 수 있다

**핵심 용어**
- **양자화 오차**: 되돌린 값과 원래 값의 차이 (눈금의 절반 이하)
- **보정(calibration)**: 실제 사진을 넣어 층마다 값의 범위를 재고 눈금을 정하는 일
- **보정기(calibrator)**: 빌드 중 TensorRT 가 메서드를 차례로 부르는 클래스 — 사진을 한 장씩 넘겨 줌
- **`.calib` 파일**: 잰 범위 저장본 — 다음 빌드는 사진 없이 바로
- **클립(clip)**: 눈금을 최대값보다 작게 잡아 칸을 촘촘하게 하고 큰 값은 자르는 방법

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `Int8Calibrator()` | `Int8Calibrator(calib_dir, imgsz, cache=None, limit=None)` | 보정 사진을 넘겨 주는 INT8 보정기 (`safetycam/calib.py`) |
| `Int8Calibrator.get_batch()` | `cal.get_batch(names)` | 사진 한 장을 GPU 에 올려 `[GPU 주소]` 돌려줌, 끝나면 `None` |
| `Int8Calibrator.write_calibration_cache()` | `cal.write_calibration_cache(bytes)` | 잰 범위를 `.calib` 로 저장 (뼈대에 있음) |

**핵심 내용**

#### 눈금 (scale) 과 양자화 오차
> INT8 은 256 칸 정수 — 눈금을 정해 "몇 번째 칸" 으로만 기억한다 (자의 눈금 정하기)
- **식** → `scale = max(|값|) ÷ 127` · `q = clip(round(x ÷ scale), −127, 127)` · `x' = q × scale`
- **예** → 실제 가중치로: `scale = np.abs(w).max() / 127`, 오차 최대 ≤ scale ÷ 2 (assert 로 확인)
- **눈금을 무엇으로** → max 로 하면 모두 들어오지만 드문 큰 값 때문에 칸이 넓어져 작은 값이 뭉개짐 / 더 작게(99.9% 지점) 하면 촘촘하지만 큰 값은 클립
- ⚠ 드문 큰 값이 있을수록 눈금이 넓어 오차가 커진다 — Quantization · Pruning 과목의 PTQ 와 같은 원리

#### 보정 — 사진으로 범위를 잰다
> 활성값의 범위는 사진을 넣어 봐야 안다 — 그래서 INT8 빌드는 보정기가 필수
| 질문 | 답 |
|---|---|
| 어떤 사진? | 현장과 비슷한 사진 — Day 3 에 고른 `deploy/calib/` 100장 |
| 어디서? | 대상 보드에서 (보정 결과도 이 GPU 에 맞춰짐) |
| 전처리? | 제품(`Detector`)과 똑같이 — 다르면 엉뚱한 범위를 잼 |
- **get_batch** → GPU 메모리는 Day 4 의 `cudaMalloc` 으로 한 번 잡아 두고 사진마다 같은 자리에 `cudaMemcpy` 로 덮어씀, 한 장마다 `self.i` 를 1 씩
- **나머지 메서드** → `get_batch_size()` = 1 · `read_calibration_cache()` = 캐시 바이트(없으면 `None` → 사진으로 잼)
- **경고** → `IInt8EntropyCalibrator2` 는 TensorRT 10 에서 deprecated 경고가 나지만 10.3 에서 동작 (새 방식 Q/DQ ONNX 는 Quantization · Pruning 과목)
- ⚠ 사진을 `0 ~ 1` 로 나누지(`÷ 255`) 않거나 RGB 순서를 바꾸면 범위가 틀어진다

#### JetPack 6 의 INT8 은 one-to-many ONNX 에서
> TensorRT 10.3 의 알려진 문제로 INT8 NMS-free 출력을 못 만든다 — 해결은 10.7 이상이지만 수업 중에는 버전을 올리지 않음
| 엔진 | 출발 ONNX | 출력 | 후처리 |
|---|---|---|---|
| FP32 · FP16 | `helmet_v0.3.onnx` | (1, 300, 6) | 점수만 거르면 끝 (Day 4) |
| INT8 | `helmet_v0.3_o2m.onnx` | (1, 7, 8400) | 거르기 + 모양 바꾸기 + NMS (5교시) |
- **trtexec 로 속도** → `trtexec --loadEngine=models/helmet_v0.3_640_int8.engine` 처리량 ↑ · GPU Compute Time ↓ (FP16 보다)
- **엔진 크기** → INT8 은 숫자 하나가 1바이트라 FP16 보다 작다
- ⚠ `--onnx … --int8` 처럼 보정 없이 만든 INT8 엔진은 눈금이 엉터리 — 속도 측정용일 뿐

**기본 사용형태**
```bash
cd ~/work/safetycam-edge
ls deploy/calib/*.jpg | wc -l                                  # 보정 사진 수 (100)
python3 -m tools.build_engine --precision int8 --imgsz 640     # 보정 사진 20 / 100 … 100 / 100
```

**연결**
- [YE D5·2교시 FP16 엔진](#/ye/5/2) — INT8 도 같은 평가기 · 같은 표로 잰다
- [YE D5·5교시 두 가지 출력](#/ye/5/5) — (1, 7, 8400) 출력의 후처리와 INT8 의 클래스별 손실
- [YE D1·4교시 결과 다루기와 conf](#/ye/1/4) — 보정 전처리를 `Detector` 와 똑같이 맞춰야 하는 이유

**연관 문제**

### 4교시 · trtexec 로 들여다보기 — 요약 숫자 · 층별 시간

**키워드**: `trtexec --loadEngine`, `Throughput · Latency · GPU Compute Time`, `--dumpProfile`, `층별 시간`, `parse_summary`, `trtexec ≠ 제품 detect_ms`

**개요**: 엔진의 속도를 정확히 비교하려면 엔진 하나만 수백 번 돌려 평균을 내야 하고, `trtexec` 가 한 줄로 해 준다. Day 4 에는 엔진을 만드는 데 썼고 오늘은 이미 만든 엔진을 `--loadEngine` 으로 불러와 재는 데 쓴다. 로그 끝의 Performance summary 에서 세 줄만 읽으면 된다 — 그리고 이 숫자는 제품의 `detect_ms` 와 다르다.

**한눈에 보기**
세 줄만 읽는다 — Throughput · Latency · GPU Compute Time
> Throughput = 1초에 끝낸 추론 수 · Latency = 한 번(복사 + 계산 + 복사) · GPU Compute Time = 엔진 계산만 — **엔진끼리 비교는 GPU Compute Time**
- **옵션** → `--loadEngine=…` (빌드 없이 측정) · `--warmUp=500` (0.5초) · `--duration=10` (10초) · `--dumpProfile --separateProfileRun --exportProfile=….json` (층별 시간)
- **예** (NVIDIA 문서 예시 줄) → Throughput 507.399 qps · Latency mean 1.96921 ms · GPU Compute mean 1.2303 ms → 차이 0.739 ms 가 입출력 복사
- **제품 detect_ms** → 전처리 + 복사 + 엔진 + 후처리 + Python — trtexec 값보다 길다
- **⚠ 차이가 크면 병목은 엔진이 아니라 엔진 바깥** (7교시 모델만 vs 파이프라인)

**핵심 용어**
- **Throughput (qps)**: 1초에 끝낸 추론 수 — 여러 개를 겹쳐 보내므로 처리량
- **Latency**: 한 번의 추론 시간 = 입력 복사 + GPU 계산 + 출력 복사
- **GPU Compute Time**: GPU 가 계산한 시간만 — 엔진 자체의 속도
- **percentile(99%)**: 느린 쪽 1 % 지점 — 가끔 튀는 정도
- **층별 프로파일**: TensorRT 가 합친 층마다 걸린 시간 (이름이 긴 이유)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `trtexec` | `trtexec --loadEngine=엔진 --warmUp=500 --duration=10` | 만든 엔진을 불러와 속도 재기 (명령) |
| `parse_summary()` | `parse_summary(log)` | trtexec 로그 글자 → `{throughput_qps, latency_mean_ms, gpu_mean_ms, gpu_median_ms, gpu_p99_ms}` |
| `top_layers()` | `top_layers(profile_json, n)` | 층별 JSON 에서 오래 걸린 층 n 개 (이미 들어 있음) |

**핵심 내용**

#### 요약 세 줄 읽기
> 로그가 길어도 세 줄 — 같은 엔진을 정밀도만 바꿔 재면 `gpu_mean_ms` 가 fp32 > fp16 > int8 로 짧아진다
| 로그 줄 | 뜻 | 쓰임 |
|---|---|---|
| `Throughput: 507.399 qps` | 1초에 끝낸 추론 수 | 처리량 |
| `Latency: … mean = 1.96921 ms` | 한 번 (복사 포함) | 한 장 걸리는 시간 |
| `GPU Compute Time: … mean = 1.2303 ms` | 계산만 | **정밀도 · 크기 비교** |
- **`parse_summary`** → 정규식으로 세 줄을 찾아 dict 로 — 숫자는 `.*?` (가장 짧게)로 `mean` · `median` · `percentile(99%)` 만 꺼냄, 줄이 없으면 `{}`
- **층별** → 보통 해상도가 큰 앞쪽 Conv 와 마지막 머리(Detect)가 큰 몫 (`…% … ms /model.0/conv/Conv + PWN(…)`)
- ⚠ 층 이름 · 순서는 TensorRT 가 합친 결과라 보드마다 조금 다를 수 있다

#### trtexec 숫자 ≠ 제품 숫자
> trtexec 는 "이론 최소값" 이고 제품은 "사용자가 겪는 값" — 둘의 차이 = 엔진 바깥
| 재는 것 | trtexec (GPU Compute) | 제품 `detect_ms` |
|---|---|---|
| 구간 | 엔진 계산만 | 전처리(CPU) + 복사 + 엔진 + 후처리 + Python |
| 입력 | 의미 없는 값 | 실제 프레임 |
| 의미 | 가장 빠른 값 | 사용자가 겪는 값 |
- **명령** → `python3 -m tools.detect_ms models/helmet_v0.3_640_fp16.engine ~/safetycam-data/videos/hallway_walk.mp4` (150장 · mean · p95)
- **판단** → 차이가 크면 엔진을 더 줄여도 소용없고 전처리 · 후처리 · 복사를 손봐야 한다
- ⚠ 보정 없이 만든 INT8 엔진의 trtexec 속도는 측정용일 뿐 — 3교시 보정기로 만든 엔진을 `--loadEngine` 으로

**기본 사용형태**
```bash
cd ~/work/safetycam-edge
/usr/src/tensorrt/bin/trtexec --loadEngine=models/helmet_v0.3_640_fp16.engine \
    --warmUp=500 --duration=10 2>&1 | grep -E "Throughput|GPU Compute Time"
```

**연결**
- [YE D5·3교시 INT8 엔진](#/ye/5/3) — INT8 엔진을 `--loadEngine` 으로 재는 이유
- [YE D5·7교시 벤치마크 원칙](#/ye/5/7) — 엔진 바깥 시간까지 재는 "파이프라인" 측정
- [YE D1·4교시 결과 다루기와 conf](#/ye/1/4) — 제품 `detect_ms` 를 재는 `Detector`

**연관 문제**

### 5교시 · 두 가지 출력 — one-to-many 후처리 · INT8 정확도

**키워드**: `NMS-free (1, 300, 6)`, `one-to-many (1, 7, 8400)`, `8400 = 80² + 40² + 20²`, `NMS`, `decode_raw`, `ap_drop`

**개요**: FP16 엔진은 정리된 상자 300 줄(1, 300, 6)을, INT8 엔진은 정리 안 된 후보 8400 칸(1, 7, 8400)을 낸다. Day 4 의 "점수만 거르기" 로 읽으면 한 사람에 상자가 수십 개 겹친다. 후처리를 `safetycam/postprocess.py` 의 작은 함수로 나눠 `Detector` v0.5 가 출력 모양을 보고 알맞은 후처리를 고르게 하고, INT8 손실은 **같은 출력 방식끼리** 공정하게 잰다.

**한눈에 보기**
출력 두 모양 — NMS-free 는 점수만, one-to-many 는 돌리기 · 거르기 · NMS
> 한 줄이 이미 상자냐(`[x1, y1, x2, y2, 점수, 클래스]`), 칸마다 후보냐(`[cx, cy, w, h, person, helmet, head]`)
- **예** → people_walk 160번: 점수 0.35 이상이 NMS-free 4개 · one-to-many 37개 (겹친 후보)
- **8400** → 640 ÷ 8 = 80 → 80² + 40² + 20² = 6400 + 1600 + 400 = 8400 칸
- **Detector v0.5** → 출력 마지막 크기가 6 이면 `decode_end2end`, 아니면 `decode_raw` (+ NMS iou 0.7), `imgsz` 는 엔진 입력 모양에서 읽음
- **공정한 비교** → INT8 은 정밀도 · 출력 방식이 둘 다 다르므로 FP16 one-to-many 엔진을 하나 더 만들어 한 번에 하나만 다른 쌍으로
- **⚠ INT8 은 클래스별로** — `ap_drop` 이 head(미착용)를 먼저 보고, 기준(0.02)을 넘으면 INT8 은 fast 프로파일에만 (6 · 7교시)

**핵심 용어**
- **NMS-free**: 모델이 겹침을 이미 정리해 낸 출력 (1, 300, 6) — 한 행이 상자
- **one-to-many**: 칸마다 후보를 내는 원래 출력 (1, 7, 8400) — 모양을 돌려 (8400, 7) 로 읽음
- **NMS (Non-Maximum Suppression)**: 점수 높은 순으로 고르고 IoU 가 기준 이상 겹친 상자는 버림
- **letterbox 복원 (unletterbox)**: 여백(pad)을 빼고 배율(r)로 나눠 원본 좌표로

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `decode_end2end()` | `decode_end2end(out, conf, r, pad)` | NMS-free 출력 → 점수 거르기 → 원본 좌표 |
| `decode_raw()` | `decode_raw(out, conf, r, pad, iou=0.7)` | one-to-many 출력 → 돌리기 → 거르기 → xyxy → 클래스별 NMS → 원본 좌표 |
| `nms()` | `nms(boxes, scores, iou)` | 점수 높은 순으로 고르고 겹친 상자 버리기 (이미 들어 있음) |
| `ap_drop()` | `ap_drop(ap_ref, ap_new, limit=0.02)` | 클래스별 AP 손실표 — 떨어진 양 · 기준 넘었나 |

**핵심 내용**

#### 출력 두 모양 비교
> 같은 사진을 NMS-free · one-to-many 로 돌린 실제 출력 (people_walk 160번, 개발 PC)
| | NMS-free | one-to-many |
|---|---|---|
| 모양 | (1, 300, 6) | (1, 7, 8400) |
| 한 행 | `[x1, y1, x2, y2, 점수, 클래스]` | `[cx, cy, w, h, person, helmet, head]` |
| 겹친 후보 | 거의 없음 | 많음 (한 사람 주변의 여러 칸이 비슷한 상자) |
| 후처리 | 점수 거르기 → 원본 좌표 | 돌리기 → 점수 거르기 → xyxy → NMS → 원본 좌표 |
- **예** → NMS-free 첫 줄 `[427.03 277.69 478.67 334.01 0.96 1.]` = helmet(클래스 1) 점수 0.96 / one-to-many 는 `[402.93 379.33 173.61 233.89 0.88 0. 0.]` 처럼 비슷한 줄이 여럿
- **원본 좌표** → `(상자 − [left, top, left, top]) ÷ r` (letterbox 의 여백 빼기 → 배율로 나누기)
- ⚠ one-to-many 는 `out[0].T` 로 돌려야 (8400, 7) — 모양을 안 돌리면 열 번호가 엉킨다

#### decode_raw — one-to-many 후처리
> 점수 거르기 → 중심 · 크기를 모서리로 → 클래스별 NMS → 원본 좌표
- **① 돌리기** → (7, 8400) → (8400, 7), 클래스 점수 중 최고 = 점수, 그 열 번호 = 클래스
- **② 거르기** → 점수 ≥ conf (제품 0.35)
- **③ xyxy** → `x1 = cx − w/2`, `x2 = cx + w/2` (y 도 같게)
- **④ NMS** → **클래스별로** (예: 클래스 번호 × 큰 수를 더해 클래스가 다르면 안 겹치게 하는 방법) — 같은 자리의 helmet · head 가 서로를 지우지 않게
- ⚠ 클래스를 무시하고 NMS 하면 겹친 helmet · head 중 하나가 사라진다 — 미착용 증거를 잃음

#### 공정한 비교 — 같은 출력 방식끼리
> INT8 손실을 보려면 정밀도만 다른 쌍을 비교해야 한다
| 비교 | 다른 것 | 알 수 있는 것 |
|---|---|---|
| FP16 (NMS-free) ↔ FP16 (one-to-many) | 출력 방식만 | 출력 방식 · NMS 의 효과 |
| FP16 (one-to-many) ↔ INT8 | 정밀도만 | INT8 양자화 손실 |
- **명령** → `python3 -m tools.build_engine --precision fp16 --o2m` 으로 FP16 one-to-many 엔진을 추가 (`…_fp16_o2m.engine`)
- **`ap_drop`** → `drop = 기준 AP − 새 AP` (양수 = 떨어짐) · `over` = 0.02 초과 여부 (클래스마다)
- **예** (개발 PC · ONNX Runtime FP32 · 같은 평가기) → NMS-free mAP50-95 0.553 · one-to-many + NMS 0.595 — 후보가 많은 쪽이 평가(conf 0.001)에서 높게 나올 수 있어 drop 이 음수일 수 있다
- ⚠ head 가 `over` 면 INT8 은 fast 프로파일에만 — 미착용을 놓치면 안전 제품에 치명적

**기본 사용형태**
```python
dt = load("safetycam.detector")
det = dt.Detector(E / "helmet_v0.3_640_int8.engine", conf=0.35, classes=[0, 1, 2])
dets = det.detect(frame)     # 출력 모양을 보고 decode_raw (+ NMS) 를 자동으로 고름
print(det.end2end)           # (…, 6) 이면 True (NMS-free)
```

**연결**
- [YE D1·3교시 모델의 출력 읽기: 두 개의 헤드](#/ye/1/3) — 점수 거르기 → NMS 를 Ultralytics 출력으로 손으로 해 본 곳
- [YE D5·3교시 INT8 엔진](#/ye/5/3) — (1, 7, 8400) 출력이 나온 이유
- [YE D5·7교시 벤치마크 원칙](#/ye/5/7) — 세 엔진을 프로파일로 고르는 단계

**연관 문제**

### 6교시 · 입력 크기 · 전원 모드 — FPS/W · 10분 발열

**키워드**: `계산량 ∝ 넓이`, `(imgsz ÷ 640)²`, `nvpmodel`, `FPS/W`, `VDD_IN`, `tegrastats`, `쓰로틀링`, `soak_summary`

**개요**: YOLO 의 계산은 대부분 사진의 넓이에 비례해 한 변만 조금 줄여도 계산은 제곱으로 준다 — 대신 작은 물체(사람 머리)를 놓치기 쉽다. 현장에서는 "가장 빠른 것" 보다 "1 와트로 몇 장을 보나(FPS/W)" 가 중요할 수 있어 전원 모드 × 입력 크기를 재고, 10분 연속으로 돌려 온도 · 클럭 · FPS 추이를 본다.

**한눈에 보기**
입력 크기는 제곱으로, 평가는 FPS/W 와 10분으로
> 480 = (480 ÷ 640)² = 0.56 배 계산 · FPS/W = FPS ÷ (VDD_IN mW ÷ 1000) · 처음 1분만 믿으면 안 된다 (쓰로틀링)
- **예** → 640 = 1.00 · 480 = 0.56 · 320 = 0.25 (넓이 비율)
- **예** → FPS 60 · VDD_IN 12000 mW (= 12 W) → 60 ÷ 12 = 5.0 FPS/W
- **전원 모드** → 15W (`sudo nvpmodel -m 0`) · MAXN_SUPER (`sudo nvpmodel -m 2`)
- **측정 단위** → 칸마다 30초 탐지만 돌리며 FPS 1초마다 + `tegrastats` 의 VDD_IN (보드 전체 전력)
- **⚠ 끝나면 MAXN_SUPER 로 되돌린다** (`sudo nvpmodel -m 2`) · 실제 FPS 는 엔진 바깥 시간 때문에 0.56 배 계산만큼 늘지 않는다

**핵심 용어**
- **FPS/W**: 전력 1 W 당 처리 장 수 — 전력 · 발열이 제한된 곳의 기준
- **nvpmodel**: Jetson 전원 모드를 바꾸는 명령 (`-q` 로 현재 모드)
- **VDD_IN**: `tegrastats` 가 알려 주는 보드 전체 입력 전력 (mW)
- **쓰로틀링(throttling)**: 뜨거워지면 클럭이 내려가 느려지는 것 (Day 4)
- **soak 테스트**: 오래 연속 실행해 안정성을 보는 시험

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `nvpmodel` | `sudo nvpmodel -m 0` · `sudo nvpmodel -q` | 전원 모드 바꾸기 · 확인 (명령) |
| `record_during()` | `record_during(cmd, interval_ms=1000, cwd=None)` | 명령이 도는 동안 `tegrastats` 를 기록 → 표 (`time` 열 = 절대 시각) |
| `soak_summary()` | `soak_summary(pw, fps, every=60)` | 전력 기록 + FPS 기록 → 60초 구간 표 + 처음 대비 마지막 FPS 변화 % |

**핵심 내용**

#### 입력 크기 = 제곱
> 계산 ∝ 넓이 = 가로 × 세로 — 한 변 0.75 배 → 넓이 약 0.56 배
| imgsz | 넓이 비율 (640 = 1) | 이론 계산량 | 작은 물체 |
|---|---|---|---|
| 640 | 1.00 | 기준 | 가장 잘 보임 |
| 480 | 0.56 | 약 절반 | 조금 놓침 |
| 320 | 0.25 | 1/4 | 많이 놓침 |
- **그래서** → 속도 대 놓침의 저울질 — 특히 head(미착용)는 작아서 먼저 놓친다
- ⚠ 실제 FPS 는 이론만큼 늘지 않는다 — 전처리 · 후처리 · 복사는 입력 크기와 상관없이 든다 (4교시)

#### FPS/W — 전원 모드 × 입력 크기
> 콘센트 전원 · 가장 빠르게는 FPS, 배터리 · 태양광 · 여러 대는 FPS/W
- **칸** → 15W · MAXN_SUPER × 640 · 480 (FP16) = 4칸, `tools/soak.py` 가 FPS 를 `outputs/soak_<모드>_<크기>.csv` 에
- **연습 숫자** → (15W · 38 FPS · 7000 mW) = 5.4 FPS/W vs (MAXN · 60 FPS · 12000 mW) = 5.0 FPS/W → FPS 는 낮아도 15W 가 알뜰 (교안 연습 예시 값)
- **480 엔진** → `python3 -m tools.build_engine --precision fp16 --imgsz 480` (처음 한 번만, 480 ONNX)
- ⚠ mW → W 는 `÷ 1000` (VDD_IN 은 mW)

#### 10분 연속 — 처음 1분만 믿으면 안 된다
> 뜨거워지면 클럭이 내려 FPS 가 떨어진다 — 현장에서 10분 뒤에도 목표를 맞는지 본다
- **기록 두 개** → `soak` 가 FPS 를 1초마다, `record_during` 이 tegrastats 를 1초마다 — 시작 시각이 달라 **같은 기준 시각(t0)으로 60초 구간 번호(win)를 붙여** 합침
- **읽는 법** → 온도 서서히 오르다 평평 (열이 빠지는 속도 = 생기는 속도) · `gpu_mhz` 가 내려가면 쓰로틀링이고 FPS 도 함께 내려감
- **마지막 줄** → 처음 1분 대비 마지막 1분 FPS 변화 % — 0 에 가까우면 냉각 충분, 크게 음수면 쓰로틀링 → 프로파일은 이 값을 믿고 고른다
- **예** (함수 시험용 가짜 기록) → FPS 60 → 57 → 54 이면 변화 −10.0 %, 첫 구간 FPS/W = 60 ÷ 12 = 5.0
- ⚠ 시험용 가짜 기록은 진짜 측정이 아니다

**기본 사용형태**
```bash
cd ~/work/safetycam-edge
python3 -m tools.soak --engine models/helmet_v0.3_640_fp16.engine --seconds 30 --out outputs/soak.csv
sudo nvpmodel -q          # 현재 전원 모드 (끝나면 MAXN_SUPER 로 되돌리기: sudo nvpmodel -m 2)
```

**연결**
- [YE D5·4교시 trtexec 로 들여다보기](#/ye/5/4) — 입력 크기와 상관없는 엔진 바깥 시간
- [YE D5·7교시 벤치마크 원칙](#/ye/5/7) — 입력 크기 · 정밀도를 묶어 프로파일로
- [YE D6·2교시 ByteTrack — 낮은 점수 · 잠깐 사라짐 견디기](#/ye/6/2) — 낮은 FPS 는 이웃 IoU 를 줄여 추적이 위태로워짐 (그래서 balanced ≥ 15 FPS)

**연관 문제**

### 7교시 · 벤치마크 원칙 · 성능 프로파일 → v0.5 완성

**키워드**: `warm-up · 100번 · mean · p50 · p95`, `모델만 vs 파이프라인`, `accurate · balanced · fast`, `--profile`, `pick_profiles`, `summarize`

**개요**: 같은 엔진도 잴 때마다 숫자가 조금씩 다르다. warm-up 으로 첫 장을 버리고 100번 반복해 평균 · 중앙값 · p95 로 요약하고 조건(전원 모드 · 영상 · imgsz)을 함께 적는다. 엔진끼리 비교할 때는 "모델만", 현장 FPS 는 "파이프라인(읽기 → detect → 그리기)" 으로 잰다. "얼마나 빨라야 충분한가" 를 요구사항으로 먼저 정하고, 측정표에서 프로파일 세 개를 골라 `config.yaml` 에 적어 `--profile` 로 바꿔 실행한다.

**한눈에 보기**
제대로 재기 + 요구사항으로 프로파일 고르기
> warm-up → 100번 → mean(FPS 계산) · p50(보통) · p95(가끔 느린 정도) — 프로파일은 **파이프라인 FPS** 로 고른다
- **FPS** → `1000 ÷ 평균 ms` · p95 가 예산(30 FPS 면 33.3 ms)을 넘으면 drop 이 생김
- **예** → `summarize([10, 11, 12, 13, 50])` → n 5 · mean 19.2 · p50 12.0 · p95 42.6 · fps 52.1 (평균은 튀는 50 에 끌려가고 중앙값은 12)
- **accurate** → FP32 · 640 대비 mAP50-95 손실 ≤ 0.005 중 가장 빠른 것 (사고 조사 · 녹화 분석)
- **balanced** → 손실 ≤ 0.02 그리고 파이프라인 FPS ≥ 15 중 가장 빠른 것 (현장 기본값)
- **fast** → 파이프라인 FPS 가 가장 높은 것 (카메라 여러 대 · 저전력)
- **⚠ 어떤 엔진이 어느 프로파일이 될지는 내 보드의 측정이 정한다** — 옆 사람과 달라도 됨

**핵심 용어**
- **warm-up**: 첫 몇 장은 준비 일 때문에 크게 나와 버리는 것
- **p50 · p95**: 중앙값 · 100번 중 95번째 값 (20번에 1번은 이보다 느림)
- **모델만 (`bench_model`)**: 미리 읽어 둔 프레임으로 `detect()` 만 — 엔진 · 정밀도 · imgsz 비교
- **파이프라인 (`bench_pipeline`)**: 읽기(디코딩) → detect → 그리기 — 사용자가 겪는 FPS
- **프로파일(profile)**: 현장 요구사항별 엔진 구성 (정밀도 · imgsz) 묶음 — `config.yaml` 의 `profiles`
- **모델 카드 배포 구성 절**: `MODEL_CARD.md` 에 프로파일별 엔진 · 정밀도 · 정확도 · FPS 를 적은 표

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `summarize()` | `summarize(ms)` | ms 목록 → `{n, mean_ms, p50_ms, p95_ms, fps}` (ms 2 자리 · fps 1 자리, 보통 숫자) |
| `pick_profiles()` | `pick_profiles(table, min_fps=15.0, max_drop_accurate=0.005, max_drop_balanced=0.02)` | 측정표에서 accurate · balanced · fast 엔진 고르기 |
| `np.percentile()` | `np.percentile(ms, 95)` | 백분위수 — 두 번째 인자는 0 ~ 100 (0.95 아님) |

**핵심 내용**

#### 제대로 재는 원칙
> 한 번 재면 우연이 섞이고, 평균만 보면 가끔 튀는 프레임이 숨는다
| 함정 | 결과 | 원칙 |
|---|---|---|
| 첫 장을 잰다 | 준비 일로 크게 나옴 | warm-up 몇 장 버림 |
| 한두 번만 잰다 | 우연이 섞임 | 100번 반복 |
| 평균만 본다 | 끊김이 숨음 | p95 를 함께 |
| 조건을 안 적는다 | 내일 다시 재면 다른 숫자 | 전원 모드 · 영상 · imgsz 함께 기록 |
- **평균** → FPS 계산 (`1000 ÷ 평균`) / **중앙값(p50)** → "보통" / **p95** → 실시간 예산과 비교
- ⚠ 평균 FPS 가 충분해도 p95 가 33.3 ms 를 넘으면 drop 이 생긴다

#### 모델만 vs 파이프라인
> 엔진끼리 비교는 모델만, 현장 FPS 는 파이프라인 — 프로파일은 사용자가 겪는 파이프라인으로 고른다
| 측정 | 재는 구간 | 쓰임 |
|---|---|---|
| 모델만 | `detect()` 만 | 엔진 · 정밀도 · imgsz 비교 |
| 파이프라인 | 읽기 → detect → 그리기 | 사용자가 겪는 FPS |
- **관계** → 같은 엔진이면 pipeline 의 fps < model 의 fps (디코딩 · 그리기가 더해짐)
- **한 번에** → `python3 -m tools.eval_engines docs/precision_all.csv $ENG` (정확도) + `python3 -m tools.bench <영상> $ENG` (속도) → `docs/bench_v05.csv`
- ⚠ 전원 모드부터 확인 (`sudo nvpmodel -q`) — 모드가 다르면 숫자를 비교할 수 없다

#### 요구사항 → 프로파일 → v0.5 완성
> "얼마나 빨라야 충분한가" 를 먼저 정하고 측정표에서 고른다 — 하나만 고르지 않고 세 가지를 config 에 적어 둠
- **config** → `profile: balanced`(기본) + `profiles: {accurate, balanced, fast}` 각 {`model_path`, `precision`, `imgsz`}
- **실행** → `python3 -m safetycam.app --config config.yaml --profile fast` — 프로파일 값이 config 의 `detector` 칸을 덮어씀 (`conf` 처럼 프로파일에 없는 값은 그대로)
- **화면** → 왼쪽 위에 `프로파일 · 정밀도 · imgsz · FPS · drop`, 저장 영상 이름에 프로파일이 붙음
- **v0.5 의 핵심** → 같은 제품을 config 한 단어(`--profile`)로 속도 ↔ 정확도 전환
- ⚠ accurate 는 가장 느려 realtime 에서 drop 이 가장 많을 수 있고, fast 는 FPS 가 가장 높고 drop 이 가장 적다

**기본 사용형태**
```bash
cd ~/work/safetycam-edge
for p in accurate balanced fast; do python3 -m safetycam.app --config config.yaml --profile $p | tail -1; done
```

**연결**
- [YE D5·4교시 trtexec 로 들여다보기](#/ye/5/4) — 모델만(엔진) 대 제품 시간 차이
- [YE D5·5교시 두 가지 출력](#/ye/5/5) — INT8 의 head 손실이 프로파일 배치를 정함
- [YE D6·7교시 한 바퀴로 묶기 → v0.6 완성](#/ye/6/7) — 오늘 고른 프로파일이 v0.6 에서 그대로 쓰인다

**연관 문제**

### 8교시 · 복습 — 워크시트 · 애니메이션 · 점검 · zip 보관

**키워드**: `셀프 체크`, `ye.py status`, `ye.py zip`, `v0.5`, `성능 프로파일`

**개요**: 오늘 만든 파일을 `python3 ye.py status` 로 점검하고 `python3 ye.py zip` 으로 `safetycam-edge_v0.5.zip` 에 보관한다. 오늘의 한 줄 요약: 엔진을 만들고(정밀도 · 크기 · 출력 방식) → 재고(같은 평가기 · trtexec · 파이프라인) → 요구사항으로 프로파일 세 개를 골랐다.

**한눈에 보기**
v0.5 = 엔진 손잡이 → 측정 → 프로파일
> FP16 이 기본 선택 · INT8 은 head 손실을 확인한 뒤 fast · 입력 크기 · 전원 모드는 FPS/W 와 10분 연속으로 · 최종은 `--profile` 로 전환
- **1교시** → 파이썬 Builder · 엔진 이름 · 캐시(`precision`)
- **2 · 3교시** → FP16 (정확도 그대로 · 빠름) · INT8 (눈금 · 보정기 · one-to-many)
- **4교시** → trtexec 요약 세 줄 vs 제품 `detect_ms`
- **5교시** → 두 출력 · `decode_raw` · INT8 클래스별 손실
- **6 · 7교시** → 입력 크기의 제곱 · FPS/W · warm-up · p95 · 프로파일

**핵심 용어**
- **셀프 체크**: 교시별 "~할 수 있다" 7개 점검 — 1교시 Builder 순서부터 7교시 프로파일 전환까지

**핵심 내용**

#### 하루 복습 체크
> 교시별 한 문장 — 막히는 항목은 그 교시로 돌아간다
- **1 · 2 · 3교시** → Builder 순서 · 이름 · 캐시 / FP16 이 빠른 이유 · 같은 조건 mAP / 눈금 · 보정 · `get_batch`
- **4 · 5교시** → Throughput · Latency · GPU Compute 와 `detect_ms` 구별 / 두 출력 · 클래스별 NMS · 공정한 INT8 손실
- **6 · 7교시** → 제곱 효과 · FPS/W · 쓰로틀링 요약 / warm-up · p95 · 프로파일 3개 · `--profile`
- ⚠ 내일 (Day 6) v0.6 추적 · 규칙 — 오늘 고른 프로파일이 쓰이고, FPS 가 낮으면 ID 가 자주 바뀐다

**기본 사용형태**
```bash
cd ~/work/YE-day5
python3 ye.py status     # 오늘 만든 것 점검 (✅ / ❌)
python3 ye.py zip        # 저장소를 safetycam-edge_v0.5.zip 으로 보관
```

**연결**
- [YE D5·7교시 벤치마크 원칙 · 프로파일](#/ye/5/7) — 복습의 출발점
- [YE D6·2교시 ByteTrack — 낮은 점수 · 잠깐 사라짐 견디기](#/ye/6/2) — 내일: 프로파일의 FPS 가 추적에 왜 중요한가

**연관 문제**
