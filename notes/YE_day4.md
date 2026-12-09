## Day 4 — 보드로 옮기고 카메라처럼 흘려보내기: SafetyCam Edge v0.4

### 1교시 · Orin Nano 플랫폼 — 보드를 알고 버전을 기록하기

**키워드**: `통합 메모리 (8 GB)`, `JetPack · L4T`, `CUDA · cuDNN · TensorRT 층`, `docs/DEVICE.md`, `parse_l4t`

**개요**: Day 1 ~ 3 은 Colab(T4)에서 했다. 오늘부터는 Jetson Orin Nano 보드다. Colab 은 GPU 가 따로 꽂힌 컴퓨터라 사진을 GPU 로 **복사**해야 했지만, 보드는 CPU · GPU 가 한 칩(SoC) 안에서 메모리 8 GB 를 **같이** 쓴다. 그래서 큰 모델은 금방 자리가 모자라고, 보드용 기본 모델이 가장 작은 YOLO26n 이다. 또 엔진은 TensorRT 버전에 묶이므로 **보드 버전을 파일로 기록**해 둔다.

**한눈에 보기**
보드 = 한 칩 · 메모리 공유 / 소프트웨어 = JetPack 의 층
> L4T(리눅스) → CUDA → cuDNN → TensorRT 순으로 쌓인 묶음이 JetPack — 층마다 버전이 있어서 `docs/DEVICE.md` 로 기록해 둔다
- **우리 보드** → L4T 36.4.4 = JetPack 6.2.1 · CUDA 12.6 · TensorRT 10.3 · 전원 모드 MAXN_SUPER
- **CPU 6코어** → 영상 읽기 · 그리기 · 저장 / **GPU(CUDA 1024 · Tensor 32)** → YOLO 추론
- **1080p 30 FPS** → 1초 6,220만 픽셀 · 768×432 10 FPS(3.3백만)의 약 19배 → 카메라 해상도 · FPS 는 필요한 만큼만
- **⚠ 수업 중 `sudo apt upgrade` 금지** — 보드마다 TensorRT 버전이 갈라져 옆 사람과 결과가 달라진다

**핵심 용어**
- **SoC(System on Chip)**: CPU · GPU · 영상 디코더가 한 칩 안에 든 것 — Jetson 이 이 구조
- **통합 메모리(unified memory)**: CPU 와 GPU 가 같은 메모리 8 GB 를 나눠 씀 (한 책상을 둘이 쓰기 — 서류를 건넬 필요는 없지만 자리는 좁다)
- **JetPack**: 보드용 소프트웨어 묶음 — L4T(Jetson Linux) · CUDA · cuDNN · TensorRT
- **L4T**: 리눅스 + 드라이버 — L4T 36.4.4 가 JetPack 6.2.1 과 짝
- **NVDEC**: 압축 영상(H.264 · H.265)을 푸는 전용 회로 (이 과정은 CPU · OpenCV 로 풂)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `parse_l4t()` | `parse_l4t(text)` | `/etc/nv_tegra_release` 첫 줄 → `"36.4.4"` (못 찾으면 `"unknown"`) |
| `collect()` | `collect()` | 보드에서 버전 정보를 모아 dict 로 (Jetson 이 아니면 대부분 unknown) |
| `write_device_md()` | `write_device_md(info, path)` | dict → 마크다운 표 `docs/DEVICE.md` 로 저장 |

**핵심 내용**

#### Jetson 의 구조 — 통합 메모리
> CPU · GPU · 디코더가 한 칩에 있고 메모리 8 GB 를 공유한다 — 복사는 줄지만 자리는 좁다
- **Colab T4 와 다른 점** → T4 는 따로 꽂힌 카드(메모리도 따로, 사진을 복사) / Jetson 은 한 칩(메모리 공유)
- **그래서** → OS · 모델 · 영상 프레임이 8 GB 안에 같이 들어가야 해서 가장 작은 YOLO26n 이 기본
- **예** → 영상이 보드에 주는 일: classroom_1080p 1920×1080 30 FPS = 62.2백만 픽셀/초 · worker_cam 1280×720 30 FPS = 27.6 · hallway_walk 768×432 10 FPS = 3.3
- ⚠ 어차피 YOLO 는 640 × 640 으로 줄여 넣는다(letterbox, Day 1) — 1080p 의 디테일 대부분은 버려지고 디코딩 일만 는다

#### JetPack 과 버전 확인
> 아래층(L4T)이 있어야 위층(CUDA → cuDNN → TensorRT)이 선다 — 엔진은 만든 TensorRT 버전에 묶인다
| 층 | 우리 보드 | 하는 일 |
|---|---|---|
| L4T (Jetson Linux) | 36.4.4 (Ubuntu 22.04) | 커널 · GPU 드라이버 — JetPack 6.2.1 과 짝 |
| CUDA | 12.6 | GPU 에 계산을 시키는 기본 도구 |
| cuDNN | 9.3 | 합성곱 같은 딥러닝 계산 모음 |
| TensorRT | 10.3 | 모델을 이 GPU 전용 엔진으로 바꿔 실행 (3교시) |
- **확인 명령** → `head -1 /etc/nv_tegra_release`(L4T) · `dpkg-query -W -f='TensorRT ${Version}\n' tensorrt` · `nvcc --version`(CUDA) · `sudo nvpmodel -q`(전원 모드)
- **'Super'** → 같은 보드에 JetPack 6.2 의 새 전원 설정으로 클럭 상한을 올린 것 (NVIDIA 발표: AI 40 → 67 TOPS · 메모리 대역폭 68 → 102 GB/s · CPU 1.5 → 1.7 GHz)
- ⚠ 보드 이름이 `Engineering Reference Developer Kit Super` 로 나와도 정상

#### 버전을 파일로 — DEVICE.md
> "어제는 되던 게 오늘은 안 된다" 의 첫 단서는 그때 버전 — 화면에 찍고 말지 않고 제품 폴더 안 파일로 남긴다
- **parse_l4t** → `R36 (release), REVISION: 4.4` → `"36.4.4"` → `JETPACK` 표 `{"36.4.4": "6.2.1"}` 로 JetPack 번호를 찾음
- **collect** → 보드 · L4T · JetPack · CUDA · TensorRT · cuDNN · 전원 모드 · Python TensorRT · OpenCV 를 dict 로
- **write_device_md** → `| 항목 | 값 |` 표 머리 → 항목마다 한 줄 → 폴더 만들고 저장 (직접 구현 1-1)
- ⚠ 못 찾은 값은 `unknown` — Jetson 이 아닌 PC 에서 돌리면 대부분 unknown 이 나온다

**기본 사용형태**
```python
di = load("tools.device_info")                 # 제품 폴더의 tools/device_info.py
info = di.collect()                            # {"L4T": "36.4.4", "JetPack": "6.2.1", …}
di.write_device_md(info, PROJ / "docs" / "DEVICE.md")
```

**연결**
- [YE D3·6교시 ONNX 로 내보내고 결과 비교](#/ye/3/6) — 이 ONNX 가 오늘 보드에서 엔진이 된다
- [YE D4·3교시 첫 TensorRT 엔진](#/ye/4/3) — 엔진이 TensorRT 버전에 묶이는 이유가 이 교시의 버전 기록

**연관 문제**

### 2교시 · 모니터링 · 전원 모드 — 보드가 얼마나 일하는지 보기

**키워드**: `jtop`, `tegrastats`, `nvpmodel · jetson_clocks`, `MAXN_SUPER`, `쓰로틀링`, `parse_line`

**개요**: 3교시부터 GPU 로 탐지를 돌린다. 그때 GPU 가 **정말 일하는지 · 너무 뜨겁지 않은지** 를 볼 계기판이 필요하다. `jtop` 은 눈으로 보는 계기판, `tegrastats` 는 1초마다 숫자 한 줄을 찍어 주므로 **기록**이 남는다. 같은 보드도 전원 모드에 따라 GPU 상한이 달라서, 측정은 모두 **MAXN SUPER** 에서 하고 모드를 같이 적는다.

**한눈에 보기**
눈으로 = jtop · 기록으로 = tegrastats · 측정 조건 = 전원 모드
> FPS 는 "전원 모드 · 온도와 함께" 적어야 비교가 된다 — 처음 1분과 10분 뒤가 다를 수 있다 (쓰로틀링)
- **전원 모드** → 15W(번호 0) · 25W(1) · MAXN SUPER(2, 상한 없음 — 수업의 측정 기준)
- **tegrastats 한 줄** → `RAM`(메모리) · `GR3D_FREQ`(GPU % @ MHz) · `gpu@…C`·`tj@…C`(온도) · `VDD_IN`(보드 전체 전력 mW)
- **예 (예제 2-A)** → idle 10초 vs 탐지 25초 기록 → 탐지 중에 GPU 사용률 · 전력이 오른다 (값은 보드마다 다름)
- **⚠ `sudo` 명령은 파이썬 안에서 부르지 않는다** — 비밀번호를 입력할 곳이 없어 멈춘다 → PuTTY 에서 직접

**핵심 용어**
- **jtop**: 터미널 계기판 — `1 ALL`(CPU · GPU · 메모리 · 온도 · 전력) · `2 GPU`. 끝낼 때 `q`
- **tegrastats**: 1초(`--interval 1000`)마다 한 줄 숫자를 찍는 명령 — 줄을 읽어 CSV 로 만들 수 있다
- **nvpmodel**: 전원 모드(CPU · GPU · 메모리 클럭 **상한**)를 정함 — 재부팅해도 유지
- **jetson_clocks**: 지금 모드의 상한에 클럭을 **고정** — 재부팅하면 풀림, 측정 직전에만
- **쓰로틀링(throttling)**: 칩이 뜨거우면 스스로 클럭을 낮춰 느려지는 것

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `jtop` | `jtop` | 보드 계기판 (CPU · GPU · 메모리 · 온도 · 전력) |
| `tegrastats` | `tegrastats --interval 1000` | 1초마다 상태 한 줄 |
| `nvpmodel -q` | `sudo nvpmodel -q` / `-m <번호>` | 전원 모드 확인 · 바꾸기 |
| `parse_line()` | `parse_line(line)` | tegrastats 한 줄 → `{ram · gpu_pct · gpu_mhz · temp_max_c · vdd_in_mw}` |
| `record()` | `record(seconds=10, interval_ms=500)` | tegrastats 를 일정 시간 돌려 표(DataFrame)로 |

**핵심 내용**

#### 전원 모드와 쓰로틀링
> 전원 모드 = GPU · CPU 클럭의 **상한** — 모드가 다르면 FPS 를 비교할 수 없다
- **측정 기준** → MAXN SUPER(2번). `nvpmodel -q` 출력의 첫 줄 이름 · 둘째 줄 번호 (`NV Power Mode: MAXN_SUPER` / `2`)
- **모드 바꾸기** → `sudo nvpmodel -m 0`(15W)로 낮추면 `gpu_mhz` 상한이 낮아진 것이 보인다 → 끝나면 `-m 2` 로 되돌림
- **쓰로틀링** → 처음 1분은 시원해서 빠르고, 10분 연속이면 온도 ↑ → 클럭 ↓ → FPS 가 서서히 떨어짐 (Day 5 6교시에서 10분 측정)
- ⚠ `jetson_clocks` 는 일이 없어도 전기 · 열이 늘어난다 — 측정 직전에만

#### tegrastats 한 줄 읽기
> 긴 한 줄에서 필요한 숫자만 꺼낸다 — 정규식으로 RAM · GPU · 온도 · 전력
- **RAM** → `RAM 사용/전체MB` (전체 약 7.6 GB 로 보임 — 일부는 장치가 예약)
- **GPU** → `GR3D_FREQ 0%@318`(쉬는 중) · `GR3D_FREQ 99%@[1098,1098]`(일하는 중) — 두 모양 모두 읽어야 함
- **온도** → `이름@숫자C` 를 모두 찾아 **가장 높은 값** (`tj` 가 칩에서 가장 뜨거운 곳, `PMIC` 는 고정값이라 뺌)
- **전력** → `VDD_IN 현재mW/평균mW` — 보드 전체 입력 전력
- ⚠ 값이 없는 줄(필드 누락)도 있으니 `None` 으로 받아 둔다

#### idle 과 탐지 중 비교 (예제 2-A)
> "GPU 가 일하는가" 의 증거 — 아무 일 없을 때(idle)와 탐지가 도는 동안을 같은 표에 담아 평균을 비교
- **방법** → `record(10)` = idle → 탐지를 뒤에서 돌리고(`start_new_session=True`) `record(25)` → `os.killpg` 로 끔 → `docs/power_MAXN_SUPER.csv`
- **읽는 법** → idle 의 `gpu_pct` ≈ 0 · 탐지 중 `gpu_pct` · `vdd_in_mw` ↑ · `temp_max_c` 는 천천히 ↑ (짧은 측정은 실제보다 좋게 나옴)
- ⚠ 탐지 부하는 수업 준비의 `~/trt_lab/detect_video.py` 와 `helmet_fp16.engine` 이 있어야 한다

**기본 사용형태**
```bash
sudo nvpmodel -q                      # 지금 모드 (MAXN_SUPER · 2)
timeout 3 tegrastats --interval 1000  # 1초마다 한 줄, 3초 뒤 멈춤
```
```python
pl = load("tools.power_log")
idle = pl.record(seconds=10)          # t · gpu_pct · gpu_mhz · temp_max_c · vdd_in_mw · ram_used_mb …
```

**연결**
- [YE D4·1교시 Orin Nano 플랫폼](#/ye/4/1) — 측정할 보드의 구성과 전원 모드 기록(DEVICE.md)
- [YE D5·6교시 입력 크기 · 전원 모드](#/ye/5/6) — 전원 모드별 FPS/W · 10분 발열 측정

**연관 문제**

### 3교시 · 첫 TensorRT 엔진 — ONNX 를 이 보드 전용으로 바꾸기

**키워드**: `ONNX vs 엔진`, `trtexec`, `Throughput · Latency`, `H2D → 실행 → D2H → 동기화`, `images · output0`, `TRTModel`

**개요**: ONNX 는 어디서나 읽히는 **설계도**지만 어디서도 가장 빠르지는 않다. TensorRT 는 ONNX 를 받아 **이 보드의 GPU 에서 가장 빠르게** 돌도록 다시 짜서 `.engine` 파일로 저장한다. 빌드는 몇 분 걸리지만 한 번 만들면 매번 빨리 돈다. 대신 엔진은 **이 GPU · 이 TensorRT 버전 · 이 입력 크기**에서만 쓸 수 있다.

**한눈에 보기**
ONNX(설계도) → trtexec(빌드) → engine(이 보드 전용 실행 파일)
> 엔진 한 번 실행 = ① 입력 CPU → GPU 복사 → ② 실행 → ③ 출력 GPU → CPU 복사 → ④ 끝날 때까지 기다리기
- **입력** → `images` = (1, 3, 640, 640) float32 · RGB · 값 0 ~ 1
- **출력** → `output0` = (1, 300, 6) — 상자 최대 300개, 한 줄 = `[x1, y1, x2, y2, 점수, 클래스]`
- **trtexec** → `--onnx=… --saveEngine=…` 한 줄로 만들고 속도(Throughput · Latency)까지 잼
- **⚠ 엔진은 만든 보드 전용** — 옆 사람 엔진 파일을 복사해 쓰지 말고 각자 만든다

**핵심 용어**
- **엔진(engine)**: ONNX 를 이 GPU 에 맞게 다시 짜 저장한 파일 (레시피 → 우리 주방에 맞춘 작업표)
- **층 합치기(layer fusion)**: Conv + BN + 활성화를 한 번의 GPU 계산으로 → 메모리 왕복 감소
- **커널 고르기(auto-tuning)**: 같은 계산도 여러 방법을 실제로 돌려 보고 가장 빠른 것 선택
- **직렬화(serialize)**: 찾은 결과를 `.engine` 파일로 저장 — 다음부터는 불러오기만
- **비동기(Async)**: "시켜만 두고 바로 돌아옴" — GPU 작업 줄(stream)에 세워 두기만 함
- **stream**: GPU 의 작업 줄 — 복사 · 실행이 이 줄에 순서대로 쌓인다

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `trtexec` | `trtexec --onnx=… --saveEngine=…` | ONNX → 엔진 빌드 + 속도 측정 |
| `TRTModel()` | `TRTModel(engine_path)` | 엔진을 읽고 GPU 메모리 · 작업 줄을 한 번만 준비 |
| `TRTModel.__call__()` | `model(x)` | 입력 배열 → 출력 배열 목록 (복사 → 실행 → 복사 → 기다리기) |
| `cudaMemcpyAsync()` | `cudaMemcpyAsync(dst, src, nbytes, 방향, stream)` | CPU ↔ GPU 복사를 작업 줄에 세움 (H2D = 1 · D2H = 2) |
| `ctx.execute_async_v3()` | `ctx.execute_async_v3(stream)` | 엔진 실행을 작업 줄에 세움 (실패하면 False) |
| `cudaStreamSynchronize()` | `cudaStreamSynchronize(stream)` | 작업 줄이 끝날 때까지 기다림 |

**핵심 내용**

#### 엔진 — ONNX 를 이 GPU 전용으로 다시 짠 것
> 엔진 = ONNX 를 이 GPU · 이 TensorRT 버전 · 이 입력 크기에 맞게 최적화해 저장한 파일 — 빌드는 느리고(몇 분) 실행은 빠르다
| | .onnx (설계도) | .engine (TensorRT) |
|---|---|---|
| 만드는 곳 | Colab (Day 3) | 이 보드 (오늘) |
| 쓸 수 있는 곳 | 어디서나 | 이 GPU · 이 TensorRT 버전 · 이 입력 크기 |
- **빌더가 하는 일** → 층 합치기 · 커널 고르기 · 정밀도 정하기(오늘은 기본 FP32, Day 5 에 FP16 · INT8) · 결과 저장
- **빌드 시간 적어 두기** → 7교시 "엔진을 다시 만들지 않는 규칙" 이 필요한 이유
- ⚠ 모델을 새로 학습했거나 입력 크기 · TensorRT 를 바꾸면 옛 엔진은 맞지 않는다

#### trtexec — 한 줄로 엔진 만들기
> 파이썬 코드 없이 `trtexec` 한 줄이 엔진을 만들고 속도까지 잰다
- **명령** → `trtexec --onnx=deploy/helmet_v0.3.onnx --saveEngine=models/helmet_v0.3.engine` (경로 `/usr/src/tensorrt/bin/trtexec`)
- **로그 읽기** → `&&&& PASSED` = 성공 · `Throughput: … qps` = 1초에 추론 몇 번 · `Latency: mean = … ms` = 한 번 걸린 평균 · `real …m…s` = 빌드 시간
- **보관** → `2>&1 | tee outputs/trtexec_fp32.log | tail -n 4` 로 긴 로그는 파일에, 화면에는 마지막 4줄
- ⚠ trtexec 숫자는 **추론만** — 전처리 · 그리기 · 저장이 빠져 있어 제품 FPS 는 이보다 낮다 (6교시에 직접 잼)

#### 파이썬에서 엔진 실행 — 복사 · 실행 · 복사 · 기다리기
> 프레임마다 같은 네 단계 — ④ 를 빼면 이전 결과나 0 이 나온다
- **준비(처음 한 번)** → `deserialize_cuda_engine` 으로 엔진 읽기 · `cudaMalloc` 으로 GPU 메모리 · `set_tensor_address` 로 주소 알려 주기
- **① 입력 복사** → `cudaMemcpyAsync(…, H2D, stream)` — 받는 곳(GPU)이 먼저
- **② 실행** → `ctx.execute_async_v3(stream)`, **③ 출력 복사** → `cudaMemcpyAsync(…, D2H, stream)`
- **④ 기다림** → `cudaStreamSynchronize(stream)` 뒤에야 결과를 읽을 수 있다
- ⚠ 출력 300줄은 늘 300칸 채워 나온다 — 대부분 점수가 0 에 가깝다. YOLO26 은 NMS-free 로 내보냈으므로(Day 3) 점수 높은 줄만 고르면 된다 (6교시 후처리)

**기본 사용형태**
```bash
cd ~/work/safetycam-edge
trtexec --onnx=deploy/helmet_v0.3.onnx --saveEngine=models/helmet_v0.3.engine 2>&1 | tee outputs/trtexec_fp32.log | tail -n 4
grep -E "Throughput|Latency: min|GPU Compute Time: min" outputs/trtexec_fp32.log
python3 -m safetycam.trt_runtime models/helmet_v0.3.engine     # 입출력 모양 + 추론 시간
```
```python
model = rt.TRTModel(PROJ / "models" / "helmet_v0.3.engine")
out = model(blob)[0][0]            # blob (1, 3, 640, 640) → (300, 6)
```

**연결**
- [YE D1·3교시 모델의 출력 읽기](#/ye/1/3) — 출력 (1, 300, 6) 의 두 헤드 · NMS-free
- [YE D4·6교시 보드에서 TensorRT 탐지](#/ye/4/6) — 엔진 앞뒤 전처리 · 후처리를 붙여 Detector 로
- [YE D5·1교시 엔진 빌드 옵션](#/ye/5/1) — FP32 엔진을 FP16 · INT8 로 다시 빌드

**연관 문제**

### 4교시 · 파일을 실시간 입력으로 — 카메라처럼 흘려보내는 VideoSource

**키워드**: `파일 vs 카메라`, `예산 = 1000 ÷ FPS`, `지금 번호 = 경과 시간 × FPS`, `drop (건너뛰기)`, `grab()`, `VideoSource`

**개요**: Day 1 ~ 3 은 탐지가 느려도 영상이 천천히 재생될 뿐 한 장도 빠지지 않았다. 현장 카메라는 1초에 30장을 **정해진 박자로** 보내고 우리가 늦어도 **기다려 주지 않는다**. 파일로만 시험하면 "느려도 다 보인다" 는 착각에 빠지므로, 파일을 카메라처럼 흘려보내는 `VideoSource(realtime=True)` 를 만든다.

**한눈에 보기**
파일은 부르면 오고, 카메라는 박자마다 온다
> 지금 번호 = `int(경과 시간(초) × FPS)` — 처리가 빠르면 기다리고(`sleep`), 느리면 지나간 프레임을 건너뛴다(drop)
- **예산** → 한 프레임에 쓸 수 있는 시간 = 1000 ÷ FPS (30 FPS → 33.3 ms) — 읽기 · 탐지 · 그리기가 이 안에 끝나야 따라간다
- **건너뛸 수** → 지금 번호 − 마지막으로 준 번호 − 1 (예: 1.25초 × 30 = 37번째, 마지막이 33번이면 34 · 35 · 36 세 장)
- **예 (예제 4-A)** → 한 장당 80 ms 일하면 80 ÷ 33.3 ≈ 2.4 → 쓰인 번호가 2 ~ 3 씩 띄엄띄엄
- **⚠ 카메라가 생기면 이 입력 모듈만 바꾼다** — 탐지 · 그리기 코드는 그대로 (Day 1 의 모듈 설계)

**핵심 용어**
- **realtime 모드**: 파일을 원래 속도(FPS)로 흘려보내고 늦으면 건너뛰는 모드 — 카메라 흉내
- **예산(budget)**: 한 프레임에 쓸 수 있는 시간 (ms)
- **drop**: 늦어서 지나간 프레임을 건너뛴 것 — `dropped` 로 센다
- **grab()**: 다음 프레임을 **꺼내기만**(배열로 안 바꿈) — 건너뛸 프레임을 가볍게 넘김

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `VideoSource()` | `VideoSource(path, realtime=False, loop=False)` | 영상 파일 입력 — realtime 이면 카메라처럼 |
| `VideoSource.read()` | `ok, frame = src.read()` | 지금 나올 프레임 하나 (늦었으면 건너뜀) |
| `cap.grab()` | `cap.grab()` | 프레임을 꺼내기만 — `read()` 보다 가벼움 (건너뛸 때) |

**핵심 내용**

#### 파일과 카메라의 차이
> 파일은 `read()` 를 부르면 바로, 카메라는 1/FPS 마다 — 늦으면 그 사이 프레임은 지나가 버린다
| | 파일 (지금까지) | 카메라 (현장) |
|---|---|---|
| 프레임이 오는 때 | 부르면 바로 | 1/FPS 초마다 (30 FPS → 33.3 ms) |
| 처리가 느리면 | 천천히 재생 · 빠지는 장 없음 | 사이에 온 프레임은 지나감 |
| 결과 | FPS 가 낮아도 끝까지 됨 | 사람이 지나간 순간을 놓칠 수 있음 |
- ⚠ 파일 시험만으로는 "느려도 다 본다" — realtime 으로 놓친 장 수(`dropped`)를 봐야 현장 성능을 안다

#### 지금 몇 번째 프레임인가
> 시계만 있으면 계산된다 — 시계는 첫 `read()` 에 시작
- **식** → `target = int((now − t0) × fps)` / 건너뛸 수 = `target − index − 1`
- **빠를 때** → `target ≤ index` 면 다음 프레임 시각까지 `time.sleep((index + 1) / fps − 경과)` — 원래 속도 유지
- **늦을 때** → `grab()` 으로 건너뛰고 `dropped` 에 더함 → `read()` 로 이번 프레임
- **영상 끝** → `loop` 면 `cap.set(CAP_PROP_POS_FRAMES, 0)` 으로 되감고 시계 다시 시작 (Day 5 의 10분 발열 측정용)
- ⚠ `cap.set(POS_FRAMES, target)` 로 바로 점프하면 압축 영상은 앞쪽 기준 프레임부터 다시 풀어서 오히려 느리다 → 몇 장은 `grab()`

#### 예산과 FPS
> 처리 시간이 예산보다 길면 그만큼 건너뛴다 (빈칸 4: FPS · 프레임 수 · 예산 계산)
- **예** → worker_cam 30 FPS → 예산 33.3 ms / `cap.get(CAP_PROP_FPS)` 로 FPS, `sec = 프레임 수 ÷ fps`
- **연결** → 6교시에서 처리 시간별 버림 표로 이어짐
- ⚠ `fps` 는 `cap.get(CAP_PROP_FPS) or 30.0` — 0 이 나오는 입력에 대비

**기본 사용형태**
```python
src = vs.VideoSource(VIDEOS["worker_cam"], realtime=True)
ok, frame = src.read()            # 지금 나올 프레임 하나
print(src.index, src.dropped)     # 방금 받은 번호 · 지금까지 건너뛴 장 수
src.release()
```

**연결**
- [YE D1·6교시 영상 루프와 그리기](#/ye/1/6) — Day 1 의 파일 루프가 여기서 카메라 흉내로 바뀐다
- [YE D4·5교시 입력 소스 추상화](#/ye/4/5) — 같은 `read()` 로 폴더 · RTSP 도 읽게 맞춘다
- [YE D4·6교시 보드에서 TensorRT 탐지](#/ye/4/6) — 탐지 시간이 곧 "일하는 시간" 이 되어 dropped 가 쌓인다

**연관 문제**

### 5교시 · 입력 소스 추상화 — 파일 · 폴더 · RTSP 를 같은 모양으로

**키워드**: `인터페이스 (read · fps · dropped · release)`, `FolderSource`, `open_source`, `config source.path`, `RTSP · MediaMTX · ffmpeg`, `StreamSource (재연결)`

**개요**: 가전제품은 전기가 어디서 오든 콘센트 모양만 맞으면 된다. SafetyCam 의 탐지 · 그리기 · (Day 6) 추적도 프레임이 파일 · 폴더 · IP 카메라 어디서 오든 **같은 `read()`** 로 받게 만들어, 입력이 바뀔 때마다 제품 코드를 고치지 않게 한다. 입력은 `config.yaml` 의 `source.path` 한 줄로 고른다.

**한눈에 보기**
입력 세 가지 = 같은 겉모양
> `read() → (ok, frame)` · `fps` · `dropped` · `release()` 만 맞으면 나머지 코드는 입력 종류를 모른다
| source.path | 입력 클래스 | 끝나면 |
|---|---|---|
| `rtsp://` 로 시작 | `StreamSource` | 끊기면 다시 연결 |
| 폴더 | `FolderSource` | 다음 영상 → 마지막 다음엔 처음 (loop) |
| 그 밖 (파일) | `VideoSource` | 멈춤 또는 처음부터 (loop) |
- **고르는 곳** → `open_source(cfg)` 한 곳에서만
- **⚠ RTSP 는 `dropped` 를 0 으로 둔다** — 받는 쪽에서는 몇 장이 사라졌는지 알 수 없다

**핵심 용어**
- **인터페이스(interface)**: 클래스가 겉으로 보이는 모양 — 같으면 안이 달라도 바꿔 끼울 수 있다
- **RTSP**: IP 카메라가 영상을 내보내는 주소 방식 (`rtsp://카메라주소:8554/cam1`)
- **MediaMTX**: 받은 스트림을 나눠 주는 RTSP 서버 (방송국) / **ffmpeg**: 영상 파일을 원래 속도로 반복해 보내는 쪽 (촬영팀)
- **재연결(reconnect)**: `read()` 실패 시 닫고 잠깐 기다린 뒤 다시 여는 것 — `reconnects` 로 센다
- **타임아웃(timeout)**: 열기 · 읽기를 일정 ms 안에 포기 — 서버가 사라져도 `read()` 가 수십 초 멈추지 않게

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `FolderSource()` | `FolderSource(folder, realtime=False, loop=True)` | 폴더 안 mp4 를 이름 순서로 차례차례 |
| `FolderSource.read()` | `ok, frame = fs.read()` | 지금 파일이 끝나면 다음 파일로 넘어가 계속 읽음 |
| `StreamSource()` | `StreamSource(url, retry_sec=2.0, max_retries=5, timeout_ms=3000)` | RTSP 입력 — 끊기면 재연결 |
| `StreamSource.read()` | `ok, frame = ss.read()` | 실패하면 닫기 → 기다리기 → 다시 열기, 최대 `max_retries` 번 |
| `open_source()` | `open_source(cfg)` | config 의 `source` → 알맞은 입력 객체 |

**핵심 내용**

#### 같은 겉모양 — 인터페이스
> 파일 · 폴더 · RTSP 가 `read` · `fps` · `dropped` · `release` 를 똑같이 가지면 나머지 코드는 `read()` 만 안다
- **FolderSource** → `sorted(Path(folder).glob("*.mp4"))` 이름 순서(앞에 01 · 02 · 03) · 파일이 끝나면 `while not ok:` 로 다음 영상을 열고 `dropped_before` 에 앞 영상의 dropped 를 더함
- **예 (예제 5-A)** → `people_walk · one_by_one · street_mix` 를 `01_ · 02_ · 03_` 바로가기(`os.symlink`)로 한 폴더에 → 세 영상을 끊김 없이 이어 읽음 (합계 = 세 영상 프레임 수의 합)
- **현재 파일** → `fs.current` 로 지금 읽는 파일 이름
- ⚠ 폴더에 mp4 가 없으면 `FileNotFoundError`

#### config 한 줄로 입력 고르기
> `source.path` 글자를 보고 알맞은 클래스를 만든다 — 입력을 바꿔도 코드는 안 고친다
- **판단 순서** → `path.startswith("rtsp://")` → `Path(path).is_dir()` → 그 밖에는 파일
- **예 (예제 5-B)** → store_cam.mp4 → `VideoSource` 1280×720 · 30 FPS / playlist 폴더 → `FolderSource` 768×432 · 10 FPS (첫 영상의 크기 · FPS)
- **config** → `detector`(엔진 · imgsz · conf · classes) · `source`(path · realtime · loop) · `output`(저장)
- ⚠ 기본값이 다르다 — 폴더는 `loop=True`, 파일은 `loop=False`

#### RTSP — 샘플 영상을 IP 카메라처럼, 끊기면 다시 연결
> 카메라가 없으니 보드 안에서 똑같은 상황을 만든다 — ffmpeg(보냄) → MediaMTX(서버) → OpenCV `VideoCapture("rtsp://…")`(받음)
- **재연결 순서** → ① `read()` 실패(`ok == False`) → ② `cap.release()` + `time.sleep(retry_sec)` → ③ `cap = _open()` 다시 열어 `read()` → ④ 최대 `max_retries` 번, 성공하면 `reconnects += 1`
- **타임아웃** → `_open` 에 열기 · 읽기 타임아웃(ms)을 줘야 서버가 사라졌을 때 오래 멈추지 않는다
- **예 (교안 실행 예, 개발 PC 의 시험 서버)** → 서버가 끊긴 뒤 `read()` 한 번이 약 7초 멈췄다가(읽기 타임아웃 3초 + 1초 간격 재시도, 서버는 4초 뒤 복구) 이어짐 · `reconnects` 1
- **OpenCV 가 여는 방법** → `FFMPEG: YES` 면 FFmpeg, 아니면 `GStreamer: YES` 로 (`_open` 이 알아서 고름)
- ⚠ RTSP 는 이미 실시간이라 기다리기 · 건너뛰기를 안 한다 — 늦게 읽으면 OpenCV 안쪽 버퍼에 쌓이거나 버려진다

**기본 사용형태**
```python
src = open_source({"path": "playlist", "realtime": False})   # 폴더 → FolderSource
ok, frame = src.read()
```
```bash
cd ~/tools/mediamtx && ./mediamtx          # RTSP 서버 — 포트 8554 (창을 그대로 둔다)
python3 -c "import cv2; print(cv2.getBuildInformation())" | grep -E "FFMPEG|GStreamer"
```

**연결**
- [YE D4·4교시 파일을 실시간 입력으로](#/ye/4/4) — `VideoSource` 가 이 인터페이스의 기준
- [YE D4·6교시 보드에서 TensorRT 탐지](#/ye/4/6) — 제품 루프 `main()` 이 `open_source` 로 입력을 연다
- [YE D6·7교시 한 바퀴로 묶기](#/ye/6/7) — 추적 · 규칙도 입력 종류를 모르고 같은 `read()` 만 받는다

**연관 문제**

### 6교시 · 보드에서 TensorRT 탐지 — 전처리 · 엔진 · 후처리 · 실시간 FPS

**키워드**: `letterbox`, `preprocess · postprocess`, `좌표 되돌리기 (여백 빼고 ÷ 배율)`, `warm-up`, `run_stream`, `FPS · 버린 프레임`

**개요**: Day 1 ~ 3 에서는 Ultralytics 가 사진 준비 · 결과 정리를 대신 해 줬다. 보드의 엔진은 **숫자 배열만 받고 돌려주므로** 그 앞뒤를 직접 해야 한다. **전처리(letterbox · RGB · ÷255) → 엔진 → 후처리(점수 거르기 · 좌표 되돌리기)** 를 `Detector` 로 묶는다. 바깥 모양(`detect(frame) → 상자 목록`)은 그대로라 나머지 제품 코드는 안 바꾼다. 마지막으로 4교시의 실시간 입력에 붙여 FPS 와 버린 프레임을 본다.

**한눈에 보기**
Detector = 전처리 + 엔진 + 후처리
> 사진을 비율 유지로 640 × 640 에 맞춰 넣고(letterbox), 엔진 출력 300줄에서 점수 높은 줄만 골라 **원본 좌표로** 되돌린다
- **좌표 되돌리기** → `(엔진 좌표 − 여백) ÷ 배율`, 원본 크기로 `clip`
- **예** → store_cam 1280 × 720: r = 0.5 → 640 × 360, 위아래 회색 140 px → 엔진 y1 = 240 이면 원본 (240 − 140) ÷ 0.5 = 200
- **warm-up** → 첫 추론만 유난히 느림(GPU 깨우기 · 메모리 잡기) → 한 장 미리 돌리고 잰다
- **⚠ 늘려서(stretch) 넣으면 사람이 홀쭉해져 점수가 떨어진다** — 되돌릴 때 여백을 안 빼면 상자가 위아래로 밀린다

**핵심 용어**
- **letterbox**: 비율을 지키며 줄이고 남는 곳을 회색(114)으로 채워 정사각형으로 만드는 전처리
- **전처리(preprocess)**: BGR → RGB · HWC → CHW · 배치 1 · 0 ~ 1 로 → (1, 3, 640, 640) float32
- **후처리(postprocess)**: 점수 · 클래스로 거르고 640 칸 좌표를 원본 좌표로 되돌림
- **warm-up**: 첫 추론의 준비 시간을 측정에서 빼려고 미리 한 번 돌려 버리는 것
- **벽시계 FPS**: 처리한 장 수 ÷ 지난 시간 — 사용자가 실제로 보는 FPS (Day 1 `StageTimer.fps()` 는 단계 시간 합으로 계산한 처리 능력)

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `letterbox()` | `letterbox(img, size=640)` | 비율 유지 축소 + 회색 여백 → (그림, 배율 r, 여백 px, py) |
| `Detector()` | `Detector(model_path, conf=0.25, classes=None, imgsz=640, source_onnx=None, names=None)` | 엔진 탐지기 (v0.4) — 엔진은 한 번만 불러옴 |
| `Detector.preprocess()` | `x, (r, px, py) = det.preprocess(frame)` | 프레임 → 엔진 입력 + 되돌릴 때 쓸 정보 |
| `Detector.postprocess()` | `det.postprocess(out, info, shape)` | 엔진 출력 (1, 300, 6) → Detection 목록 |
| `cv2.dnn.blobFromImage()` | `cv2.dnn.blobFromImage(frame, 1/255, (640, 640), swapRB=True)` | BGR → RGB · 0 ~ 1 · (1, 3, 640, 640) 을 한 번에 |
| `run_stream()` | `run_stream(src, detector, out_path=None, max_frames=None, timer=None, backend="")` | 읽기 → 탐지 → FPS · 버림 글자 그리기 → 저장 루프 |

**핵심 내용**

#### 전처리 — letterbox
> `r = min(size ÷ h, size ÷ w)` 로 줄이고, 남는 위아래(또는 좌우)를 회색으로 — 비율을 지켜야 사람이 홀쭉해지지 않는다
- **여백** → `px = (size − 새 너비) // 2`, `py = (size − 새 높이) // 2`
- **색 · 모양** → `img[:, :, ::-1]`(BGR → RGB) → `transpose(2, 0, 1)`(HWC → CHW) → `[None]`(배치) → `÷ 255`
- **예** → (720, 1280, 3) → (1, 3, 640, 640) float32 · 값 0.00 ~ 1.00 · r = 0.5 · px = 0 · py = 140
- ⚠ 엔진마다 입력 크기가 고정 — `imgsz` 는 ONNX 를 만들 때 정한 값(640)과 같아야 한다

#### 후처리 — 거르고 되돌리기
> 엔진 출력 300줄 중 `점수 ≥ conf` 인 줄만, 허용한 클래스만 남기고 좌표를 원본으로
- **NMS** → 안 한다 — YOLO26 은 NMS-free(Day 3)라 겹친 상자 정리가 모델 안에서 끝남 (Day 1 `e2e_filter` 와 같은 일)
- **좌표** → `x = clip((x − px) ÷ r, 0, w)`, `y = clip((y − py) ÷ r, 0, h)`
- **예 (교안 실행 예 — 개발 PC 에서 같은 ONNX 를 돌린 값, 보드 FP32 엔진도 거의 같음)** → store_cam 90번 프레임: person 0.93 `[708, 167, 898, 711]` · person 0.92 · helmet 0.70 · head 0.60 → 4개
- ⚠ 점수가 낮은 줄(conf 0.35 미만)은 버려진다 — 낮추면 헛탐지, 높이면 놓침

#### warm-up — 첫 장은 느리다
> 엔진을 불러온 뒤에도 첫 추론만 오래 걸린다 — 이 시간을 평소 속도에 섞으면 FPS 가 실제보다 나쁘게 나온다
- **비유** → 아침에 차 시동 걸고 예열하는 시간 (첫 출발만 느림)
- **방법** → 같은 사진을 6번 탐지(예제 6-B)하면 첫 장만 크고 둘째 장부터 비슷한 값 → 나머지 평균이 "평소" 시간 (전처리 + 엔진 + 후처리)
- **`main()`** → 입력 · 탐지기를 만든 뒤 `det.detect(src.read()[1])` 한 번으로 warm-up 하고 시작
- ⚠ 평소 시간은 3교시 trtexec Latency 보다 전처리 · 후처리만큼 길다

#### 실시간 루프와 FPS · 버린 프레임
> 탐지가 예산(30 FPS 면 33.3 ms)보다 오래 걸리면 그 사이 프레임은 버려진다
| 한 프레임 처리 시간 | 30 FPS 영상에서 |
|---|---|
| 25 ms | 버림 없음 · 약 30 FPS |
| 50 ms | 3장 중 1장 버림 · 약 20 FPS |
| 100 ms | 3장 중 2장 버림 · 약 10 FPS |
- **한 줄 요약** → 처리가 빠르면 버림 0, 느리면 화면 FPS ≈ 1000 ÷ 처리 ms 이고 나머지는 버려짐 (빈칸 6: 50 ms 가짜 탐지기 → 약 19 FPS · 버림 15장 넘게)
- **제품 목표** → 15 FPS (Day 1) — 30 FPS 카메라라면 절반은 버려도 된다는 뜻
- **실행** → `python3 -m safetycam.app --config config.yaml --max-frames 300` → `read · detect · draw · write` 단계별 `mean_ms` · `p95_ms` · `frames` · `실제 FPS` · `버린 프레임`
- ⚠ `detect` 가 가장 크면 탐지가 병목 · `p95_ms` 는 느린 5 % — 가끔 튀는 정도

**기본 사용형태**
```python
det = dm.Detector(PROJ / "models" / "helmet_v0.3.engine", conf=0.35, classes=[0, 1, 2])
x, (r, px, py) = det.preprocess(frame)       # (1, 3, 640, 640) float32 + 되돌리기 정보
dets = det.detect(frame)                     # 전처리 → 엔진 → 후처리
```
```bash
cd ~/work/safetycam-edge && python3 -m safetycam.app --config config.yaml --max-frames 300
```

**연결**
- [YE D1·5교시 Detector 모듈 만들기](#/ye/1/5) — 겉모양(`detect`)은 그대로, 안만 Ultralytics → TensorRT
- [YE D4·3교시 첫 TensorRT 엔진](#/ye/4/3) — 이 교시가 앞뒤를 붙이는 `TRTModel`
- [YE D4·4교시 파일을 실시간 입력으로](#/ye/4/4) — 실시간 입력에 탐지기를 붙여 dropped 를 본다
- [YE D6·7교시 한 바퀴로 묶기](#/ye/6/7) — 여기서 만든 탐지기 위에 추적 · 규칙이 얹힌다

**연관 문제**

### 7교시 · 엔진 캐시 · 보드 bench → v0.4 완성

**키워드**: `엔진 캐시`, `.json 기록 (source · imgsz · tensorrt)`, `ensure_engine`, `source_onnx`, `bench.csv`, `rt_fps · rt_drop`

**개요**: 엔진 빌드는 몇 분 걸리므로 제품을 켤 때마다 다시 만들면 안 된다. 그렇다고 아무 엔진이나 쓰면 안 된다 — 모델을 새로 학습했거나 입력 크기 · TensorRT 를 바꿨다면 옛 엔진은 맞지 않는다. 엔진 옆에 "**어떤 조건으로 만들었나**" 를 `.json` 으로 적어 두고 켤 때마다 비교한다. 마지막으로 보드의 탐지 시간 · 실시간 FPS 를 Day 3 의 `bench.csv` 에 같은 조건으로 붙여 숫자로 비교한다.

**한눈에 보기**
캐시 규칙 = 없거나 낡았을 때만 다시 빌드
> 엔진과 `.json` 이 있고, 기록의 `source · imgsz · tensorrt` 가 지금과 모두 같고, 엔진이 `.onnx` 보다 새것이면 재사용 — 하나라도 아니면 빌드
- **config** → `model_path`(엔진) + `source_onnx`(출발점 ONNX) 두 줄이면 `Detector` 가 알아서 준비
- **예 (예제 7-A)** → 1번째 `🔨 새로 빌드`(몇 분) → 2번째 `♻️ 캐시 사용`(불러오기만, 몇 초)
- **bench** → 같은 조건(worker_zone 150장 · 파일 · warm-up 뒤)으로 `detect_ms · fps`, 실시간(store_cam 300장 · 30 FPS)으로 `rt_fps · rt_drop`
- **⚠ 엔진 · `.json` 은 저장소 zip 에 넣지 않는다** — 보드마다 다시 만들고 크기도 크다

**핵심 용어**
- **엔진 캐시**: 한 번 만든 엔진을 조건이 같으면 다시 쓰는 규칙
- **기록(.json)**: 엔진 옆에 둔 "만든 조건" — `source`(ONNX 이름) · `imgsz` · `tensorrt`(버전) · `build_sec`
- **mtime**: 파일을 마지막으로 고친 시각 — `.onnx` 가 엔진보다 새것이면 낡은 엔진
- **bench.csv**: 환경(플랫폼 · 전원 모드)과 지표를 한 줄씩 쌓는 비교표

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `ensure_engine()` | `ensure_engine(engine_path, onnx_path, imgsz=640, build=None)` | 쓸 수 있으면 그대로, 아니면 빌드 + 기록 → (경로, 빌드했나) |
| `build_with_trtexec()` | `build_with_trtexec(onnx_path, imgsz)` | `trtexec` 를 파이썬에서 실행해 엔진 만들기 (로그는 엔진 옆 `.log`) |

**핵심 내용**

#### 엔진 캐시 규칙
> 다시 빌드해야 할 때를 세 가지로 알아낸다 — 파일이 없다 · ONNX 가 더 새것이다 · 조건이 바뀌었다
| 알아내는 법 | 어떻게 |
|---|---|
| 엔진 파일이 없다 | `engine_path.exists()` |
| ONNX 를 다시 만들었다 | `.onnx` 의 `st_mtime` 이 엔진보다 크다 |
| 입력 크기 · TensorRT 가 바뀌었다 | `.json` 의 `imgsz` · `tensorrt` 와 지금 값 비교 |
- **기록 예** → `helmet_v0.3_640.json` = `{"source": "helmet_v0.3.onnx", "imgsz": 640, "tensorrt": "10.3.0", "build_sec": …}`
- **비교** → `want = {"source": onnx_path.name, "imgsz": imgsz, "tensorrt": 지금 버전}` → `all(meta.get(k) == v for k, v in want.items())` (빈칸 7)
- ⚠ `source` 는 폴더를 뺀 **파일 이름** — 3교시 엔진 `helmet_v0.3.engine` 은 `.json` 이 없어서 캐시 이름(`_640`)으로 한 번 더 빌드한다

#### Detector 에 연결 — 제품이 알아서 준비
> 캐시가 안 맞으면 그 자리에서 빌드한다 — 3교시에 PuTTY 에서 친 `trtexec` 명령을 파이썬이 대신 친다
- **빌드** → 명령 목록 `[TRTEXEC, "--onnx=…", "--saveEngine=…"]`(빈칸 3) → `subprocess.run(…, capture_output=True, text=True)` → 로그 `.log` 저장 → `returncode != 0` 이면 로그 위치를 알리고 중단
- **ensure_engine 순서** → ① 캐시 맞으면 `(경로, False)` ② 시간 재며 빌드 ③ `engine_path` 로 옮기기 ④ 조건 + `build_sec` 을 `.json` 에 적고 `(경로, True)`
- **Detector** → `source_onnx` 를 주면 `ensure_engine` 호출 → `🔨 새로 빌드` 또는 `♻️ 캐시 사용` 출력
- ⚠ `imgsz` 는 `trtexec` 에 넘기지 않는다 — ONNX 를 만들 때 정한 크기라서, 바꾸려면 ONNX 를 다시 export (Day 3)

#### 보드 bench → v0.4 완성
> "보드에서 얼마나 빨라졌나" 를 말로만 하지 않는다 — Day 3 의 Colab 행 옆에 같은 조건의 보드 행을 붙인다
- **열** → `date · platform · model · format · imgsz · detect_ms · detect_p95_ms · fps · rt_fps · rt_drop`
- **platform** → `Jetson Orin Nano Super MAXN_SUPER` — 전원 모드(2교시)를 함께 적음
- **읽는 법** → `rt_fps` 가 제품 목표 15 FPS 를 넘었나 · `rt_drop` 은 300장 동안 놓친 프레임 · 실행할 때마다 보드 행이 한 줄씩 늘어남
- **v0.4** → TensorRT 엔진 탐지기 + 실시간 입력(파일 · 폴더 · RTSP) + 화면 상태 글자(`engine  FPS …  drop …`)
- ⚠ 보드 숫자는 여러분 보드 값 — 교안의 `…` 는 실측 전 자리표시

**기본 사용형태**
```python
det = dm.Detector(PROJ / "models" / "helmet_v0.3_640.engine", conf=0.35, classes=[0, 1, 2],
                  source_onnx=PROJ / "deploy" / "helmet_v0.3.onnx")   # 없거나 낡으면 자동 빌드
```
```yaml
detector:
  model_path: models/helmet_v0.3_640.engine
  source_onnx: deploy/helmet_v0.3.onnx
```
```bash
cd ~/work/safetycam-edge && python3 -m tools.bench_board      # deploy/bench.csv 에 보드 행 추가
```

**연결**
- [YE D3·7교시 배포 패키지 · 모델 카드](#/ye/3/7) — 엔진은 보드에서 만든다는 약속과 bench.csv 의 Colab 행
- [YE D4·3교시 첫 TensorRT 엔진](#/ye/4/3) — 캐시가 대신하는 `trtexec` 빌드
- [YE D5·1교시 엔진 빌드 옵션](#/ye/5/1) — 같은 캐시 규칙 위에 FP16 · INT8 옵션을 얹는다

**연관 문제**

### 8교시 · 복습 — 워크시트 · 애니메이션 · 점검 · zip 보관

**키워드**: `셀프 체크`, `ye.py status`, `ye.py zip`, `v0.4`, `내일 (Day 5)`

**개요**: 오늘 만든 파일을 `python3 ye.py status` 로 점검하고 `python3 ye.py zip` 으로 `safetycam-edge_v0.4.zip` 에 보관한다. 모두 ✅ 면 v0.4 완성이다. 내일(Day 5)은 오늘의 FP32 엔진을 FP16 · INT8 로 다시 만들어 속도 · 정확도를 비교하고, 10분 돌려 발열 · 쓰로틀링을 본다.

**한눈에 보기**
SafetyCam Edge v0.4 = 보드에서 도는 TensorRT 탐지 + 카메라 흉내 입력
> 1교시 버전 기록 → 2교시 모니터링 → 3교시 엔진 → 4 · 5교시 입력 → 6교시 Detector · 실시간 루프 → 7교시 엔진 캐시 · bench
- **점검 파일** → `tools/device_info.py` · `tools/power_log.py` · `safetycam/trt_runtime.py` · `VideoSource`(realtime) · `FolderSource` · `StreamSource` · `open_source` · `detector.py`(TensorRT) · `run_stream` · `main` · `engine_cache.ensure_engine`
- **⚠ 이 교시 출력 숫자는 보드마다 다르다** — 값이 `…` 인 곳은 직접 실행해 확인

**핵심 용어**
- **셀프 체크**: 교시별 "~할 수 있다" 7개 점검 — 1교시 보드 · 버전 기록부터 7교시 엔진 캐시 · bench 까지

**핵심 내용**

#### 하루 복습 체크
> 교시별 한 문장 — 막히는 항목은 그 교시로 돌아간다
- **1교시** → 통합 메모리 · JetPack 층 · DEVICE.md / **2교시** → jtop · tegrastats · nvpmodel · jetson_clocks · 쓰로틀링
- **3교시** → trtexec 로 엔진 만들기 · 복사 → 실행 → 복사 → 기다리기 / **4교시** → 파일 vs 카메라 · 지금 번호 · 건너뛰기
- **5교시** → 파일 · 폴더 · RTSP 를 같은 모양으로 · 재연결 / **6교시** → 전처리 · 후처리 · warm-up · FPS 와 drop
- **7교시** → 엔진 캐시 규칙 · bench.csv 의 보드 행

**연결**
- [YE D4·7교시 엔진 캐시 · 보드 bench](#/ye/4/7) — 복습의 출발점

**연관 문제**
