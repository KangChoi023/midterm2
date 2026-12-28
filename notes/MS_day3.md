## Day 3 — 통신 인터페이스 I2C · SPI · UART (교안 03)

### 1교시 · 통신 인터페이스의 이해

**키워드**: `인터페이스`, `프로토콜`, `직렬 통신`, `병렬 통신`, `동기식`, `비동기식`, `Simplex`, `Half Duplex`, `Full Duplex`, `Point-to-Point`, `Shared Bus`

**개요**: 센서와 라즈베리파이가 데이터를 주고받으려면 "어떤 선으로, 언제 읽고, 무슨 뜻인지" 가 정해져 있어야 한다. 뒤에 나오는 I2C · SPI · UART 를 비교할 기준을 먼저 만든다.

**핵심 용어**
- **인터페이스(interface)**: 두 장치의 연결 방법과 신호를 주고받는 방식
- **프로토콜(protocol)**: 데이터의 의미와 순서에 대한 약속
- **직렬 통신(serial)**: 선 하나로 비트를 한 개씩 차례로 보내는 방식
- **동기식(synchronous)**: 박자를 맞춰 주는 클록 선이 따로 있는 방식 — I2C, SPI
- **비동기식(asynchronous)**: 클록 선 없이 약속한 속도로 읽는 방식 — UART
- **전이중(Full Duplex)**: 양쪽이 동시에 보내고 받을 수 있는 것

**핵심 내용**

#### 인터페이스와 프로토콜
> 인터페이스는 "전달하는 방법", 프로토콜은 "전달한 것의 의미" — 전화선과 대화 언어의 차이
- **예** → `1234` 만 오면 회전수인지 센서값인지 모른다. `RPM,1234\n` 이라고 약속하면 종류 · 값 · 끝을 알 수 있다
- ⚠ 데이터가 도착했다고 뜻까지 통한 것은 아니다. 둘은 다른 문제다

#### 동기식과 비동기식
> 언제 읽을지를 클록 선으로 알려 주느냐(동기), 속도를 미리 약속하느냐(비동기)
- **동기식** → 지휘자의 박자에 맞춰 함께 연주하는 것과 같다
- **비동기식** → 각자 시계를 보고 같은 속도로 연주한다. 시작 신호(Start Bit)로 출발만 맞춘다
- ⚠ 비동기식도 각자의 내부 시계는 쓴다. 공유하는 클록 선이 없을 뿐이다

#### 세 통신 한눈에
> I2C 는 주소로, SPI 는 선택 선으로, UART 는 1:1 연결로 상대를 구분한다

| | I2C | SPI | UART |
|---|---|---|---|
| 클록 | 있음 (SCL) | 있음 (SCLK) | 없음 |
| 신호선 | 2개 | 4개 | 2개 |
| 상대 구분 | 7비트 주소 | CS 선 | 직접 연결 |
| 동시 송수신 | 안 됨 | 됨 | 됨 |

**연결**
- [EIO D4·1교시 I2C 와 PCF8591](#/eio/4/1) — I2C 를 C 로
- [EIO D4·4교시 SPI 와 74HC595](#/eio/4/4) — SPI 를 C 로
- [EIO D4·7교시 UART 와 termios](#/eio/4/7) — UART 를 C 로

**상세 학습**
#### 이 교시에서 답하는 질문
"선 하나로 0 과 1 을 보내는데, 받는 쪽은 어디까지가 한 비트인지 어떻게 알까?" 이 질문에 대한 답이 동기식과 비동기식을 나눈다.

#### 개념 1 · 직렬과 병렬 — 차선이 많다고 늘 빠르지는 않다
병렬 통신은 8차선 도로처럼 여러 비트를 한 번에 보낸다. 하지만 선마다 도착 시간이 조금씩 달라서, 가장 늦은 선을 기다려야 한다. 선이 길고 빠를수록 이 문제가 커져 요즘 장치는 대부분 직렬을 쓴다.

#### 개념 2 · 방향 — 무전기와 전화
- 단방향(Simplex) → 라디오처럼 한쪽만 보낸다
- 반이중(Half Duplex) → 무전기처럼 번갈아 말한다. I2C 가 여기에 속한다
- 전이중(Full Duplex) → 전화처럼 동시에 말할 수 있다. SPI 와 UART 가 여기에 속한다

#### 한 번에 정리
통신을 볼 때는 네 가지를 묻는다: 어떤 선을 잇나 · 몇 볼트인가 · 언제 읽나 · 데이터의 끝은 어디인가.
- ⚠ 양방향이 된다는 말과 **동시에** 양방향이 된다는 말은 다르다

### 2교시 · I2C 구조와 설정

**키워드**: `I2C`, `SDA`, `SCL`, `Pull-up`, `START`, `STOP`, `Repeated START`, `ACK`, `NACK`, `i2cdetect`, `config.txt`, `dtoverlay`, `i2c-3`

**개요**: 선 두 개로 센서 여러 개를 연결하는 I2C 의 규칙과, 라즈베리파이에서 I2C 버스 두 개를 켜는 방법이다. 센서가 안 보일 때 이 교시의 순서대로 점검하면 된다.

**핵심 용어**
- **I2C**: SDA · SCL 두 선에 여러 장치를 달고 주소로 부르는 통신
- **SDA / SCL**: 데이터 선 / 클록 선
- **ACK / NACK**: "받았다" 응답(0) / 응답 없음 또는 "그만 보내도 된다"(1)
- **Repeated START**: STOP 없이 다시 시작해 쓰기에서 읽기로 바꾸는 신호
- **Pull-up 저항**: 아무도 선을 당기지 않을 때 HIGH 로 되돌리는 저항

**새로 나온 명령**
| 명령 | 기본형 | 용도 |
|---|---|---|
| `i2cdetect` | `i2cdetect -y 1` | 버스에 연결된 장치 주소 찾기 (`-l` 은 버스 목록) |
| `raspi-config` | `sudo raspi-config` | I2C · SPI · 시리얼 켜기 메뉴 |
| `usermod` | `sudo usermod -aG i2c "$USER"` | 장치를 쓸 권한 그룹에 넣기 |

**핵심 내용**

#### I2C 버스
> 선 두 개를 모두가 함께 쓰고, 맨 앞에 부르는 7비트 주소로 상대를 정한다
- **Controller** → 라즈베리파이. 클록을 만들고 전송을 시작한다
- **Target** → 센서. 자기 주소가 불리면 ACK 로 대답한다
- **핵심 성질** → 장치는 선을 LOW 로 당기기만 한다. HIGH 로 되돌리는 일은 Pull-up 저항이 한다
- ⚠ Pull-up 은 반드시 3.3V 로 한다. 5V 로 하면 라즈베리파이 핀이 상한다

#### 읽기는 두 단계
> 레지스터 읽기 = "몇 번 칸을 볼지" 쓰기 → 방향을 바꿔 "그 칸의 값" 받기
- **쓰기** → 주소+W · 레지스터 번호 · 값
- **읽기** → 주소+W · 레지스터 번호 · 다시 START · 주소+R · 값
- **마지막 바이트** → 받는 쪽이 NACK 을 보내 "그만" 을 알린다

#### 실습 버스 구성
> 빠른 센서는 I2C1(400 kHz), 느린 센서는 I2C3(100 kHz) 로 나눈다

| 버스 | 핀 (SDA · SCL) | 센서와 주소 |
|---|---|---|
| I2C1 | GPIO2 · GPIO3 | MPU6050 `0x68` · ADXL345 `0x53` |
| I2C3 | GPIO4 · GPIO5 | BH1750 `0x23` · INA219 `0x40` |
- ⚠ 같은 버스에 같은 주소가 둘이면 골라 부를 수 없다. 주소 핀(AD0 · SDO · ADDR)으로 바꾼다

**기본 사용형태**
```bash
i2cdetect -l        # 버스 목록
i2cdetect -y 1      # 68 과 53 이 보여야 한다
i2cdetect -y 3      # 23 과 40 이 보여야 한다
```

**연결**
- [EIO D4·1교시 I2C 와 PCF8591](#/eio/4/1) — 같은 신호 순서를 C 로
- [EIO D1·5교시 인터페이스 활성화와 Device Tree](#/eio/1/5) — `config.txt` 의 dtoverlay 가 하는 일
- [MCU D3·6교시 I2C 와 PCF8591](#/mcu/3/6) — 라이브러리 없이 직접 만들어 본 I2C

**상세 학습**
#### 이 교시에서 답하는 질문
"센서 네 개를 달았는데 선은 두 개뿐이다. 누구에게 말하는지 어떻게 알까?" 교실에서 이름을 부르는 것과 같다. 모두가 듣지만 이름이 불린 사람만 대답한다.

#### 개념 1 · 주소와 ACK — 이름 부르고 대답 듣기

![I2C 버스에 센서 세 개](assets/fig/ms/d3-bus.svg)

주소 7비트 뒤에 "쓰기 0 · 읽기 1" 을 붙여 8비트를 보내고, 아홉 번째 박자에서 상대의 대답을 듣는다. `i2cdetect` 는 이 이름 부르기를 모든 주소에 해 보고 대답한 번호를 표에 적는 명령이다.

#### 개념 2 · 레지스터 읽기 — 사물함 번호를 먼저 말하기
센서 안에는 번호가 붙은 사물함(레지스터)이 있다. 값을 꺼내려면 "32번 사물함" 이라고 먼저 말하고, 그 다음에 "이제 주세요" 라고 한다.

![I2C 로 레지스터 한 바이트 읽기](assets/fig/ms/d3-i2cread.svg)

##### 🔎 왜 이렇게 되나
- ① START 와 STOP 은 SCL 이 HIGH 인 동안 SDA 가 바뀌는 특별한 신호다
- ② 보통의 데이터는 SCL 이 HIGH 인 동안 움직이지 않는다. 그래서 둘이 헷갈리지 않는다
- ③ 번호를 말하는 것은 쓰기, 값을 받는 것은 읽기라 중간에 방향을 바꿔야 한다
- ④ STOP 을 하면 버스를 놓게 되므로, 놓지 않고 START 를 한 번 더 보낸다 (Repeated START)
- ⚠ 이 과정은 파이썬의 `read_byte_data()` 한 줄이 대신한다. 오류가 났을 때 원인을 찾으려고 알아 둔다

#### 코드로 확인 1 · 버스 두 개 켜기
```bash
sudo cp /boot/firmware/config.txt /boot/firmware/config.txt.bak   # 먼저 백업
sudo nano /boot/firmware/config.txt
# [all] 아래에 이 세 줄
#   dtparam=i2c_arm=on
#   dtparam=i2c_arm_baudrate=400000
#   dtoverlay=i2c3,pins_4_5,baudrate=100000
sudo reboot
```
- **무엇을 하나**: 부팅할 때 읽는 설정 파일에 I2C1 의 속도와 I2C3 의 핀을 적는다
- **왜 필요한가**: `raspi-config` 로는 I2C1 을 100 kHz 로 켜는 것까지만 된다
- **어려운 줄**: `pins_4_5` 는 I2C3 를 GPIO4 와 GPIO5 에 놓으라는 뜻이다. 정해진 조합만 고를 수 있다

#### 코드로 확인 2 · 센서가 안 보일 때 점검 순서
- `/dev/i2c-1` 이 없다 → 설정 파일과 재부팅 확인
- Permission denied → `id` 로 i2c 그룹 확인 → `usermod` 후 다시 로그인
- 표가 모두 `--` → 전원 · GND → SDA 와 SCL 이 바뀌지 않았는지 → 버스 번호
- ADXL345 만 안 보인다 → CS 를 3.3V 에 연결했는지 (LOW 면 SPI 모드가 된다)

#### 한 번에 정리
전원 · GND → 버스 켜기 → `i2cdetect` 로 주소 확인 → 그 다음에 코드. 센서는 하나씩 추가하면서 확인한다.
- ⚠ 여러 모듈의 Pull-up 저항은 병렬로 합쳐져 작아진다. 모듈을 많이 달면 신호를 LOW 로 당기기 어려워진다

### 3교시 · 센서 직접 제어 — BH1750 과 ADXL345

**키워드**: `smbus2`, `SMBus`, `i2c_msg`, `Opcode`, `레지스터 맵`, `DEVID`, `POWER_CTL`, `Read-Modify-Write`, `struct.unpack`, `Little-endian`, `bh1750_read.py`, `adxl345_init_i2c.py`

**개요**: 같은 I2C 라도 센서마다 말하는 방법이 다르다. 명령을 보내는 BH1750(조도)과 레지스터에 값을 쓰는 ADXL345(가속도)를 라이브러리 없이 직접 다뤄 보고, 받은 바이트를 lx 와 g 로 바꾼다.

**핵심 용어**
- **명령 기반 제어**: `0x10` 같은 명령어 하나를 보내면 동작하는 방식 — BH1750
- **레지스터 기반 제어**: "몇 번 칸에 어떤 값" 을 쓰는 방식 — ADXL345
- **레지스터 맵(register map)**: 칸 번호와 뜻을 정리한 데이터시트의 표
- **Read-Modify-Write**: 읽고, 원하는 비트만 바꾸고, 다시 쓰는 방법
- **Little-endian**: 작은 자리 바이트가 먼저 오는 순서 — ADXL345 (BH1750 은 큰 자리가 먼저)
- **ODR(Output Data Rate)**: 센서가 1초에 새 값을 만드는 횟수

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `SMBus()` | `with SMBus(1) as bus:` | I2C 버스 열기 |
| `bus.write_byte()` | `bus.write_byte(0x23, 0x10)` | 명령 1바이트 보내기 |
| `bus.write_byte_data()` | `bus.write_byte_data(0x53, 0x2D, 0x08)` | 레지스터에 값 쓰기 |
| `bus.read_byte_data()` | `bus.read_byte_data(0x53, 0x00)` | 레지스터 한 칸 읽기 |
| `bus.read_i2c_block_data()` | `bus.read_i2c_block_data(0x53, 0x32, 6)` | 이어진 칸 여러 개 읽기 |
| `i2c_msg.read()` | `msg = i2c_msg.read(0x23, 2)` | "2바이트 읽기" 요청서 만들기 |
| `bus.i2c_rdwr()` | `bus.i2c_rdwr(msg)` | 요청서대로 실제 통신 |
| `struct.unpack()` | `unpack("<hhh", bytes(data))` | 바이트를 숫자로 풀기 |

**핵심 내용**

#### 명령 기반 — BH1750
> 명령어 한 바이트를 보내고, 기다렸다가, 결과 2바이트를 받는다
- **순서** → `0x01` 켜기 → `0x10` 연속 측정 → 0.2초 대기 → 2바이트 읽기
- **식** → 조도(lx) = (큰 자리 × 256 + 작은 자리) ÷ 1.2
- **예** → `0x01A6` = 422 → 351.7 lx
- ⚠ 첫 측정이 끝나기 전(최대 180ms)에 읽으면 올바른 값이 아니다

#### 레지스터 기반 — ADXL345
> "2D번 칸에 08 을 쓰면 측정 시작" 처럼 칸 번호와 값을 함께 보낸다
- **0x00 DEVID** → `0xE5` 가 나와야 맞는 센서다
- **0x31 DATA_FORMAT** → `0x08` = 최대 해상도, ±2g
- **0x2C BW_RATE** → `0x0A` = 1초에 100번
- **0x2D POWER_CTL** → `0x08` = 측정 시작 · `0x00` = 대기
- ⚠ I2C 주소 `0x53` 과 장치 ID `0xE5` 는 다른 값이다. 하나는 부르는 이름, 하나는 신분증이다

#### Read-Modify-Write
> 원하는 비트만 바꾸고 나머지는 그대로 두는 방법 — 읽기 → OR → 쓰기
- **예** → `0x04` 에 `0x08` 을 OR 하면 `0x0C`. 원래 켜져 있던 비트가 살아 있다
- **언제** → 다른 비트의 설정을 모를 때. 모든 비트를 아는 초기화에서는 그냥 쓴다
- ⚠ `0x08` 을 바로 쓰면 원래 켜져 있던 비트가 꺼진다

#### 바이트를 g 로 바꾸기
> 6바이트 → 부호 있는 정수 3개 → 256 으로 나누면 g
- **`"<hhh"`** → `<` 작은 자리 먼저, `h` 부호 있는 16비트 정수, 세 개
- **예** → `00 01` = 256 = +1g, `00 FF` = −256 = −1g
- ⚠ 256 은 제조사가 말한 기준값이다. 실제 센서는 조금씩 다르다 (보정이 필요한 이유)

**기본 사용형태**
```python
from smbus2 import SMBus
with SMBus(1) as bus:
    devid = bus.read_byte_data(0x53, 0x00)
    print(hex(devid))              # 0xe5
```

**연결**
- [C D3·3교시 비트 연산 기초](#/c/3/3) — OR 로 비트 켜기
- [EIO D4·1교시 I2C 와 PCF8591](#/eio/4/1) — 또 다른 I2C 칩의 제어 바이트

**상세 학습**
#### 이 교시에서 답하는 질문
"I2C 로 연결했는데 왜 센서마다 코드가 다를까?" I2C 는 편지를 배달하는 방법만 정했고, 편지의 내용은 센서 회사가 정했기 때문이다.

#### 개념 1 · 명령과 레지스터 — 음성 명령과 설정 스위치판
BH1750 은 "측정 시작" 이라고 말하면 움직이는 스피커 같고, ADXL345 는 번호가 붙은 스위치판 같다. 스위치판은 몇 번 스위치를 어떻게 할지 둘 다 말해야 한다.

#### 개념 2 · 비트 하나만 바꾸기 — 다른 스위치는 건드리지 않기

![Read-Modify-Write 로 Bit 3 켜기](assets/fig/ms/d3-rmw.svg)

##### 🔎 왜 이렇게 되나
- ① I2C 는 1바이트(비트 8개)씩만 쓸 수 있다. 비트 하나만 보낼 방법이 없다
- ② 그래서 지금 값을 먼저 읽어 온다
- ③ OR 연산은 한쪽이라도 1 이면 1 이다. 0 과 OR 하면 원래 값이 그대로 남는다
- ④ 바꾸고 싶은 자리만 1 인 `0x08` 을 OR 하면 그 자리만 켜진다
- ⚠ 비트를 끌 때는 OR 이 아니라 AND 와 뒤집기를 쓴다: `v & ~0x08`

#### 코드로 확인 1 · bh1750_read.py — 조도 읽기
```python
from smbus2 import SMBus, i2c_msg
from time import sleep
BUS, ADDR, MODE = 3, 0x23, 0x10
with SMBus(BUS) as bus:
    bus.write_byte(ADDR, 0x01)            # 켜기
    bus.write_byte(ADDR, MODE)            # 연속 측정 시작
    sleep(0.2)                            # 첫 측정이 끝날 때까지
    for _ in range(20):
        msg = i2c_msg.read(ADDR, 2)       # 요청서 만들기
        bus.i2c_rdwr(msg)                 # 실제로 통신
        hi, lo = list(msg)
        lux = ((hi << 8) | lo) / 1.2
        print(f"{lux:.1f} lx")
        sleep(0.2)
```
- **무엇을 하나**: 0.2초마다 20번 밝기를 읽는다. 손으로 가리면 값이 작아진다
- **어려운 줄 1**: `i2c_msg.read` 는 "2바이트 주세요" 라는 종이를 쓰는 것이고, `i2c_rdwr` 가 그 종이를 보내고 답을 받아 온다
- **어려운 줄 2**: `(hi << 8) | lo` 는 `hi × 256 + lo` 와 같다. 두 바이트를 이어 붙여 큰 숫자로 만든다
- **왜 `read_byte_data` 를 안 쓰나**: 이 센서는 레지스터 번호를 받지 않기 때문이다

#### 코드로 확인 2 · adxl345_init_i2c.py — 확인하고 설정하고 다시 확인하기
```python
from smbus2 import SMBus
BUS, ADDR = 1, 0x53
with SMBus(BUS) as bus:
    devid = bus.read_byte_data(ADDR, 0x00)
    assert devid == 0xE5                      # 맞는 센서인지
    bus.write_byte_data(ADDR, 0x2D, 0x00)     # 대기 상태로
    bus.write_byte_data(ADDR, 0x31, 0x08)     # ±2g, 최대 해상도
    bus.write_byte_data(ADDR, 0x2C, 0x0A)     # 100 Hz
    bus.write_byte_data(ADDR, 0x2D, 0x08)     # 측정 시작
    for reg in (0x31, 0x2C, 0x2D):
        print(hex(reg), hex(bus.read_byte_data(ADDR, reg)))
```
- **무엇을 하나**: 신분증 확인 → 멈춤 → 설정 → 시작 → 설정이 들어갔는지 다시 읽기
- **왜 멈추고 설정하나**: 측정 중에 범위나 속도를 바꾸면 앞뒤 값의 기준이 섞인다
- **어려운 줄**: `assert` 는 조건이 틀리면 프로그램을 바로 멈춘다. 엉뚱한 센서로 계속 진행하는 것을 막는다

#### 코드로 확인 3 · adxl345_read_i2c.py — 6바이트를 g 로
```python
# 위의 초기화 다음
sleep(0.05)
for _ in range(20):
    data = bus.read_i2c_block_data(ADDR, 0x32, 6)
    x, y, z = unpack("<hhh", bytes(data))
    print(f"{x/256:+.3f}, {y/256:+.3f}, {z/256:+.3f} g")
    sleep(0.2)
```
- **무엇을 하나**: `0x32` 부터 6칸을 한 번에 읽어 X · Y · Z 로 나눈다
- **왜 한 번에 읽나**: 따로 읽으면 그 사이 센서가 새 값으로 바뀌어 X 와 Z 가 다른 순간의 값이 될 수 있다
- **실행 확인**: `unpack("<hhh", …)` 에 `00 01` 과 `00 FF` 를 넣으면 256 과 −256 이 나온다

#### 한 번에 정리
센서를 처음 만나면: 주소 확인 → 신분증(ID) 확인 → 설정 쓰기 → 다시 읽어 확인 → 데이터 읽기 → 단위 바꾸기.
- ⚠ 바이트 순서를 반대로 읽으면 오류 없이 이상한 숫자가 나온다. 센서마다 데이터시트로 확인한다

### 4교시 · 센서 모듈로 쓰기 — MPU6050 · INA219 · 종합 실습

**키워드**: `모듈화`, `ria_bh1750`, `ria_mpu6050`, `ria_adxl345`, `ria_ina219`, `set_odr`, `data_ready`, `측정 범위`, `분해능`, `션트 저항`, `Load Power`

**개요**: 앞 교시의 긴 코드를 파일 하나(모듈)로 묶어 두면 `sensor.read_lux()` 한 줄로 쓸 수 있다. 강사님이 준 모듈 네 개로 센서 속도와 범위를 바꿔 보고, 여러 센서를 한 프로그램에서 함께 읽는다.

**핵심 용어**
- **모듈(module)**: 다른 파일에서 `import` 로 불러 쓰는 파이썬 파일
- **추상화(abstraction)**: 복잡한 과정을 감추고 간단한 이름만 보여 주는 것
- **분해능(resolution)**: 구분할 수 있는 가장 작은 단위
- **션트 저항(shunt resistor)**: 전류를 재려고 일부러 넣은 아주 작은 저항 (0.1Ω)
- **WHO_AM_I**: 칩이 자기 종류를 알려 주는 번호 — MPU6050 은 `0x68`, MPU6500 은 `0x70`

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `BH1750.read_lux()` | `sensor.read_lux()` | 조도 (lx) |
| `BH1750.set_mode()` | `sensor.set_mode(BH1750.LOW_RES)` | 측정 모드 바꾸기 |
| `sensor.read_imu()` | `ax, ay, az, gx, gy, gz = sensor.read_imu()` | 가속도 3개 + 각속도 3개를 한 번에 |
| `sensor.read_acceleration()` | `ax, ay, az = sensor.read_acceleration()` | 가속도만 (g) |
| `sensor.set_odr()` | `sensor.set_odr(200)` | 1초에 새 값을 만드는 횟수 |
| `sensor.data_ready()` | `while not sensor.data_ready(): …` | 새 값이 준비됐는지 |
| `sensor.set_accel_range()` | `sensor.set_accel_range(4)` | 측정 범위 ±2 · 4 · 8 · 16 g |
| `INA219.read_all()` | `v, i, p = sensor.read_all()` | 전압(V) · 전류(A) · 전력(W) |

**핵심 내용**

#### 모듈화
> 센서 다루는 코드와 값을 쓰는 코드를 나누는 것 — 리모컨만 보고 TV 를 켜는 것과 같다
- **왜** → 여러 프로그램에서 같은 코드를 다시 쓰고, 고칠 곳도 한 곳뿐이게 하려고
- **핵심 성질** → MPU6050 과 ADXL345 모두 `read_acceleration()` 이 g 로 돌려준다. 센서를 바꿔도 뒤 코드는 그대로다
- ⚠ 모듈 파일(`ria_….py`)은 실행할 파일과 같은 폴더에 있어야 한다

#### ODR 과 실제 취득률
> ODR 은 센서가 새 값을 만드는 속도, 취득률은 내가 실제로 읽은 속도
- **예** → 1000 Hz 로 설정하고 100개를 읽으니 996 Hz (교안 측정)
- **`data_ready()`** → 새 값이 생길 때까지 기다렸다가 읽게 해 준다
- ⚠ ODR 보다 빨리 읽으면 같은 값이 여러 번 나온다. 개수는 많아 보여도 정보는 늘지 않는다

#### 측정 범위와 분해능
> 범위를 넓히면 눈금이 굵어진다 — 16비트 숫자로 나누는 폭이 커지기 때문
- **예** → ±2g 는 한 눈금 0.061 mg, ±16g 는 0.488 mg (범위 8배 → 눈금 8배)
- **고르는 법** → 넘치지 않는 범위 중에서 가장 좁은 것
- ⚠ 범위를 넘으면 최댓값에 붙어 버린다(포화). 그 부분의 진짜 값은 되살릴 수 없다

#### INA219 전류 측정
> 전류 = 션트 전압 ÷ 0.1Ω — 전류를 직접 재지 않고 작은 저항의 전압으로 계산한다
- **예** → 션트 전압 0.01V → 0.1A. 부하 3.29V × 0.1A = 0.329W
- **배선** → 3.3V → VIN+ → VIN− → 부하 → GND. 부하와 **직렬**로 넣는다
- ⚠ `read_all()` 은 A 와 W 로 돌려준다. mA 와 mW 로 보려면 × 1000

**기본 사용형태**
```python
from ria_mpu6050 import MPU6050
with MPU6050(bus=1, address=0x68) as sensor:
    ax, ay, az, gx, gy, gz = sensor.read_imu()
```

**연결**
- [PY D2·5교시 모듈과 표준 라이브러리](#/py/2/5) — `import` 가 파일을 찾는 규칙
- [PY D3·1교시 클래스 기초](#/py/3/1) — `sensor.read_lux()` 처럼 물건에 동작을 붙이는 방법
- [MS D4·5교시](#/ms/4/5) — ODR 과 샘플 간격을 데이터로 검사하기

**상세 학습**
#### 이 교시에서 답하는 질문
"매번 레지스터 번호를 외워야 할까?" 한 번 이해했으면 모듈에 맡긴다. 대신 모듈이 감춘 것(속도 · 범위 · 단위)은 알고 써야 한다.

#### 개념 1 · 범위와 눈금 — 30cm 자와 줄자
30cm 자는 짧지만 눈금이 촘촘하고, 긴 줄자는 멀리 재지만 눈금이 굵다. 눈금의 개수가 65,536개로 정해져 있어서 범위를 8배 늘리면 눈금 한 칸도 8배가 된다.
##### 🔎 왜 이렇게 되나
- ① 16비트 숫자는 65,536가지밖에 못 만든다
- ② ±2g 는 폭이 4g → 4 ÷ 65,536 = 0.061 mg
- ③ ±16g 는 폭이 32g → 32 ÷ 65,536 = 0.488 mg
- ⚠ 눈금이 촘촘하다고 값이 정확한 것은 아니다. 잡음과 어긋남은 따로 있다

#### 개념 2 · 션트 저항 — 물길에 작은 문턱 놓기
전류는 눈에 보이지 않으니, 아주 작은 문턱(0.1Ω)을 놓고 그 앞뒤의 높이 차이(전압)를 잰다. 문턱이 작아야 원래 흐름을 방해하지 않는다.

| 가변저항을 키울수록 | 부하 전압 | 전류 | 부하 전력 |
|---|---|---|---|
| 처음 | 3.280 V | 3.50 mA | 11.48 mW |
| 더 크게 | 3.288 V | 0.90 mA | 2.96 mW |
| 가장 크게 | 3.292 V | 0.20 mA | 0.66 mW |
- 표는 교안의 측정 예다. 저항이 커지면 전류와 전력이 함께 줄어든다

#### 코드로 확인 1 · bh1750_example_1.py — 같은 일을 한 줄로
```python
from ria_bh1750 import BH1750
from time import sleep
with BH1750(bus=3, address=0x23) as sensor:
    for _ in range(20):
        lux = sensor.read_lux()
        print(f"{lux:.1f} lx")
        sleep(0.2)
```
- **무엇을 하나**: 3교시의 조도 코드와 결과가 같다. 명령 보내기와 계산은 모듈 안에 들어 있다
- **어려운 줄**: `with … as sensor:` 는 블록이 끝나면 통신을 알아서 닫아 준다
- **모드별 차이**: HIGH_RES(1 lx · 120ms), HIGH_RES2(0.5 lx · 120ms), LOW_RES(4 lx · 16ms). 세밀할수록 느리다

#### 코드로 확인 2 · mpu6050_example_3.py — 설정한 속도가 실제로 나오나
```python
with MPU6050(bus=1, address=0x68) as sensor:
    for odr in (50, 100, 200, 500, 1000):
        sensor.set_odr(odr)
        sleep(0.2)
        expected = 100 / sensor.get_odr()
        sensor.data_ready()                      # 예전 신호 비우기
        start = perf_counter()
        deadline = start + expected * 2 + 1      # 기다림의 상한
        for _ in range(100):
            while not sensor.data_ready():
                if perf_counter() > deadline:
                    raise TimeoutError("Data Ready Timeout")
            ax, ay, az = sensor.read_acceleration()
        elapsed = perf_counter() - start
        print(odr, f"{100/elapsed:.2f} Hz")
```
- **무엇을 하나**: 속도를 다섯 가지로 바꿔 가며 100개를 읽는 데 걸린 시간을 잰다
- **왜 필요한가**: 설정값은 희망 사항이다. 실제 속도를 재야 데이터의 시간 간격을 믿을 수 있다
- **어려운 줄**: `deadline` 은 Day 2 의 Timeout 과 같은 장치다. 센서가 멈춰도 프로그램은 끝난다

| 설정 ODR | MPU (I2C) | ADXL345 (I2C) |
|---|---|---|
| 50 Hz | 50.55 | 49.50 |
| 100 Hz | 100.20 | 99.93 |
| 200 Hz | 200.50 | 199.75 |
| 500 · 400 Hz | 499.99 | 399.11 |
| 1000 · 800 Hz | 996.04 | 793.35 |
- 교안의 측정값이다. ADXL345 는 I2C 400 kHz 에서 800 Hz 이하를 권장한다

#### 코드로 확인 3 · ina219_example_1.py — 전압 · 전류 · 전력
```python
from ria_ina219 import INA219
with INA219(bus=3, address=0x40) as sensor:
    voltage, current, power = sensor.read_all()
    print(f"{voltage:.3f} V | {current*1000:.2f} mA | {power*1000:.2f} mW")
```
- **무엇을 하나**: 부하에 걸린 전압, 흐르는 전류, 소비 전력을 한 번에 읽는다
- **어려운 줄**: `voltage` 는 VIN− 의 전압, 즉 부하에 걸린 전압이다. 전원 전압이 아니다

#### 코드로 확인 4 · 종합 실습 1 ~ 3 의 뼈대
```python
with ADXL345(bus=1, address=0x53) as acc, \
     BH1750(bus=3, address=0x23) as light, \
     INA219(bus=3, address=0x40) as cur:
    ...
```
- **실습 1 (모아서 출력)**: 0.5초마다 조도 · 가속도 · 전압 · 전류 · 전력을 단위와 함께 출력한다
- **실습 2 (상태 판단)**: 100 lx 미만 DARK · Z 의 절댓값이 0.8g 미만 TILTED · 2 mA 이상 HIGH
- **실습 3 (경보)**: 해당하는 상태의 개수가 0 이면 LED 끔, 1 이면 1초 주기, 2 이상이면 0.2초 주기로 깜빡임
- **실습 3 의 핵심**: `sleep()` 으로 깜빡이면 측정이 멈춘다. Day 2 의 5교시처럼 시간을 비교하거나 gpiozero 의 `led.blink()` 를 쓴다
- **어려운 줄**: 기울기는 `abs(az) < 0.8` 로 판단한다. 뒤집힌 상태(−1g)도 수평으로 보려고 절댓값을 쓴다

#### 한 번에 정리
모듈은 레지스터를 감춰 주지만 속도 · 범위 · 단위는 내가 정한다. 범위는 좁게, 속도는 재서 확인.
- ⚠ WHO_AM_I 는 칩이 스스로 말한 번호일 뿐, 정품이라는 증명은 아니다

### 5교시 · SPI

**키워드**: `SPI`, `SCLK`, `MOSI`, `MISO`, `CS`, `SPI Mode`, `CPOL`, `CPHA`, `spidev0.0`, `ria_adxl345`, `spi_graph.py`

**개요**: I2C 보다 선이 많지만 더 빠른 통신이다. 같은 ADXL345 를 SPI 로 바꿔 연결하면 1초에 3200번까지 읽을 수 있고, 코드는 센서를 여는 한 줄만 바뀐다.

**핵심 용어**
- **SPI**: 클록 · 보내는 선 · 받는 선 · 선택 선 네 개를 쓰는 동기식 통신
- **MOSI / MISO**: 라즈베리파이가 보내는 선 / 받는 선
- **CS(Chip Select)**: 말할 상대를 고르는 선 — 보통 LOW 인 장치가 선택된다
- **SPI Mode**: 클록이 쉴 때의 값(CPOL)과 읽는 순간(CPHA)의 조합 0 ~ 3
- **High-Z**: 선에서 손을 뗀 상태 — 선택되지 않은 장치가 다른 장치를 방해하지 않게 한다

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `ADXL345()` | `ADXL345(interface="spi", bus=0, device=0, spi_speed_hz=2_000_000)` | SPI 로 센서 열기 |
| `ADXL345.get_device_id()` | `sensor.get_device_id()` | 장치 ID 확인 (`0xE5`) |

**핵심 내용**

#### SPI 의 네 선
> 클록에 맞춰 보내는 선과 받는 선이 동시에 움직이고, CS 가 LOW 인 장치만 듣는다

| 신호 | GPIO (핀) | ADXL345 핀 |
|---|---|---|
| MOSI | GPIO10 (19) | SDA |
| MISO | GPIO9 (21) | SDO |
| SCLK | GPIO11 (23) | SCL |
| CE0 | GPIO8 (24) | CS |
- ⚠ I2C 로 쓰던 ADXL345 라면 CS → 3.3V, SDO → GND 연결을 먼저 뗀다

#### I2C 와 SPI 고르기
> 센서가 많고 느려도 되면 I2C, 센서 하나를 아주 빠르게 읽으려면 SPI
- **I2C** → 선 2개에 여러 개. ADXL345 는 400 kHz 에서 800 Hz 까지 권장
- **SPI** → 장치마다 CS 하나씩 추가. 2 MHz 에서 3200 Hz 까지
- ⚠ SPI 클록(2 MHz)은 **전송 속도**이고 ODR(3200 Hz)은 **센서가 값을 만드는 속도**다

#### 전송 시간
> 전송 시간 = 비트 수 ÷ 클록 주파수
- **예** → 2 MHz 에서 1바이트는 8 ÷ 2,000,000 = 4µs. 1 MHz 면 8µs
- ⚠ 순수하게 비트가 지나가는 시간이다. 파이썬이 준비하는 시간은 따로 더해진다

**기본 사용형태**
```python
with ADXL345(interface="spi", bus=0, device=0,
             spi_speed_hz=2_000_000) as sensor:
    ax, ay, az = sensor.read_acceleration()
```

**연결**
- [EIO D4·4교시 SPI 와 74HC595](#/eio/4/4) — 같은 SPI0 를 C 로
- [PY D4·3교시 Matplotlib](#/py/4/3) — `spi_graph.py` 의 그래프 부분

**상세 학습**
#### 이 교시에서 답하는 질문
"선이 두 배로 늘어나는데 왜 SPI 를 쓸까?" 빠른 진동을 재려면 1초에 수천 번 읽어야 하는데, I2C 로는 데이터를 나르는 시간이 부족하기 때문이다.

#### 개념 1 · 동시에 주고받기 — 물건 맞바꾸기
SPI 는 클록이 한 번 뛸 때마다 양쪽이 비트 하나씩을 맞바꾼다. 그래서 받기만 하고 싶을 때도 무언가를 보내야 한다. 보통 0 을 보낸다.
##### 🔎 왜 이렇게 되나
- ① 클록은 라즈베리파이만 만들 수 있다
- ② 센서가 답을 보내려면 클록이 필요한데, 스스로 만들 수 없다
- ③ 그래서 라즈베리파이가 의미 없는 값을 보내면서 클록을 만들어 준다
- ⚠ Mode 가 다르면 비트를 읽는 순간이 어긋나 값이 엉망이 된다. ADXL345 는 Mode 3 이고 모듈이 알아서 맞춘다

#### 코드로 확인 1 · adxl345_spi_example_1.py — 여는 줄만 바꾸기
```python
from ria_adxl345 import ADXL345
from time import sleep
with ADXL345(interface="spi", bus=0, device=0,
             spi_speed_hz=2_000_000) as sensor:
    print(f"Device ID: 0x{sensor.get_device_id():02X}")   # 0xE5
    for _ in range(20):
        ax, ay, az = sensor.read_acceleration()
        print(f"X: {ax:+.3f} g | Y: {ay:+.3f} g | Z: {az:+.3f} g")
        sleep(0.2)
```
- **무엇을 하나**: I2C 예제와 똑같이 가속도 20번을 읽는다
- **왜 중요한가**: 통신 방법이 바뀌어도 `read_acceleration()` 은 그대로다. 4교시의 모듈화가 주는 이익이 여기서 보인다
- **어려운 줄**: `bus=0, device=0` 은 장치 파일 `/dev/spidev0.0` 의 두 숫자다. `2_000_000` 의 밑줄은 읽기 쉬우라고 넣은 것이다

#### 코드로 확인 2 · 속도 비교 결과
| 설정 ODR | 걸릴 시간 (100개) | 실제 취득률 (SPI 2 MHz) |
|---|---|---|
| 100 Hz | 1.000 s | 96.89 Hz |
| 800 Hz | 0.125 s | 776.31 Hz |
| 1600 Hz | 0.0625 s | 1546.05 Hz |
| 3200 Hz | 0.03125 s | 3097.08 Hz |
- **무엇을 봤나**: 교안의 측정값이다. I2C 에서 권장하지 않던 1600 · 3200 Hz 도 나온다
- **해석**: 모든 줄이 설정값보다 약 3% 낮다. 센서 안의 시계가 정확히 그 속도가 아닐 수 있다

#### 코드로 확인 3 · spi_graph.py — 5초 동안 흔들고 그래프로 저장
```python
stages = [(1, "정지"), (3, "살살 흔들기"), (5, "세게 흔들기")]
samples = []
with ADXL345(interface="spi", bus=0, device=0,
             spi_speed_hz=2_000_000, accel_range=4) as sensor:
    input("센서를 잡고 Enter를 누르세요.")
    start = perf_counter()
    for end, cue in stages:
        print(cue, flush=True)
        while perf_counter() - start < end:
            t = perf_counter() - start
            ax, ay, az = sensor.read_acceleration()
            samples.append((t, ax, ay, az))
            sleep(0.01)
time_s, x, y, z = zip(*samples)
```
- **무엇을 하나**: 0 ~ 1초 정지, 1 ~ 3초 살살, 3 ~ 5초 세게 흔든 값을 시각과 함께 모은다
- **어려운 줄 1**: `stages` 의 숫자는 길이가 아니라 **끝나는 시각**이다. 그래서 `while … < end` 로 비교한다
- **어려운 줄 2**: `zip(*samples)` 는 (시각, X, Y, Z) 줄들을 시각끼리 · X 끼리 모아 세로로 바꿔 준다
- **어려운 줄 3**: `matplotlib.use("Agg")` 는 모니터가 없는 라즈베리파이에서 화면 대신 파일로 그리라는 설정이다
- **결과 읽기**: 최댓값 − 최솟값(변화 폭)을 구간별로 비교한다. 교안 예시는 살살 0.32g, 세게 1.42g

#### 한 번에 정리
선 네 개, CS 로 고르고, 동시에 주고받는다. 코드에서는 `interface="spi"` 와 속도만 정하면 된다.
- ⚠ I2C 결선을 그대로 두고 SPI 선을 더 꽂으면 안 된다. 전원을 끄고 옮긴다

### 6교시 · UART 와 USB 시리얼

**키워드**: `UART`, `TX`, `RX`, `Baud Rate`, `8N1`, `Start Bit`, `Stop Bit`, `pyserial`, `Loopback`, `USB-to-UART Bridge`, `ttyUSB0`, `Serial2`

**개요**: 클록 선 없이 두 보드가 1:1로 대화하는 방법이다. 혼자서 점검(Loopback) → 라즈베리파이와 ESP32 의 선 연결 → USB 케이블 연결 순서로 넓혀 간다.

**핵심 용어**
- **UART**: 클록 없이 약속한 속도로 한 비트씩 보내는 통신
- **보레이트(Baud Rate)**: 1초에 보내는 비트 수 — 이 실습은 115,200
- **8N1**: 데이터 8비트 · 패리티 없음 · 정지 비트 1개라는 약속
- **루프백(Loopback)**: 내가 보낸 것을 내가 받아 보는 자가 점검
- **USB-to-UART Bridge(CP2102)**: USB 와 UART 를 서로 번역하는 칩

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `serial.Serial()` | `serial.Serial("/dev/ttyUSB0", 115200, timeout=2)` | 시리얼 포트 열기 |
| `ser.write()` | `ser.write((msg + "\n").encode())` | 바이트 보내기 |
| `ser.readline()` | `ser.readline().decode().strip()` | 줄바꿈까지 한 줄 받기 |
| `ser.reset_input_buffer()` | `ser.reset_input_buffer()` | 쌓여 있던 예전 데이터 버리기 |
| `Serial2.begin()` | `Serial2.begin(115200, SERIAL_8N1, 16, 17)` | ESP32 의 UART2 켜기 (RX, TX) |
| `Serial.readStringUntil()` | `Serial.readStringUntil('\n')` | ESP32 에서 한 줄 받기 |

**핵심 내용**

#### UART 프레임
> 1바이트를 보내는 데 10비트를 쓴다 = 시작 1 + 데이터 8 + 정지 1
- **비트 시간** → 1 ÷ 115,200 = 8.68µs
- **실제 속도** → 115,200 ÷ 10 = 1초에 11,520바이트
- **핵심 성질** → 평소 HIGH, 시작 비트에서 LOW 로 떨어지는 순간이 출발 신호다
- ⚠ 보레이트가 다르면 오류 대신 깨진 글자가 나온다

#### 결선
> TX 는 상대의 RX 로, RX 는 상대의 TX 로, GND 는 GND 로
- **라즈베리파이** → GPIO14 = TX(8번 핀), GPIO15 = RX(10번 핀)
- **ESP32** → GPIO17 = TX2, GPIO16 = RX2. UART0 는 USB 가 쓰고 있어서 UART2 를 쓴다
- ⚠ 5V UART 나 RS-232 를 GPIO 에 바로 연결하지 않는다

#### USB 시리얼
> USB 케이블 하나로 UART 처럼 쓰는 방식 — 보드의 CP2102 가 중간에서 번역한다
- **장치 이름** → `/dev/serial0`(핀 연결) 대신 `/dev/ttyUSB0`(USB 연결)
- **ESP32 코드** → `Serial2` 대신 `Serial`
- **`sleep(2)`** → 포트를 열면 ESP32 가 다시 시작할 수 있어서 2초 기다린다
- ⚠ 케이블이 충전 전용이면 장치가 나타나지 않는다. 데이터 케이블인지 확인한다

**기본 사용형태**
```python
import serial
with serial.Serial("/dev/ttyUSB0", 115200, timeout=2) as ser:
    ser.write(b"hello\n")
    print(ser.readline().decode().strip())
```

**연결**
- [EIO D4·7교시 UART 와 termios](#/eio/4/7) — pyserial 이 감춰 준 설정을 C 로 직접
- [C D1·4교시 자료형과 메모리 표현](#/c/1/4) — 문자도 결국 바이트

**상세 학습**
#### 이 교시에서 답하는 질문
"클록 선이 없는데 받는 쪽은 비트의 경계를 어떻게 알까?" 시작 신호를 보고 출발해, 미리 약속한 시간 간격으로 읽는다.

#### 개념 1 · 프레임 — 봉투에 넣은 편지 한 글자

![UART 8N1 프레임, 0x55 전송](assets/fig/ms/d3-uart.svg)

##### 🔎 왜 이렇게 되나
- ① 보내지 않을 때 선은 HIGH 다. 그래서 LOW 로 떨어지면 "시작" 이라는 것을 안다
- ② 받는 쪽은 그 순간부터 8.68µs 간격으로 비트 가운데를 읽는다
- ③ 두 보드의 시계는 조금씩 다르지만, 한 글자마다 시작 비트로 다시 맞추므로 오차가 쌓이지 않는다
- ④ 정지 비트는 선을 HIGH 로 돌려놓아 다음 시작 비트를 알아볼 수 있게 한다
- ⚠ 데이터는 작은 자리 비트부터 나간다. 오실로스코프로 볼 때 순서가 거꾸로다

#### 코드로 확인 1 · uart_loopback.py — 혼자 보내고 혼자 받기
```python
import serial
with serial.Serial("/dev/serial0", 115200, timeout=1) as ser:
    ser.reset_input_buffer()
    tx_data = b"Hello UART\n"
    ser.write(tx_data)
    rx_data = ser.readline()
    print("PASS" if tx_data == rx_data else "FAIL")
```
- **무엇을 하나**: 8번 핀과 10번 핀을 선 하나로 잇고, 보낸 것과 받은 것이 같은지 본다
- **왜 필요한가**: ESP32 를 연결하기 전에 라즈베리파이 쪽이 정상인지 먼저 확인한다. 문제가 생기면 원인을 반으로 줄일 수 있다
- **어려운 줄**: `b"…"` 의 b 는 글자가 아니라 바이트라는 뜻이다. 통신선에는 바이트만 지나간다

#### 코드로 확인 2 · uart_response.ino — ESP32 가 대답하기
```cpp
void setup() {
  Serial2.begin(115200, SERIAL_8N1, 16, 17);   // RX = 16, TX = 17
}
void loop() {
  if (Serial2.available()) {                   // 온 것이 있으면
    String msg = Serial2.readStringUntil('\n');
    Serial2.print("ESP32 received: ");
    Serial2.println(msg);
  }
}
```
- **무엇을 하나**: 한 줄을 받으면 앞에 "ESP32 received: " 를 붙여 돌려보낸다
- **어려운 줄**: `available()` 은 도착한 바이트가 몇 개인지 알려 준다. 0 이면 거짓이라 건너뛴다

#### 코드로 확인 3 · uart_request.py 와 usb_serial_request.py — 묻고 답 듣기
```python
PORT = "/dev/serial0"                 # USB 로 연결하면 "/dev/ttyUSB0"
with serial.Serial(PORT, 115200, timeout=2) as ser:
    # USB 로 연결하면 여기에 sleep(2)
    ser.reset_input_buffer()
    for i in range(10):
        msg = f"Hello ESP32 ({i + 1})"
        ser.write((msg + "\n").encode())
        response = ser.readline().decode().strip()
        print("TX:", msg, "/ RX:", response)
        sleep(0.5)
```
- **무엇을 하나**: 번호를 붙인 인사 10개를 보내고 대답을 확인한다
- **어려운 줄 1**: `encode()` 는 글자를 바이트로, `decode()` 는 바이트를 글자로 바꾼다
- **어려운 줄 2**: 끝의 `"\n"` 을 빼면 ESP32 는 문장이 끝나지 않았다고 보고 기다린다
- **두 파일의 차이**: 포트 이름과 `sleep(2)` 두 곳뿐이다

#### 한 번에 정리
속도와 8N1 을 맞추고, TX 와 RX 를 엇갈려 잇고, GND 를 잇는다. 메시지 끝에는 줄바꿈.
- ⚠ 라즈베리파이의 시리얼은 기본이 로그인 화면용이다. `raspi-config` 에서 Login shell 은 No, Hardware 는 Yes

### 7교시 · 센서 노드 — ESP32 가 재고 라즈베리파이가 받기

**키워드**: `센서 노드`, `CSV 메시지`, `split`, `map`, `ValueError`, `Adafruit_ADXL345`, `usb_serial_sensor.py`, `RS-485`, `USB 5 m`

**개요**: ESP32 가 센서를 읽어 `0.012,-0.024,0.984` 같은 한 줄로 보내면, 라즈베리파이가 숫자로 바꿔 쓴다. 멀리 떨어진 모터 세 대를 재려면 왜 이런 구조가 필요한지도 정리한다.

**핵심 용어**
- **센서 노드(sensor node)**: 센서 옆에서 값을 읽어 보내 주는 작은 보드
- **파싱(parsing)**: 받은 글자를 규칙대로 나눠 쓸 수 있는 값으로 바꾸는 일
- **RS-485**: 두 선의 전압 차이로 신호를 보내 잡음에 강한 장거리 통신

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `accel.getEvent()` | `accel.getEvent(&event)` | ESP32 에서 ADXL345 3축 읽기 (m/s²) |
| `str.split()` | `data.split(",")` | 쉼표를 기준으로 나누기 |
| `map()` | `ax, ay, az = map(float, 조각들)` | 조각마다 float 로 바꾸기 |

**핵심 내용**

#### 한 줄 메시지
> 쉼표로 값을 나누고 줄바꿈으로 끝을 표시하는 약속 — 1교시의 프로토콜을 직접 정한 것
- **보내는 쪽** → `Serial.print(ax, 3); Serial.print(","); … Serial.println(az, 3);`
- **받는 쪽** → `readline()` → `decode()` → `strip()` → `split(",")` → `float`
- ⚠ 값이 세 개가 아니거나 숫자가 아니면 `ValueError` 가 난다. 잡아서 그 줄만 버린다

#### 왜 보드를 나누나
> 센서 가까이에서 읽고, 먼 거리는 통신으로 — I2C 선을 길게 늘이지 않으려고
- **선 길이** → I2C 선이 길면 신호가 늦게 올라가 값이 깨진다
- **주소** → ADXL345 는 주소가 두 개뿐이라 한 버스에 세 개를 달 수 없다
- **30m 거리** → USB 2.0 케이블은 5m 까지라 RS-485 를 쓴다
- ⚠ 메시지에 모터 번호를 넣지 않으면 어느 모터의 값인지 알 수 없다

**기본 사용형태**
```python
line = ser.readline().decode(errors="replace").strip()
try:
    ax, ay, az = map(float, line.split(","))
except ValueError:
    print("Invalid Data:", line)
```

**연결**
- [PY D2·6교시 예외 처리](#/py/2/6) — `try` · `except` 로 잘못된 줄 넘기기
- [PY D3·4교시 JSON 과 CSV](#/py/3/4) — 쉼표로 나눈 줄의 다른 쓰임
- [EIO D4·8교시 센서 게이트웨이](#/eio/4/8) — 센서값을 모아 내보내는 같은 역할

**상세 학습**
#### 이 교시에서 답하는 질문
"제어반에서 30m 떨어진 모터 세 대의 진동을 어떻게 볼까?" 센서 옆에 작은 보드를 하나씩 두고, 읽은 결과만 보내게 한다. 지점에서 집계해 본사로 보고서를 보내는 것과 같다.

#### 개념 1 · 직접 연결의 한계와 해결
| 방법 | 문제 | 해결 |
|---|---|---|
| Pi 에 센서 3개를 I2C 로 직접 | 긴 선 · 잡음 · 주소 중복 | 모터마다 ESP32 |
| ESP32 와 Pi 를 USB 로 | 케이블 5m 제한 | RS-485 |
| RS-485 선을 세 대가 함께 | 동시에 말하면 충돌 | Pi 가 번호를 불러 차례로 묻기 |

#### 코드로 확인 1 · usb_serial_sensor_adxl345.ino — ESP32 가 재서 보내기
```cpp
void loop() {
  sensors_event_t event;
  accel.getEvent(&event);                        // 3축을 한 번에
  float ax = event.acceleration.x / 9.80665f;    // m/s² → g
  float ay = event.acceleration.y / 9.80665f;
  float az = event.acceleration.z / 9.80665f;
  Serial.print(ax, 3);  Serial.print(",");
  Serial.print(ay, 3);  Serial.print(",");
  Serial.println(az, 3);
  delay(100);
}
```
- **무엇을 하나**: 약 0.1초마다 `0.012,-0.024,0.984` 형태로 한 줄을 보낸다
- **왜 나누나**: 이 라이브러리는 m/s² 로 알려 준다. 라즈베리파이 쪽 단위 g 에 맞추려고 9.80665 로 나눈다
- **어려운 줄**: `delay(100)` 은 "쉬는 시간" 이 100ms 라는 뜻이다. 읽고 보내는 시간이 더해져 실제 주기는 조금 더 길다

#### 코드로 확인 2 · usb_serial_sensor.py — 받아서 숫자로 바꾸기
```python
with serial.Serial("/dev/ttyUSB0", 115200, timeout=2) as ser:
    sleep(2)
    ser.reset_input_buffer()
    for _ in range(20):
        try:
            raw = ser.readline()
            data = raw.decode(errors="replace").strip()
            ax, ay, az = map(float, data.split(","))
            print(f"X: {ax:+.3f} g | Y: {ay:+.3f} g | Z: {az:+.3f} g")
        except ValueError:
            print("Invalid Data:", data)
```
- **무엇을 하나**: 20줄을 받아 세 축의 값으로 출력한다
- **왜 `try` 인가**: 버퍼를 비운 순간이 한 줄의 중간이면 첫 줄이 잘려 온다. 그 줄 때문에 프로그램이 멈추면 안 된다
- **어려운 줄**: `errors="replace"` 는 깨진 바이트를 ? 같은 글자로 바꿔 계속 진행하게 한다
- **실행 확인**: 센서를 놓았을 때 위를 향한 축이 약 +1g, 나머지가 약 0g 이면 정상이다

#### 코드로 확인 3 · 종합 실습 — X축 5초 요약 (직접 풀기)
- **무엇을 만드나**: 계속 받으면서 5초마다 마지막 X값 · 최댓값 · 최솟값 · 정상 수신 건수를 한 줄로 출력한다
- **쓸 재료**: 위 코드의 `try` 부분, Day 2 5교시의 시간 비교(`perf_counter()`)
- **확인할 것**: 0.1초마다 보내므로 5초 동안 50건 안팎이 나와야 한다
- 교안에 "생성형 AI 사용 금지" 로 적힌 과제라 풀이 코드는 싣지 않았다

#### 한 번에 정리
보내는 쪽은 형식을 지키고, 받는 쪽은 형식이 깨질 때를 대비한다.
- ⚠ 두 보드가 같은 단위(g)를 쓰는지 꼭 맞춘다. 숫자만 보고는 틀린 것을 알기 어렵다

### 8교시 · 데이터 전송 설계와 성능 분석

**키워드**: `전송 시간`, `ASCII`, `Binary`, `고정소수점`, `int16_t`, `Header`, `struct.unpack`, `Sequence Number`, `millis`, `Blocking`, `Bottleneck`, `binary_sequence_rx.py`

**개요**: "1초에 1000번 보내라" 가 가능한지 계산하고 재 보는 교시다. 글자로 보내면 527번에서 막히고, 같은 값을 8바이트로 줄이면 1000번이 된다. 마지막으로 번호를 붙여 빠진 메시지를 찾는다.

**핵심 용어**
- **고정소수점(fixed-point)**: 소수에 1000 을 곱해 정수로 보내는 방법 (−1.234 → −1234)
- **헤더(Header)**: 메시지의 시작을 알리는 약속된 바이트 (`AA 55`)
- **페이로드(payload)**: 헤더를 뺀 실제 데이터
- **일련번호(Sequence Number)**: 메시지마다 1씩 늘어나는 번호 — 빠진 것을 찾는 데 쓴다
- **병목(Bottleneck)**: 전체 속도를 제한하는 가장 느린 부분
- **Blocking**: 버퍼에 자리가 날 때까지 함수가 멈춰 기다리는 것

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `millis()` | `if (millis() - previousTime >= 10)` | ESP32 가 켜진 뒤 지난 시간(ms) |
| `Serial.write()` | `Serial.write(packet, sizeof(packet))` | 바이트 묶음을 그대로 보내기 |
| `memcpy()` | `memcpy(packet + 2, ACC, sizeof(ACC))` | 메모리의 값을 그대로 복사 |
| `ser.read_until()` | `ser.read_until(b"\xAA\x55")` | 헤더가 나올 때까지 읽기 |
| `ser.read()` | `data = ser.read(8)` | 정해진 바이트 수만큼 읽기 |

**핵심 내용**

#### 전송 시간 계산
> 전송 시간 = 바이트 수 × 10 ÷ 보레이트 — 이 시간이 보내는 간격보다 짧아야 한다
- **22바이트 (3축 글자)** → 1.910ms
- **49바이트 (6축 글자)** → 4.253ms
- **8바이트 (3축 이진수)** → 0.694ms
- **판단** → 간격 10ms 면 모두 가능. 1ms 면 8바이트만 가능 (최대 11바이트)

#### 해결 방법 두 가지
> 길을 넓히거나(보레이트), 짐을 줄이거나(메시지 크기)
- **보레이트 올리기** → 230,400 이면 22바이트도 0.955ms. 대신 배선과 잡음에 민감해진다
- **이진수로 보내기** → `"-1.234"` 6바이트 → 정수 −1234 는 2바이트
- **특징만 보내기** → 평균 · RMS 처럼 계산한 결과만 보낸다 (Day 5)

#### 이진 메시지의 경계
> 줄바꿈이 없으니 "시작 표시 + 정해진 길이" 로 메시지를 구분한다
- **구조** → `AA 55` + X · Y · Z (각 2바이트) = 8바이트
- **풀기** → `struct.unpack("<hhh", data[2:])` 다음 1000 으로 나누기
- ⚠ 데이터 안에 우연히 `AA 55` 가 나올 수 있다. 실제 제품은 길이 · 검사값(CRC)을 더한다

#### 일련번호로 누락 찾기
> 다음 번호 = (앞 번호 + 1) % 1000 — 받은 번호가 다르면 빠진 것이다
- **예** → 101 다음에 103 → 1개 누락. 999 다음에 2 → 2개 누락 (0 과 1)
- **왜 필요한가** → 1초에 1000개를 받았다는 것만으로는 빠진 것이 없다고 말할 수 없다
- ⚠ 정확히 1000개가 연속으로 빠지면 번호가 다시 맞아서 찾지 못한다

**기본 사용형태**
```python
data = ser.read(8)
x, y, z = struct.unpack("<hhh", data[2:])
ax = x / 1000.0
```

**연결**
- [C D3·2교시 패딩 · 정렬 · 공용체 · 열거형](#/c/3/2) — 바이트를 메모리에 놓는 규칙
- [C D4·3교시 바이너리 I/O](#/c/4/3) — 글자 대신 이진수로 저장하기
- [MCU D3·3교시 멀티플렉싱과 타이머](#/mcu/3/3) — `delay()` 없이 주기 맞추기

**상세 학습**
#### 이 교시에서 답하는 질문
"1ms 마다 보내라고 코드를 썼는데 왜 1초에 527개밖에 안 올까?" 한 개를 보내는 데 1.910ms 가 걸리기 때문이다. 2분 걸리는 버스를 1분마다 출발시켜 봐야 정류장에 버스가 밀릴 뿐이다.

#### 개념 1 · 보내는 시간과 간격 비교하기

![메시지별 전송 시간과 1ms 간격](assets/fig/ms/d3-txtime.svg)

##### 🔎 왜 이렇게 되나
- ① UART 는 1바이트에 10비트를 쓰므로 1초에 11,520바이트가 한계다
- ② 22바이트 메시지라면 11,520 ÷ 22 = 523.6개가 이론상 최대다
- ③ 더 자주 보내면 보내기 버퍼가 가득 차고, `Serial.print()` 가 자리가 날 때까지 멈춘다
- ④ 그래서 1ms 간격이 저절로 약 1.9ms 로 늘어난다
- ⚠ 측정값 527.13 이 이론값 523.6 보다 큰 것은 버퍼와 측정 구간의 영향이다. 한계를 넘은 것이 아니다

#### 개념 2 · 이진 메시지 — 글 대신 숫자를 그대로 싣기
"마이너스 일 점 이삼사" 를 글자로 쓰면 6칸이 필요하지만, 숫자 −1234 를 그대로 실으면 2칸이면 된다.

![일련번호가 있는 10바이트 메시지](assets/fig/ms/d3-packet.svg)

| 표현 | −1.234 의 크기 |
|---|---|
| 글자 | 6바이트 |
| `float32` | 4바이트 |
| `int16_t` × 1000 | 2바이트 (−32.768 ~ +32.767 까지) |

#### 코드로 확인 1 · ascii_periodic_tx.ino — 밀리지 않는 주기 만들기
```cpp
uint32_t previousTime;
void setup() {
  Serial.begin(115200);
  previousTime = millis();
}
void loop() {
  if (millis() - previousTime >= INTERVAL_MS) {
    previousTime += INTERVAL_MS;          // 지금 시각이 아니라 간격만큼 더한다
    Serial.print(MESSAGE);
  }
}
```
- **무엇을 하나**: 정해진 간격마다 같은 글자를 보낸다
- **왜 `delay(10)` 이 아닌가**: `delay` 는 처리 시간만큼 매번 밀린다. 100번 보내면 밀린 시간이 100번 쌓인다
- **어려운 줄**: `previousTime += INTERVAL_MS` 는 "다음 약속 시각" 을 정하는 줄이다. Day 4 의 목표 시각과 같은 생각이다

#### 코드로 확인 2 · ascii_sensor_rx.py — 받는 속도 재기
```python
total_bytes = 0
start = perf_counter()
for _ in range(SAMPLES):
    data = ser.readline()
    if not data.endswith(b"\n"):
        raise RuntimeError("Receive Timeout")
    ax, ay, az = map(float, data.decode().strip().split(","))
    total_bytes += len(data)
elapsed = perf_counter() - start
print(f"{SAMPLES / elapsed:.2f} Hz, {total_bytes / elapsed:.2f} B/s")
```
- **무엇을 하나**: 500개를 받는 시간과 바이트 수를 재서 1초당 개수와 양을 계산한다
- **왜 첫 줄을 버리나**: 측정 전에 `ser.readline()` 을 한 번 부르는 것은 잘린 첫 줄을 버리고 경계를 맞추기 위해서다
- **왜 도중에 `print` 하지 않나**: 화면에 쓰는 시간이 측정에 섞이기 때문이다

#### 코드로 확인 3 · binary_periodic_tx.ino 와 rx.py — 8바이트로 줄이기
```cpp
const int16_t ACC[3] = {-1234, -1567, -1890};
uint8_t packet[8] = {0xAA, 0x55};
// setup() 에서
memcpy(packet + 2, ACC, sizeof(ACC));      // 헤더 2칸 뒤에 6바이트
// loop() 에서
Serial.write(packet, sizeof(packet));
```
```python
if not ser.read_until(HEADER).endswith(HEADER):   # 첫 헤더 찾기
    raise RuntimeError("Header Not Found")
if len(ser.read(6)) != 6:                         # 그 메시지는 버리고 경계 맞추기
    raise RuntimeError("Receive Timeout")
for _ in range(SAMPLES):
    data = ser.read(8)
    if data[:2] != HEADER:
        raise RuntimeError("Invalid Header")
    x, y, z = struct.unpack("<hhh", data[2:])
    ax, ay, az = x / 1000.0, y / 1000.0, z / 1000.0
```
- **무엇을 하나**: 숫자를 바이트 그대로 보내고, 받는 쪽에서 다시 소수로 되돌린다
- **어려운 줄 1**: `memcpy(packet + 2, …)` 는 packet 의 세 번째 칸부터 채우라는 뜻이다
- **어려운 줄 2**: `Serial.print()` 는 글자로 바꿔 보내고 `Serial.write()` 는 바이트를 그대로 보낸다
- **실행 확인**: 파이썬으로 같은 값을 묶어 보면 `2e fb e1 f9 9e f8` 이고, 풀면 −1234 · −1567 · −1890 이 나온다

#### 코드로 확인 4 · binary_sequence_rx.py — 빠진 번호 세기
```python
seq, x, y, z = struct.unpack("<Hhhh", data[2:])    # H = 부호 없는 16비트
if previous_seq is not None:
    expected_seq = (previous_seq + 1) % SEQ_MODULO
    if seq != expected_seq:
        sequence_errors += 1
        if seq != previous_seq:
            missing += (seq - expected_seq) % SEQ_MODULO
previous_seq = seq
```
- **무엇을 하나**: 와야 할 번호와 온 번호를 비교해 끊긴 횟수와 빠진 개수를 센다
- **어려운 줄**: `% SEQ_MODULO` 는 999 다음을 0 으로 돌려 준다. 뺄셈 뒤의 `%` 는 음수가 나와도 올바른 개수로 바꿔 준다
- **실행 확인**: 997, 998, 999, 0, 2, 3 을 넣으면 끊김 1번, 누락 1개로 센다

#### 코드로 확인 5 · 다섯 실험의 결과
| 실험 | 크기 | 간격 | 이론 전송 시간 | 목표 | 실측 |
|---|---|---|---|---|---|
| 1-1 글자 3축 | 22B | 10ms | 1.910ms | 100 Hz | 99.99 |
| 1-2 글자 6축 | 49B | 10ms | 4.253ms | 100 Hz | 100.00 |
| 2 글자 3축 | 22B | 1ms | 1.910ms | 1000 Hz | **527.13** |
| 3 이진 3축 | 8B | 1ms | 0.694ms | 1000 Hz | 1000.07 |
| 4 이진 + 번호 | 10B | 1ms | 0.868ms | 1000 Hz | 1000.03, 누락 0 |
- 실측은 교안의 값이다. 이론 전송 시간은 식으로 다시 계산해 확인했다

#### 한 번에 정리
크기 × 10 ÷ 보레이트를 먼저 계산 → 간격보다 길면 크기를 줄인다 → 번호를 붙여 누락을 확인한다.
- ⚠ 번호가 이어졌다고 값까지 맞다는 뜻은 아니다. 값이 깨졌는지는 검사값(CRC)으로 따로 확인한다
