## Day 2 — GPIO 입출력 · 모터 · 시간 측정 (교안 02)

### 1교시 · 브레드보드와 기초 회로

**키워드**: `브레드보드`, `저항`, `옴의 법칙`, `KCL`, `KVL`, `전압 분배`, `LED`, `순방향 전압`

**개요**: 코드를 쓰기 전에 필요한 회로 지식이다. 여기서 나온 식 네 개(옴 · KCL · KVL · 분압)로 LED 저항값과 5V 센서 연결 방법을 계산한다.

**핵심 용어**
- **브레드보드(breadboard)**: 납땜 없이 부품을 꽂아 회로를 만드는 판 — 가운데는 5칸씩, 바깥 전원 줄은 길게 이어져 있다
- **저항(resistor)**: 전류의 흐름을 방해해 양을 줄이는 부품 — 방향(극성)이 없다
- **순방향 전압(Vf)**: LED 가 켜질 때 LED 양 끝에 걸리는 전압 — 빨간 LED 는 약 2V 로 계산
- **노드(node)**: 회로에서 선이 만나는 점

**핵심 내용**

#### 옴의 법칙
> V = I × R — 같은 전압이면 저항이 클수록 전류가 작다
- **예** → 3.3V 에 220Ω 이면 15mA, 10kΩ 이면 0.33mA
- **LED 회로에서** → (3.3 − 2.0) ÷ 220 = 약 5.9mA. LED 몫 2.0V 를 먼저 뺀다
- ⚠ LED 를 저항 없이 연결하면 전류를 막을 것이 없어 LED 나 핀이 상한다

#### 키르히호프의 두 법칙
> KCL 은 "들어온 전류 = 나간 전류", KVL 은 "한 바퀴 돌면 전압의 합이 0"
- **KCL** → 부품을 여러 개 달았을 때 전체 전류를 더하는 근거 (15 + 0.33 = 15.33mA)
- **KVL** → 직렬로 연결한 부품이 전압을 나눠 갖는 근거
- **예** → 3V 에 220Ω 두 개를 직렬로 → 6.82mA, 각각 1.5V

#### 전압 분배
> Vout = Vin × R₂ ÷ (R₁ + R₂) — 저항 두 개의 비율로 원하는 전압을 만든다
- **왜** → 5V 를 내보내는 센서를 3.3V 까지만 견디는 라즈베리파이에 연결하려고
- **예** → 5V 에 10kΩ 두 개 → 2.5V, 전류 0.25mA
- **핵심 성질** → 비율이 같으면 전압은 같지만, 저항이 클수록 흐르는 전류가 작다

**연결**
- [EIO D1·2교시 하드웨어 준비와 전기적 주의](#/eio/1/2) — 같은 보드의 전압 · 전류 한계

**상세 학습**
#### 이 교시에서 답하는 질문
"LED 에 왜 저항을 붙이고, 5V 센서는 왜 바로 꽂으면 안 될까?" 두 질문 모두 전압과 전류를 계산하면 답이 나온다.

#### 개념 1 · 저항 값 읽기 — 색 두 개는 숫자, 셋째는 0 의 개수
- 빨 · 빨 · 갈 → 2, 2, ×10 → 220Ω
- 주 · 주 · 갈 → 3, 3, ×10 → 330Ω
- 갈 · 검 · 주 → 1, 0, ×1000 → 10kΩ

#### 개념 2 · 전압 분배 — 계단을 두 칸으로 나누기
5V 높이의 계단을 저항 두 개가 나눠 가진다. 같은 저항이면 반씩 나눠 가운데 높이가 2.5V 가 된다.

![전압 분배 회로](assets/fig/ms/d2-divider.svg)

##### 🔎 왜 이렇게 되나
- ① 두 저항은 직렬이라 같은 전류가 흐른다: I = Vin ÷ (R₁ + R₂)
- ② 가운데 점의 전압은 R₂ 에 걸리는 전압이다: Vout = I × R₂
- ③ ①을 ②에 넣으면 분압 식이 나온다
- ④ 220Ω 두 개도 2.5V 지만 전류가 11.36mA 로 10kΩ 두 개(0.25mA)의 약 45배다. 센서 출력 핀에 부담을 준다
- ⚠ 저항이 아무리 커도 되는 것은 아니다. 너무 크면 입력 신호가 느려지고 잡음에 약해진다

#### 한 번에 정리
전류 = 전압 ÷ 저항. LED 는 자기 몫 2V 를 빼고 계산. 5V 신호는 저항 두 개로 나눠서 받는다.
- ⚠ 브레드보드에서 같은 줄 5칸은 이미 이어져 있다. 저항의 두 다리를 같은 줄에 꽂으면 저항이 없는 것과 같다

### 2교시 · GPIO 의 전기적 특성

**키워드**: `GPIO`, `논리 레벨`, `3.3V`, `VIL`, `VIH`, `Source`, `Sink`, `공통 GND`, `과전류`

**개요**: GPIO 핀이 몇 볼트를 0 과 1 로 읽는지, 전류를 얼마나 낼 수 있는지, 연결할 때 무엇을 조심해야 하는지 정리한다. 핀을 태우지 않기 위한 교시다.

**핵심 용어**
- **GPIO(General Purpose Input/Output)**: 프로그램으로 입력 · 출력을 정하는 신호 핀
- **논리 레벨(logic level)**: 어떤 전압을 HIGH(1) · LOW(0) 로 볼지의 약속 — 라즈베리파이는 3.3V
- **Source 전류**: HIGH 인 핀에서 부품 쪽으로 흘러 나가는 전류
- **Sink 전류**: LOW 인 핀으로 흘러 들어오는 전류
- **공통 GND(Common Ground)**: 두 장치의 0V 기준을 같게 맞추는 연결

**핵심 내용**

#### 입력 논리 레벨
> 0.8V 이하면 LOW, 2.0V 이상이면 HIGH, 그 사이는 보장하지 않는다
- **예** → 2.5V 는 HIGH 로 읽힌다. 1.5V 는 어느 쪽이 될지 모른다
- **왜** → 분압한 2.5V 신호를 써도 되는 근거가 이 표다
- ⚠ 5V 신호를 GPIO 에 직접 넣지 않는다. 핀이 손상된다

#### 출력 전류의 한계
> GPIO 는 힘을 내는 핀이 아니라 신호를 보내는 핀이다
- **핵심 성질** → 부품이 전류를 많이 끌어가면 핀 전압이 3.3V 보다 낮아진다
- **예** → 내부 저항을 50Ω 으로 가정하고 10Ω 을 달면 핀 전압은 0.55V 까지 떨어진다
- **대책** → 모터처럼 전류가 큰 부품은 드라이버와 별도 전원을 쓴다
- ⚠ 구동 강도(Drive Strength)를 8mA 로 설정해도 전류가 8mA 로 제한되지 않는다

#### 연결할 때의 세 가지 금지
> 과전압 · 과전류 · 출력끼리 연결 — 셋 다 핀을 망가뜨린다
- **과전압** → 5V 출력 → 분압하거나 레벨 변환 회로를 쓴다
- **과전류** → 모터 직접 연결 → 드라이버를 쓴다
- **출력 충돌** → HIGH 핀과 LOW 핀을 바로 이으면 합선이다 → 출력에서 입력 방향으로만 연결한다
- ⚠ 순서: 전원 끄기 → GND 와 핀 번호 확인 → 신호선 연결 → 전원 켜기

**연결**
- [EIO D1·2교시 하드웨어 준비와 전기적 주의](#/eio/1/2) — 같은 주의를 Pi 4 에서 정리
- [EIO D2·3교시 레지스터 직접 접근 비교](#/eio/2/3) — 핀을 움직이는 더 낮은 단계

**상세 학습**
#### 이 교시에서 답하는 질문
"HIGH 로 설정하면 핀은 항상 3.3V 일까?" 아니다. 무엇을 연결했는지에 따라 달라진다.

#### 개념 1 · 0 과 1 의 기준 — 가운데는 비워 둔 구역

![GPIO 입력 논리 레벨](assets/fig/ms/d2-level.svg)

##### 🔎 왜 이렇게 되나
- ① 실제 전압은 늘 조금씩 흔들린다
- ② 기준이 한 점(예: 1.65V)이면 그 근처에서 0 과 1 이 정신없이 바뀐다
- ③ 그래서 "확실히 0" 과 "확실히 1" 사이를 떨어뜨려 두었다
- ⚠ 가운데 전압은 "절반" 이라는 뜻이 아니라 "결과를 약속하지 않는다" 는 뜻이다

#### 개념 2 · 핀 전압이 떨어지는 이유 — 수도꼭지의 수압
수도꼭지를 여러 개 틀면 물줄기가 약해지듯, 전류를 많이 끌어 쓰면 핀 전압이 내려간다. 핀 안에도 저항이 있어서 전압을 나눠 갖기 때문이다.

| 부하 저항 | 3.3V 를 유지하려면 필요한 전류 |
|---|---|
| 10kΩ | 0.33mA |
| 1kΩ | 3.3mA |
| 100Ω | 33mA |
| 10Ω | 330mA (핀이 낼 수 없다) |
- 내부 저항 50Ω 가정: I = 3.3 ÷ (50 + 10) = 55mA → 핀 전압 = 55mA × 10Ω = 0.55V
- ⚠ 계산으로만 확인한다. 10Ω · 100Ω 을 핀과 GND 사이에 직접 연결하면 핀이 손상될 수 있다

#### 개념 3 · 공통 GND — 높이를 재는 바닥 맞추기
전압은 "GND 에서 얼마나 높은가" 다. 두 보드의 바닥 높이가 다르면 3.3V 라는 말이 서로 다른 뜻이 된다. 그래서 신호선을 잇기 전에 GND 를 먼저 잇는다. 3.3V · 5V 전원 핀끼리는 잇지 않는다.

#### 한 번에 정리
입력은 0.8V 와 2.0V 가 기준, 출력은 신호용, 두 장치는 GND 를 먼저 연결.
- ⚠ 핀 배치가 같아도 Pi 3 · 4 용 GPIO 코드가 Pi 5 에서 모두 돌지는 않는다 (다음 교시의 라이브러리 표)

### 3교시 · 디지털 출력과 gpiozero

**키워드**: `gpiozero`, `LED`, `DigitalOutputDevice`, `정논리`, `부논리`, `active_high`, `toggle`, `lgpio`, `led_on_off.py`

**개요**: 파이썬으로 핀을 켜고 끄는 첫 코드다. 라즈베리파이 4 와 5 에서 모두 되는 gpiozero 를 쓴다. 회로가 HIGH 에서 켜지는지 LOW 에서 켜지는지에 따라 설정 한 칸이 달라진다.

**핵심 용어**
- **gpiozero**: LED · 버튼 · 모터를 "물건 이름" 으로 다루게 해 주는 파이썬 라이브러리
- **정논리(Active High)**: 핀이 HIGH 일 때 켜지는 회로
- **부논리(Active Low)**: 핀이 LOW 일 때 켜지는 회로 — LED 의 다른 쪽이 3.3V 에 연결됨
- **BCM 번호**: 칩 기준의 GPIO 번호 (GPIO14) — 보드의 물리 핀 번호(8번)와 다르다
- **Pin Factory**: gpiozero 가 실제 핀 제어를 맡기는 부품 — 이 실습은 lgpio

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `LED()` | `led = LED(14, active_high=True)` | GPIO14 의 LED 를 다루는 물건 만들기 |
| `led.on()` | `led.on()` | 켜기 (끄기는 `led.off()`) |
| `led.toggle()` | `led.toggle()` | 지금 상태를 반대로 |
| `DigitalOutputDevice()` | `DigitalOutputDevice(14, initial_value=False)` | LED 가 아닌 출력까지 쓰는 범용 버전 |
| `DigitalOutputDevice.value` | `gpio14.value = 1` | 1 = 활성, 0 = 비활성 |

**핵심 내용**

#### gpiozero 를 쓰는 이유
> 핀 번호가 아니라 장치 이름으로 코드를 쓰는 라이브러리 — Pi 4 와 Pi 5 에서 같은 코드가 돈다
- **RPi.GPIO** → 예전에 가장 많이 쓰던 것. Pi 5 의 새 칩(RP1)을 지원하지 않는다
- **흐름** → `led.on()` → gpiozero → lgpio → 핀이 HIGH
- ⚠ 인터넷의 예전 예제는 RPi.GPIO 가 많다. Pi 5 에서 오류가 나면 이것부터 의심한다

#### 정논리와 부논리
> 켜지는 전압이 HIGH 냐 LOW 냐의 차이 — 회로가 정하고, 코드는 `active_high` 로 알려 준다
- **정논리** → 핀 → 저항 → LED → GND. `active_high=True`
- **부논리** → 3.3V → 저항 → LED → 핀. `active_high=False`
- **핵심 성질** → 설정을 맞추면 두 회로 모두 `on()` 이 "켜기" 가 된다
- ⚠ 설정이 틀리면 `on()` 에 꺼지고 `off()` 에 켜진다. 오류 메시지는 없다

#### 깜빡임과 주파수
> f = 1 ÷ (켜진 시간 + 꺼진 시간) — 약 50 Hz 를 넘으면 계속 켜진 것처럼 보인다
- **예** → 20ms + 20ms = 25 Hz(떨려 보임) · 10ms + 10ms = 50 Hz(계속 켜져 보임)
- **왜** → 눈의 잔상 때문이다. LED 는 실제로 계속 깜빡이고 있다
- **6교시에서** → 이 성질로 밝기를 조절한다 (PWM)

**기본 사용형태**
```python
from gpiozero import LED
from time import sleep
led = LED(14)          # GPIO14, 정논리가 기본값
while True:
    led.on();  sleep(1)
    led.off(); sleep(1)
```

**연결**
- [EIO D2·1교시 libgpiod v2 구조와 첫 출력](#/eio/2/1) — 같은 일을 C 로
- [MCU D1·3교시 Digital Output](#/mcu/1/3) — ESP32 의 `digitalWrite()`

**상세 학습**
#### 이 교시에서 답하는 질문
"`on()` 이라고 썼는데 LED 가 꺼지는 이유는?" 코드의 on 은 전압이 아니라 "활성" 이라는 뜻이기 때문이다.

#### 개념 1 · 두 가지 켜기 — 켜는 쪽이 위냐 아래냐
정논리는 핀이 전류를 밀어내서 켜고, 부논리는 핀이 전류를 받아들여서 켠다. 회로를 먼저 보고 `active_high` 를 정한다.
##### 🔎 왜 이렇게 되나
- ① LED 는 양 끝의 전압 차이가 있어야 켜진다
- ② 정논리 회로의 반대쪽은 0V 이므로 핀이 3.3V 여야 차이가 생긴다
- ③ 부논리 회로의 반대쪽은 3.3V 이므로 핀이 0V 여야 차이가 생긴다
- ⚠ `value` 는 전압이 아니다. 부논리에서 `value = 1` 이면 핀은 LOW 다

#### 코드로 확인 1 · gpio_pin_control.py — 범용 클래스로 켜고 끄기
```python
from gpiozero import DigitalOutputDevice
from time import sleep
gpio14 = DigitalOutputDevice(14, active_high=True)
while True:
    gpio14.value = 1       # HIGH (3.3V)
    sleep(1)
    gpio14.value = 0       # LOW (0V)
    sleep(1)
```
- **무엇을 하나**: GPIO14 를 1초마다 켜고 끈다
- **왜 필요한가**: LED 가 아닌 부품(모터 드라이버, 초음파 센서의 Trig)도 이 클래스로 다룬다. 6 · 7교시에 다시 나온다
- **줄이는 방법**: 반복문 안을 `gpio14.toggle()` 과 `sleep(1)` 두 줄로 바꿔도 같다

#### 코드로 확인 2 · led_on_off.py — LED 클래스로 바꾸기
```python
led = LED(14, active_high=True)
while True:
    led.on()
    sleep(0.1)       # 켜진 시간
    led.off()
    sleep(0.8)       # 꺼진 시간
```
- **무엇을 하나**: 같은 핀을 켜고 끄지만 이름이 LED 라서 읽기 쉽다
- **어려운 줄**: `LED` 는 `DigitalOutputDevice` 를 물려받은 클래스다. 전기적으로는 똑같이 동작한다
- **바꿔 보기**: 두 `sleep()` 을 0.01 로 줄이면 50 Hz 라 깜빡임이 거의 보이지 않는다

#### 코드로 확인 3 · led_on_off_active_low.py — 이상한 점 찾기
```python
led14 = LED(14, active_high=True)      # 정논리 회로
led15 = LED(15, active_high=False)     # 부논리 회로 → False 로 고쳐야 한다
while True:
    led14.on()
    led15.off()
    sleep(2)
```
- **무엇을 하나**: 한쪽은 정논리, 다른 쪽은 부논리로 연결한 LED 두 개를 다룬다
- **퀴즈의 답**: 교안의 원래 코드는 `led15` 도 `active_high=True` 였다. 그러면 `off()` 가 핀을 LOW 로 만들어 LED 가 켜진다

#### 코드로 확인 4 · 세 번 깜빡이고 쉬기
```python
while True:
    for i in range(3):
        led.on();  sleep(0.2)
        led.off(); sleep(0.2)
    sleep(2)
```
- **무엇을 하나**: 짧게 세 번 깜빡이고 2초 쉬는 신호를 반복한다
- **어려운 줄**: `sleep(2)` 의 들여쓰기가 `for` 와 같은 깊이다. 한 칸 더 들어가면 깜빡일 때마다 2초를 쉰다

#### 한 번에 정리
회로를 본다 → 정논리 · 부논리를 정한다 → `LED(핀, active_high=…)` → `on()` · `off()`.
- ⚠ 코드의 14 는 물리 핀 14번이 아니라 GPIO14(물리 핀 8번)다

### 4교시 · 디지털 입력과 풀업 · 풀다운

**키워드**: `Button`, `DigitalInputDevice`, `풀다운`, `풀업`, `pull_up`, `active_state`, `is_pressed`, `플로팅`, `pushsw_led.py`

**개요**: 버튼을 읽는 교시다. 버튼을 **놓았을 때**의 값을 저항이 정해 주어야 한다는 것이 핵심이고, 그 방식을 `pull_up` 과 `active_state` 로 코드에 알려 준다.

**핵심 용어**
- **풀다운(Pull-down)**: 평소 값을 0V 로 잡아 두는 저항 — 누르면 HIGH
- **풀업(Pull-up)**: 평소 값을 3.3V 로 잡아 두는 저항 — 누르면 LOW
- **플로팅(floating)**: 핀이 어디에도 연결되지 않아 값이 제멋대로 바뀌는 상태
- **내부 풀 저항**: 라즈베리파이 안에 있어 코드로 켤 수 있는 풀업 · 풀다운

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `Button()` | `Button(18, pull_up=False)` | 버튼을 다루는 물건 만들기 |
| `Button.is_pressed` | `if button.is_pressed:` | 지금 눌려 있으면 True |
| `DigitalInputDevice()` | `DigitalInputDevice(18, pull_up=None, active_state=True)` | 버튼이 아닌 입력까지 쓰는 범용 버전 |
| `DigitalInputDevice.value` | `sw.value` | 활성이면 1, 아니면 0 |

**핵심 내용**

#### 풀 저항
> 버튼을 놓았을 때 핀의 전압을 정해 주는 저항 — 없으면 값이 떠다닌다(플로팅)
- **풀다운** → 놓음 0V · 누름 3.3V
- **풀업** → 놓음 3.3V · 누름 0V
- **핵심 성질** → 저항 대신 전선으로 GND 에 이으면, 누르는 순간 3.3V 와 GND 가 합선된다
- ⚠ 저항은 "평소 값을 정하는 역할" 과 "누를 때 합선을 막는 역할" 을 함께 한다

#### pull_up 과 active_state
> pull_up 은 내부 저항 설정, active_state 는 "어느 전압을 눌림으로 볼지" 설정
- **`pull_up=False`** → 내부 풀다운을 켠다. 누르면 HIGH 이고 `is_pressed` 가 True
- **`pull_up=True`** → 내부 풀업을 켠다. 누르면 LOW 지만 `is_pressed` 는 똑같이 True
- **`pull_up=None`** → 외부 저항이 있을 때. 이때만 `active_state` 를 **반드시** 적는다
- ⚠ `pull_up=False` 와 `active_state=True` 를 함께 쓰면 `PinInvalidState` 오류가 난다

**기본 사용형태**
```python
from gpiozero import LED, Button
led = LED(14)
button = Button(18, pull_up=None, active_state=True)   # 외부 풀다운 모듈
led.value = button.is_pressed
```

**연결**
- [EIO D2·4교시 디지털 입력과 bias](#/eio/2/4) — 같은 풀업 · 풀다운을 C 로
- [MCU D1·5교시 Digital Input](#/mcu/1/5) — ESP32 의 `INPUT_PULLUP`

**상세 학습**
#### 이 교시에서 답하는 질문
"버튼을 누르지 않았을 때 핀은 몇 볼트일까?" 아무것도 연결되지 않으면 답이 없다. 그 답을 만들어 주는 것이 풀 저항이다.

#### 개념 1 · 풀 저항 — 문에 달린 용수철
용수철이 달린 문은 밀지 않으면 늘 닫힌다. 풀 저항도 버튼을 누르지 않으면 핀을 정해진 쪽으로 돌려놓는다.

![풀다운과 풀업 회로](assets/fig/ms/d2-pull.svg)

##### 🔎 왜 이렇게 되나
- ① 버튼을 놓으면 저항에 전류가 흐르지 않는다
- ② 전류가 0 이면 저항 양 끝의 전압 차이도 0 이다 (V = I × R)
- ③ 그래서 저항 아래쪽이 0V 면 위쪽, 즉 핀도 0V 가 된다
- ④ 누르면 핀이 3.3V 에 바로 연결되고, 저항이 GND 로 새는 전류를 작게 막아 준다
- ⚠ "저항이 있으니 핀 전압이 낮아진다" 는 생각은 틀렸다. 전류가 흐를 때만 전압이 나뉜다

#### 코드로 확인 1 · digital_input.py — 버튼 값 보기
```python
from gpiozero import DigitalInputDevice
from time import sleep
sw = DigitalInputDevice(18, pull_up=None, active_state=True)
while True:
    print(sw.value, sw.is_active)     # 놓음: 0 False   누름: 1 True
    sleep(0.1)
```
- **무엇을 하나**: 0.1초마다 버튼 값을 화면에 보여 준다
- **왜 필요한가**: LED 까지 연결하기 전에 버튼 배선이 맞는지 이것만 따로 확인한다
- **어려운 줄**: `pull_up=None` 은 "저항이 이미 모듈에 있으니 내부 저항은 쓰지 마라" 는 뜻이다

#### 코드로 확인 2 · pushsw_led.py — 누르면 켜지기
```python
led = LED(14, active_high=True)
button = Button(18, pull_up=None, active_state=True)
while True:
    if button.is_pressed:
        led.on()
    else:
        led.off()
    sleep(0.01)
```
- **무엇을 하나**: 버튼이 눌려 있는 동안만 LED 를 켠다
- **왜 `sleep(0.01)` 인가**: 없으면 1초에 수만 번 확인하느라 CPU 를 다 쓴다. 10ms 면 사람에게는 즉시처럼 느껴진다
- **설정 오류 확인**: 가짜 핀(gpiozero 의 MockFactory)으로 네 가지 조합을 만들어 봤다

| 설정 | 결과 |
|---|---|
| `pull_up=None, active_state=True` | 정상 |
| `pull_up=False` | 정상 |
| `pull_up=None` 만 | 오류 (active_state 를 적으라고 함) |
| `pull_up=False, active_state=True` | 오류 (둘 다 정할 수 없음) |

#### 한 번에 정리
외부 저항이 있으면 `pull_up=None` + `active_state`, 없으면 `pull_up=True` 또는 `False` 하나만.
- ⚠ 교안 111쪽의 버튼 시간 측정 코드는 `pull_up=False, active_state=True` 로 되어 있어 그대로 실행하면 오류가 난다. 외부 풀다운 회로이므로 `pull_up=None` 으로 고친다

### 5교시 · 입력을 기다리는 방법 — Polling · Event · 디바운싱

**키워드**: `Polling`, `Event`, `Blocking`, `콜백`, `when_pressed`, `wait_for_press`, `Thread`, `Busy Waiting`, `채터링`, `디바운싱`, `bounce_time`

**개요**: LED 를 깜빡이면서 버튼도 읽으려 하면 버튼을 놓치기 쉽다. "입력을 어떻게 알아내나" 와 "기다리는 동안 다른 일을 할 수 있나" 를 나눠 생각하면 해결된다.

**핵심 용어**
- **폴링(Polling)**: 프로그램이 직접 반복해서 값을 확인하는 방식
- **이벤트(Event)**: 값이 바뀌었을 때 알림을 받아 처리하는 방식
- **블로킹(Blocking)**: 조건이 될 때까지 다음 줄로 넘어가지 못하고 기다리는 상태
- **콜백(Callback) 함수**: 미리 등록해 두면 일이 생겼을 때 대신 불러 주는 함수
- **스레드(Thread)**: 한 프로그램 안에서 따로 진행되는 실행 흐름
- **채터링(Chattering)**: 버튼을 한 번 눌러도 접점이 떨려 여러 번 눌린 것처럼 보이는 현상
- **디바운싱(Debouncing)**: 채터링을 무시하도록 처리하는 일

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `Button.when_pressed` | `button.when_pressed = on_pressed` | 눌렸을 때 실행할 함수 등록 |
| `Button.wait_for_press()` | `button.wait_for_press()` | 눌릴 때까지 기다리기 |
| `signal.pause()` | `pause()` | 프로그램을 끝내지 않고 이벤트만 기다리기 |

**핵심 내용**

#### 폴링 주기와 놓치는 입력
> 확인하는 간격보다 짧은 입력은 놓칠 수 있다
- **예** → LED 를 1초 켜고 1초 끄면서 확인하면 간격이 2초다. 그 사이 짧게 누르면 모른다
- **해결** → 간격을 줄이거나(10ms), 이벤트를 쓴다
- ⚠ 원인은 폴링이 아니라 **긴 간격**이다. `sleep(1)` 이 간격을 늘려 놓았다

#### 이벤트와 블로킹은 다른 이야기
> 하나는 "어떻게 알아내나", 하나는 "기다리는 동안 멈추나"
- **`while not … : pass`** → 폴링 + 멈춤. CPU 를 계속 쓴다 (Busy Waiting)
- **`wait_for_press()`** → 이벤트 + 멈춤. CPU 는 쉬지만 다음 줄은 실행되지 않는다
- **`when_pressed`** → 이벤트 + 멈추지 않음. 메인 코드는 계속 돈다
- **시간 비교 폴링** → 폴링 + 멈추지 않음. `perf_counter()` 로 때가 됐는지만 본다

#### 콜백 등록
> `button.when_pressed = on_pressed` — 괄호 없이 함수 자체를 맡겨 두는 것
- **괄호 있음** → 지금 바로 실행한다
- **괄호 없음** → 나중에 실행하라고 이름만 건네준다
- ⚠ `button.when_pressed = on_pressed()` 는 한 번 실행한 결과(None)를 등록한다. 버튼을 눌러도 반응이 없다

#### 디바운싱
> 처음 바뀐 뒤 잠깐 동안의 변화는 무시한다 — 보통 10 ~ 50ms
- **소프트웨어** → `Button(…, bounce_time=0.05)`
- **하드웨어** → 저항 10kΩ + 커패시터 1μF 필터 (τ = R × C = 10ms)
- ⚠ 시간을 너무 길게 잡으면 빠르게 두 번 누른 것을 한 번으로 센다

**기본 사용형태**
```python
button = Button(18, pull_up=None, active_state=True, bounce_time=0.05)
def on_pressed():
    print("눌림")
button.when_pressed = on_pressed      # 괄호 없음
```

**연결**
- [EIO D2·5교시 엣지 이벤트와 poll()](#/eio/2/5) — 커널이 알려 주는 이벤트를 C 로 받기
- [MCU D1·6교시 Interrupt](#/mcu/1/6) — ESP32 의 인터럽트와 같은 생각
- [LINUX D5·1교시 쓰레드 기초](#/linux/5/1) — 실행 흐름이 여러 개라는 뜻

**상세 학습**
#### 이 교시에서 답하는 질문
"RED LED 를 1초 간격으로 깜빡이면서, 버튼을 누르면 GREEN LED 가 바로 켜지게 하려면?" 처음 코드는 최대 2초 늦거나 아예 놓친다.

#### 개념 1 · 놓치는 이유 — 2초에 한 번 문을 열어 보는 사람
택배가 왔는지 2초마다 한 번만 문을 열어 보면, 그 사이에 왔다 간 사람은 모른다. 초인종(이벤트)이 있으면 문을 계속 열어 볼 필요가 없다.

![2초 간격 폴링이 놓치는 입력](assets/fig/ms/d2-polling.svg)

##### 🔎 왜 이렇게 되나
- ① `sleep(1)` 동안 프로그램은 아무 줄도 실행하지 않는다
- ② 켜고 1초, 끄고 1초를 쉬므로 버튼 확인은 2초에 한 번이다
- ③ 두 확인 시점 사이에 눌렀다 떼면 확인할 때는 이미 놓은 상태다
- ④ 이벤트 방식은 다른 실행 흐름이 변화를 지켜보다가 함수를 불러 준다
- ⚠ 콜백 안에서 `sleep()` 을 길게 쓰면 이번에는 다음 이벤트 처리가 밀린다. 콜백은 짧게 쓴다

#### 코드로 확인 1 · polling_busy_waiting.py 와 event_waiting.py — 기다리는 두 방법
```python
# polling_busy_waiting.py
print("Waiting...")
while not button.is_pressed:    # 계속 확인 (CPU 를 많이 씀)
    pass
print("Pressed")
```
```python
# event_waiting.py
print("Waiting...")
button.wait_for_press()         # 알림을 기다림 (CPU 를 거의 안 씀)
print("Pressed")
```
- **무엇을 하나**: 둘 다 버튼을 누를 때까지 멈춰 있다가 Pressed 를 출력한다
- **차이**: 위는 계속 물어보고, 아래는 연락을 기다린다. 결과는 같지만 CPU 사용량이 다르다
- **언제 쓰나**: "누르면 측정 시작" 처럼 기다리는 것 말고 할 일이 없을 때

#### 코드로 확인 2 · event_callback.py — 깜빡이면서 누름 세기
```python
led = LED(14)
button = Button(18, pull_up=None, active_state=True, bounce_time=0.05)
count = 0
def on_pressed():
    global count
    count += 1
    print(f"Pressed: {count}")
button.when_pressed = on_pressed
while True:
    led.toggle()
    sleep(1)
```
- **무엇을 하나**: LED 는 1초마다 바뀌고, 버튼을 누를 때마다 횟수를 출력한다
- **왜 필요한가**: 메인 코드가 `sleep(1)` 중이어도 콜백은 다른 흐름에서 실행되므로 입력을 놓치지 않는다
- **어려운 줄**: `global count` 는 "함수 밖에 있는 count 를 바꾸겠다" 는 선언이다. 빼면 오류가 난다

#### 코드로 확인 3 · non_blocking_polling.py — 멈추지 않는 폴링
```python
red, green = LED(14), LED(15)
button = Button(18, pull_up=None, active_state=True)
last = perf_counter()
while True:
    green.value = button.is_pressed     # 버튼은 10ms 마다 확인
    now = perf_counter()
    if now - last >= 1.0:               # 1초가 지났을 때만
        red.toggle()
        last = now
    sleep(0.01)
```
- **무엇을 하나**: 버튼은 자주 확인하고, RED LED 는 1초가 지났을 때만 바꾼다
- **왜 필요한가**: "1초 쉬기" 를 "1초가 지났는지 보기" 로 바꾸면 한 반복문에서 여러 일을 할 수 있다
- **어려운 줄**: `last = now` 가 기준 시각을 새로 잡는다. 빼면 1초 뒤부터 10ms 마다 깜빡인다

#### 코드로 확인 4 · 채터링 확인
```python
button = Button(18, pull_up=None, active_state=True, bounce_time=None)
count = 0
def on_pressed():
    global count
    count += 1
    print(f"Count: {count}")
button.when_pressed = on_pressed
pause()
```
- **무엇을 하나**: 10번 눌렀을 때 몇 번으로 세는지 본다. `bounce_time=0.05` 로 바꿔 다시 비교한다
- **왜 `pause()` 인가**: 이게 없으면 프로그램이 바로 끝나 콜백이 불릴 기회가 없다

#### 한 번에 정리
기다리기만 하면 `wait_for_press()`, 다른 일도 하면 `when_pressed` 나 시간 비교 폴링. 버튼에는 `bounce_time=0.05`.
- ⚠ 이벤트 방식이라고 늘 안 멈추는 것은 아니다. `wait_for_press()` 는 멈춘다

### 6교시 · PWM — LED 밝기 · DC 모터 · 서보

**키워드**: `PWM`, `Duty Cycle`, `PWMLED`, `PWMOutputDevice`, `H-Bridge`, `TB6612FNG`, `Servo`, `AngularServo`, `SG90`

**개요**: 핀은 0V 와 3.3V 밖에 못 낸다. 빠르게 껐다 켜면서 **켜진 시간의 비율**을 바꾸면 중간 밝기 · 중간 속도를 만들 수 있다. 서보는 같은 신호를 "각도 명령" 으로 읽는다.

**핵심 용어**
- **PWM(Pulse Width Modulation)**: 켜진 시간의 폭을 바꿔 평균 세기를 조절하는 방법
- **듀티 사이클(Duty Cycle)**: 한 주기에서 켜져 있는 시간의 비율 (%)
- **H-Bridge**: 스위치 네 개로 모터 전류의 방향을 바꾸는 회로
- **모터 드라이버(TB6612FNG)**: 작은 신호를 받아 모터에 큰 전류를 대신 흘려 주는 부품
- **서보 모터(servo, SG90)**: 지정한 각도로 가서 멈춰 있는 모터

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `PWMLED()` | `PWMLED(14, frequency=100)` | 밝기를 조절하는 LED |
| `PWMOutputDevice()` | `PWMOutputDevice(21, frequency=100)` | 모터 등에 쓰는 범용 PWM |
| `PWMOutputDevice.value` | `pwm.value = 0.5` | 듀티 50% (0.0 ~ 1.0) |
| `Servo()` | `Servo(26, initial_value=0)` | 위치를 -1 ~ 1 로 정하는 서보 |
| `AngularServo()` | `AngularServo(26, min_angle=0, max_angle=180)` | 위치를 각도로 정하는 서보 |

**핵심 내용**

#### 듀티 사이클
> 켜진 시간 ÷ 주기 × 100% — 주파수는 그대로 두고 켜진 비율만 바꾼다
- **예** → 100 Hz 는 주기 10ms. 50% 면 5ms 켜고 5ms 끈다
- **LED 에서** → 비율이 높을수록 평균 전류가 커져 밝아 보인다
- **모터에서** → 평균 전압 ≈ 모터 전원 × 듀티 (6V 의 50% → 3V)
- ⚠ 듀티를 두 배로 해도 회전 속도가 정확히 두 배가 되지는 않는다. 낮은 듀티에서는 아예 안 돌 수 있다

#### 모터 드라이버
> GPIO 는 명령만, 전류는 드라이버가 — 모터를 GPIO 에 직접 연결하지 않는다
- **방향** → AIN1 HIGH · AIN2 LOW 면 한 방향, 서로 바꾸면 반대 방향
- **속도** → PWMA 핀에 PWM 신호
- **켜기** → STBY 가 HIGH 여야 동작한다. LOW 면 모두 멈춘다
- ⚠ 방향을 바꿀 때는 완전히 멈춘 뒤 바꾼다. 전원 두 개(VCC 3.3V 신호용 · VM 모터용)의 GND 는 함께 연결한다

#### 서보의 펄스 폭
> 20ms 마다 오는 신호의 켜진 시간이 각도 명령이다 — 1.0ms 한쪽 끝, 1.5ms 가운데, 2.0ms 반대쪽 끝
- **`Servo`** → 값이 -1 · 0 · 1 이면 1.0 · 1.5 · 2.0ms
- **`AngularServo`** → 0 ~ 180도로 설정하면 30도는 약 1.17ms
- **DC 모터와의 차이** → DC 모터는 속도를, 서보는 위치를 명령한다
- ⚠ 각도 값은 명령일 뿐 실제로 잰 각도가 아니다. 실제 범위는 제품마다 다르다

**기본 사용형태**
```python
from gpiozero import PWMLED, Servo
led = PWMLED(14, frequency=100);  led.value = 0.2     # 밝기 20%
servo = Servo(26, initial_value=0); servo.value = 1   # 한쪽 끝으로
```

**연결**
- [EIO D3·1교시 소프트웨어 PWM 과 jitter](#/eio/3/1) — PWM 신호가 흔들리는 이유
- [EIO D3·4교시 서보와 패시브 부저](#/eio/3/4) — 같은 펄스 폭을 하드웨어 PWM 으로
- [EIO D3·5교시 DC 모터와 릴레이](#/eio/3/5) — 다른 드라이버로 모터 돌리기

**상세 학습**
#### 이 교시에서 답하는 질문
"켜기와 끄기밖에 못 하는 핀으로 밝기 20% 를 어떻게 만들까?" 3교시에서 본 "빠르게 깜빡이면 계속 켜진 것처럼 보인다" 를 이용한다.

#### 개념 1 · 듀티 사이클 — 수도꼭지를 빠르게 여닫기
수도꼭지를 1초에 100번 여닫는데 열린 시간이 절반이면, 양동이에는 절반의 속도로 물이 찬다. LED 의 밝기와 모터의 속도도 이 평균을 따른다.

![듀티 사이클 25 · 50 · 75%](assets/fig/ms/d2-pwm.svg)

##### 🔎 왜 이렇게 되나
- ① 눈은 1초에 50번이 넘는 깜빡임을 구분하지 못하고 평균 밝기로 느낀다
- ② 모터는 무거워서 전기가 끊긴 짧은 순간에도 계속 돈다. 그래서 평균 전압으로 도는 것과 비슷하다
- ③ 켜진 순간의 전압은 언제나 그대로다. 달라지는 것은 시간의 비율뿐이다
- ⚠ 주파수를 낮추면 평균은 같아도 깜빡임이 보이고 모터가 떨린다

#### 코드로 확인 1 · PWMLED — 서서히 밝아졌다 어두워지기
```python
led = PWMLED(14, frequency=100)
while True:
    for i in range(101):              # 0 → 100
        led.value = i / 100
        sleep(0.01)
    for i in range(99, 0, -1):        # 99 → 1
        led.value = i / 100
        sleep(0.01)
```
- **무엇을 하나**: 밝기를 1% 씩 올렸다가 다시 내린다
- **어려운 줄**: 내려가는 쪽이 99 에서 시작해 1 에서 끝나는 이유는 100 과 0 이 두 번 겹치지 않게 하려는 것이다
- **바꿔 보기**: 두 배 느리게 하려면 `sleep(0.02)`

#### 코드로 확인 2 · DC 모터 — 정회전 → 정지 → 역회전
```python
AIN1, AIN2, PWMA, STBY = 16, 20, 21, 25
ain1 = DigitalOutputDevice(AIN1)
ain2 = DigitalOutputDevice(AIN2)
pwm  = DigitalOutputDevice(PWMA)
stby = DigitalOutputDevice(STBY)
try:
    pwm.on()
    ain1.on(); ain2.off()         # 정회전 방향
    stby.on();  sleep(2)          # 2초 돌리기
    stby.off(); sleep(3)          # 완전히 멈출 때까지
    ain1.off(); ain2.on()         # 역회전 방향
    stby.on();  sleep(2)
finally:
    stby.off(); pwm.off()
    ain1.close(); ain2.close(); pwm.close(); stby.close()
```
- **무엇을 하나**: 2초 돌리고, 3초 쉬고, 반대로 2초 돌린다
- **왜 `finally` 인가**: 중간에 오류가 나거나 Ctrl+C 로 멈춰도 모터가 계속 돌지 않게 꼭 끈다
- **어려운 줄**: 방향을 먼저 정하고 `stby.on()` 을 나중에 부른다. 순서가 바뀌면 이전 방향으로 잠깐 돈다

#### 코드로 확인 3 · 모터 속도 — 천천히 올리고 내리기
```python
pwm = PWMOutputDevice(PWMA, frequency=100)     # 켜고 끄기 대신 PWM
# try 블록 안
ain1.on(); ain2.off()
stby.on()
for i in range(0, 101, 10):          # 0% → 100%, 10% 씩
    pwm.value = i / 100
    sleep(0.2)
sleep(3)
for i in range(100, -1, -10):        # 100% → 0%
    pwm.value = i / 100
    sleep(0.2)
```
- **무엇을 하나**: 속도를 2초에 걸쳐 올리고, 3초 유지하고, 다시 내린다
- **왜 필요한가**: 갑자기 100% 로 켜면 기동 전류가 크게 흐른다. 조금씩 올리면 부담이 작다
- **어려운 줄**: `range(100, -1, -10)` 의 끝이 -1 인 이유는 0 까지 포함하려는 것이다

#### 코드로 확인 4 · Servo 와 AngularServo — 위치 정하기
```python
servo = Servo(26, initial_value=0)          # 가운데에서 시작
for v in (-1, 0, 1):
    servo.value = v
    sleep(2)
```
```python
servo = AngularServo(26, min_angle=0, max_angle=180, initial_angle=90)
for a in (30, 90, 150):
    servo.angle = a
    sleep(2)
```
- **무엇을 하나**: 서보를 세 위치로 차례로 보낸다 (교안의 반복 코드를 for 문으로 줄였다)
- **어려운 줄**: `PWMOutputDevice.value` 는 듀티 비율이고 `Servo.value` 는 위치다. 이름은 같지만 뜻이 다르다
- **실행 확인**: 가짜 핀으로 계산한 펄스 폭 → 30도 1.167ms · 90도 1.500ms · 150도 1.833ms
- **배선**: 신호선만 GPIO26. 전원은 외부 5V 를 권장하고 GND 는 함께 연결한다

#### 한 번에 정리
비율을 바꾸면 세기가 바뀐다. LED 는 `PWMLED`, 모터는 드라이버 + `PWMOutputDevice`, 서보는 `Servo` · `AngularServo`.
- ⚠ 모터가 안 돌면 오래 전기를 넣어 두지 말고 바로 끈다. 멈춘 모터에는 큰 전류가 흐른다

### 7교시 · 시간 측정과 초음파 거리 센서

**키워드**: `perf_counter`, `HC-SR04`, `Trig`, `Echo`, `Timeout`, `DistanceSensor`, `왕복 시간`, `HC-SR04_basic.py`, `HC-SR04_timeout.py`

**개요**: 두 시각을 재서 빼면 걸린 시간이 된다. 이 방법으로 버튼을 누른 시간을 재고, 초음파가 다녀온 시간으로 거리를 구한다. 센서가 대답하지 않을 때 프로그램이 멈추지 않게 하는 Timeout 이 중요하다.

**핵심 용어**
- **HC-SR04**: 초음파를 쏘고 돌아오는 시간으로 거리를 재는 센서 (2 ~ 400cm)
- **Trig**: 측정을 시작하라는 10µs 이상의 신호를 넣는 핀
- **Echo**: 소리가 다녀온 시간만큼 HIGH 로 켜져 있는 출력 핀 (5V)
- **타임아웃(Timeout)**: 기다리는 시간의 상한 — 넘으면 포기하고 다음으로 간다

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `perf_counter()` | `start = perf_counter()` | 경과 시간을 재는 정밀 시계 |
| `DistanceSensor()` | `DistanceSensor(echo=13, trigger=19, max_distance=4)` | 초음파 센서를 한 번에 다루는 클래스 |
| `DistanceSensor.distance` | `sensor.distance * 100` | 거리 (미터 → cm 로 바꾸려면 × 100) |

**핵심 내용**

#### 경과 시간
> 경과 시간 = 끝 시각 − 시작 시각 — `perf_counter()` 를 두 번 불러 뺀다
- **핵심 성질** → 값 하나는 뜻이 없다. 두 값의 차이만 쓴다
- **예** → `sleep(1)` 의 실제 시간을 재면 1초보다 조금 길다
- ⚠ 짧은 시간을 잴 때 `print` 를 사이에 넣으면 출력하는 시간까지 더해진다

#### 초음파 거리 계산
> 거리(cm) = Echo 가 켜진 시간(초) × 34300 ÷ 2 — 소리는 1초에 343m 를 간다 (20°C)
- **왜 ÷ 2** → Echo 시간은 갔다가 돌아온 시간이라 가는 길만 세야 한다
- **예** → 1m 앞이면 5.83ms, 4m 면 23.32ms
- **배선에서** → Echo 는 5V 라 저항 두 개로 나눠서 GPIO 에 넣는다 (1교시 분압)

#### 타임아웃
> 기다리는 시간에 상한을 두어 무한 대기를 막는다 — 이 센서는 25ms
- **왜 25ms** → 최대 거리 4m 의 왕복이 약 23.3ms 라서 조금 여유를 둔 값
- **적용 위치** → Echo 가 켜지기를 기다릴 때, 꺼지기를 기다릴 때 **두 곳 모두**
- ⚠ 멈춤을 없애는 것이 아니라 줄이는 것이다. 최대 25ms 는 여전히 기다린다

**기본 사용형태**
```python
start = perf_counter()
# … 재고 싶은 일 …
elapsed = perf_counter() - start
```

**연결**
- [EIO D3·7교시 초음파 거리 측정](#/eio/3/7) — 같은 센서를 커널이 기록한 시각으로 재기
- [MCU D2·6교시 거리와 움직임](#/mcu/2/6) — ESP32 의 `pulseIn()`

**상세 학습**
#### 이 교시에서 답하는 질문
"줄자 없이 시간만으로 거리를 어떻게 알까?" 그리고 "센서 선이 빠져서 대답이 없으면 프로그램은 어떻게 될까?"

#### 개념 1 · 메아리로 거리 재기
산에서 소리치고 메아리가 돌아오는 시간을 재면 산까지의 거리를 알 수 있다. HC-SR04 는 이 시간을 Echo 핀의 켜진 길이로 알려 준다.

![Trig 와 Echo 신호](assets/fig/ms/d2-echo.svg)

##### 🔎 왜 이렇게 되나
- ① Trig 에 10µs 신호를 주면 센서가 40kHz 소리를 8번 쏜다
- ② 센서는 소리를 쏜 직후 Echo 를 HIGH 로 올린다
- ③ 되돌아온 소리를 들으면 Echo 를 LOW 로 내린다
- ④ 그래서 HIGH 였던 시간이 곧 왕복 시간이다
- ⚠ 부드러운 천이나 비스듬한 면은 소리를 돌려보내지 않아 값이 튈 수 있다

#### 코드로 확인 1 · HC-SR04_basic.py — 가장 단순한 측정
```python
trig = DigitalOutputDevice(19)
echo = DigitalInputDevice(13, pull_up=None, active_state=True)
while True:
    trig.on(); sleep(0.00001); trig.off()    # 10µs 신호
    while echo.value == 0: pass              # 켜질 때까지
    start = perf_counter()
    while echo.value == 1: pass              # 꺼질 때까지
    end = perf_counter()
    distance = (end - start) * 34300 / 2
    print(f"Distance: {distance:.1f} cm")
    sleep(0.1)
```
- **무엇을 하나**: 신호를 쏘고, Echo 가 켜진 시각과 꺼진 시각을 적어 거리로 바꾼다
- **어려운 줄**: `while echo.value == 0: pass` 는 "켜질 때까지 아무것도 하지 말고 계속 확인" 이다
- **문제점**: 센서가 대답하지 않으면 이 줄에서 영원히 멈춘다. 다음 코드가 이것을 고친다

#### 코드로 확인 2 · HC-SR04_timeout.py — 멈추지 않게 고치기
```python
TIMEOUT = 0.025                              # 25ms
wait_start = perf_counter()
timeout = False
while echo.value == 0:
    if perf_counter() - wait_start >= TIMEOUT:
        timeout = True
        break                                # 그만 기다리기
if timeout:
    print("Echo HIGH Timeout")
    sleep(0.1)
    continue                                 # 이번 측정은 버리고 처음으로
# Echo 가 꺼지기를 기다릴 때도 똑같이 검사한 뒤
if 2 <= distance <= 400:
    print(f"Distance: {distance:.1f} cm")
else:
    print("Out of Range")
```
- **무엇을 하나**: 25ms 안에 대답이 없으면 포기하고 다음 측정으로 넘어간다
- **왜 필요한가**: 선 하나가 빠졌다고 전체 프로그램이 멈추면 안 된다. 실제 제품에서 가장 중요한 부분이다
- **어려운 줄**: `break` 는 안쪽 while 을 빠져나가고, `continue` 는 바깥 while 의 처음으로 돌아간다
- **마지막 검사**: 센서의 보장 범위(2 ~ 400cm)를 벗어난 값은 믿지 않고 따로 표시한다

#### 코드로 확인 3 · DistanceSensor — 라이브러리에 맡기기
```python
from gpiozero import DistanceSensor
sensor = DistanceSensor(echo=13, trigger=19, max_distance=4)
while True:
    print(f"Distance: {sensor.distance * 100:.1f} cm")
    sleep(0.1)
```
- **무엇을 하나**: 신호 쏘기 · 시간 재기 · 평균 내기를 라이브러리가 뒤에서 계속 한다
- **왜 직접 만들어 봤나**: 라이브러리가 어떤 문제를 대신 풀어 주는지 알아야 값이 이상할 때 원인을 찾는다

| | 직접 측정 | Timeout 적용 | DistanceSensor |
|---|---|---|---|
| 기다리는 곳 | 메인 코드 | 메인 코드 | 뒤쪽 스레드 |
| 응답이 없으면 | 영원히 멈춤 | 25ms 뒤 포기 | 내부에서 처리 |
| 다른 센서와 함께 | 어렵다 | 조금 밀린다 | 알맞다 |

#### 코드로 확인 4 · 버튼을 누른 시간 재기
```python
button = Button(18, pull_up=None, active_state=True, bounce_time=0.05)
while True:
    button.wait_for_release()       # 이미 눌린 상태로 시작하는 것 방지
    button.wait_for_press()
    start = perf_counter()
    button.wait_for_release()
    print(f"Pressed: {perf_counter() - start:.3f} sec")
```
- **무엇을 하나**: 누른 시각과 뗀 시각의 차이를 출력한다
- **교안과 다른 점**: 교안 111쪽은 `pull_up=False, active_state=True` 인데 gpiozero 가 오류를 낸다. `pull_up=None` 으로 고쳤다 (가짜 핀으로 확인)

#### 한 번에 정리
Trig 로 시작 → Echo 켜진 시간 재기 → × 34300 ÷ 2 → 범위 검사. 모든 기다림에는 상한을 둔다.
- ⚠ Echo 의 5V 를 GPIO 에 바로 꽂지 않는다

### 8교시 · 펄스 세기 — 주파수와 회전 속도

**키워드**: `펄스 카운팅`, `상승 에지`, `when_activated`, `주파수 측정`, `엔코더`, `PPR`, `RPM`, `pulse_count.py`

**개요**: 신호가 켜지는 횟수를 세면 회전수 · 유량 · 생산 수량을 알 수 있다. 센 개수를 **실제로 지난 시간**으로 나누는 것이 핵심이다.

**핵심 용어**
- **펄스(pulse)**: 신호가 한 번 켜졌다 꺼지는 것
- **상승 에지(rising edge)**: LOW 에서 HIGH 로 바뀌는 순간 — 이때 1을 센다
- **엔코더(encoder)**: 축이 돌 때 일정한 각도마다 펄스를 내는 부품
- **PPR(Pulses Per Revolution)**: 한 바퀴에 나오는 펄스 수
- **RPM(Revolutions Per Minute)**: 1분 동안의 회전수

**새로 나온 함수**
| 함수 | 기본형 | 용도 |
|---|---|---|
| `DigitalInputDevice.when_activated` | `pulse.when_activated = on_pulse` | 신호가 켜질 때마다 함수 실행 |

**핵심 내용**

#### 주파수 측정
> f = 센 개수 ÷ 실제로 지난 시간 — `sleep(1)` 이라고 정확히 1초로 계산하지 않는다
- **예** → 50개를 1.02초에 셌다면 50 ÷ 1.02 = 49.02 Hz
- **코드에서** → 앞 개수 · 앞 시각을 기억했다가 차이로 나눈다
- ⚠ 콜백 안에서는 숫자만 늘린다. 출력까지 하면 다음 펄스를 놓칠 수 있다

#### RPM 계산
> RPM = N ÷ (PPR × Δt) × 60 — 펄스를 바퀴 수로, 초를 분으로 바꾼다
- **예** → PPR 20, 1초에 100개 → 100 ÷ 20 × 60 = 300 RPM
- **핵심 성질** → 누적 개수는 "얼마나 많이", 시간당 개수는 "얼마나 빨리" 를 알려 준다
- ⚠ 펄스 개수만으로는 속도를 알 수 없다. 시간과 PPR 이 함께 있어야 한다

**기본 사용형태**
```python
count = 0
def on_pulse():
    global count
    count += 1
pulse = DigitalInputDevice(5, pull_up=False, bounce_time=None)
pulse.when_activated = on_pulse
```

**연결**
- [EIO D2·5교시 엣지 이벤트와 poll()](#/eio/2/5) — 에지를 커널이 알려 주는 방식
- [MCU D1·6교시 Interrupt](#/mcu/1/6) — 콜백 안을 짧게 쓰는 같은 이유

**상세 학습**
#### 이 교시에서 답하는 질문
"모터가 얼마나 빨리 도는지 어떻게 숫자로 말할까?" 한 바퀴에 정해진 횟수만큼 신호를 내는 부품을 달고, 그 신호를 센다.

#### 개념 1 · 왜 실제 시간으로 나누나
맥박을 잴 때 "대충 1분" 이 아니라 시계를 보고 재는 것과 같다. `sleep(1)` 은 1초보다 조금 길 수 있고, 그동안에도 펄스는 계속 들어온다.
##### 🔎 왜 이렇게 되나
- ① `sleep(1)` 은 "최소 1초 쉬기" 다. 깨어나는 시각은 운영체제 사정에 따라 늦어진다
- ② 1.02초 동안 센 개수를 1초로 나누면 2% 크게 나온다
- ③ `perf_counter()` 로 잰 시간으로 나누면 늦게 깨어나도 결과가 맞는다
- ⚠ 설정한 주파수와 잰 값이 다르다고 꼭 펄스를 놓친 것은 아니다. 내보내는 쪽 PWM 도 정확하지 않을 수 있다

#### 코드로 확인 1 · pulse_count.py — 신호를 만들고 세기
```python
pwm = PWMOutputDevice(6, frequency=10)                       # GPIO6 에서 10 Hz 내보내기
pulse = DigitalInputDevice(5, pull_up=False, bounce_time=None)  # GPIO5 로 받기
count = 0
def on_pulse():
    global count
    count += 1
pulse.when_activated = on_pulse
pwm.value = 0.5
while True:
    sleep(1)
    print(f"Count: {count}")
```
- **무엇을 하나**: 한 핀으로 신호를 만들고, 점퍼선으로 이은 다른 핀에서 그 신호를 센다. 1초에 약 10씩 늘어난다
- **왜 필요한가**: 답(10 Hz)을 아는 신호로 먼저 시험해야 세는 코드가 맞는지 알 수 있다
- **어려운 줄**: `bounce_time=None` 은 디바운싱을 끈다. 켜 두면 빠른 펄스를 채터링으로 보고 버린다

#### 코드로 확인 2 · 주파수로 바꾸기
```python
prev_count = count
prev_time = perf_counter()
while True:
    sleep(1)
    now_count, now_time = count, perf_counter()
    n = now_count - prev_count                 # 이번 구간의 개수
    elapsed = now_time - prev_time             # 이번 구간의 실제 시간
    print(f"N={n}, f={n / elapsed:.2f} Hz")
    prev_count, prev_time = now_count, now_time
```
- **무엇을 하나**: 1초 구간마다 새로 들어온 개수를 실제 시간으로 나눈다
- **어려운 줄**: `now_count` 에 옮겨 담는 이유는 계산하는 사이에도 `count` 가 늘어나기 때문이다. 한 번 찍은 값으로 끝까지 계산한다
- **두 보드로 하기**: A 가 GPIO6 으로 신호를 내고 B 가 GPIO5 로 센다. GND 를 먼저 연결하고, 뺄 때는 신호선부터 뺀다

#### 한 번에 정리
상승 에지마다 +1 → 구간의 개수 ÷ 실제 시간 = Hz → PPR 로 나누고 × 60 = RPM.
- ⚠ 듀티 사이클을 바꿔도 개수는 그대로다. 한 주기에 상승 에지는 한 번뿐이다
