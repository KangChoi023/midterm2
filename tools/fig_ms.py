#!/usr/bin/env python3
"""MS(Multisensor) 노트 "상세 학습" 의 그림(SVG)을 만든다 → assets/fig/ms/*.svg

    python3 -I tools/fig_ms.py          # 전부 다시 만들기
    python3 -I tools/fig_ms.py d3_      # 함수 이름 앞부분으로 일부만

그리기 도구(Svg · Plot)는 tools/fig_nn.py 의 것을 그대로 쓴다. 숫자는 교안의 식으로 직접 계산한 값이거나 교안에 적힌 측정값.
"""
import math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_nn
from fig_nn import Svg, Plot, INK, MUTED, LINE, BLUE, ORANGE, GREEN, RED, PURPLE

fig_nn.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'fig', 'ms')
TAU = 2 * math.pi


def _title(s, t): s.text(s.w / 2, 24, t, 14.5, INK, 'middle', True)


def _flow(s, y, items, w=140, h=52, gap=36, x0=None):
    """왼쪽 → 오른쪽 상자 흐름. items = [(이름, 설명, 색), …]"""
    x = x0 if x0 is not None else (s.w - len(items) * w - (len(items) - 1) * gap) / 2
    for i, (t, sub, c) in enumerate(items):
        s.box(x, y, w, h, t, c, sub, 13.5)
        if i < len(items) - 1: s.line(x + w + 3, y + h / 2, x + w + gap - 3, y + h / 2, MUTED, 2, True)
        x += w + gap


def _wave(s, x0, y0, h, segs, px, color=BLUE, w=2.5):
    """네모파. segs = [(길이, 0|1), …], 길이 × px 만큼 그린다."""
    pts, x = [], x0
    for d, v in segs:
        y = y0 if v else y0 + h
        pts += [(x, y), (x + d * px, y)]; x += d * px
    s.poly(pts, color, w)
    return x


# ---------------- Day 1 · 개발환경 ----------------

def d1_ondevice():
    s = Svg(700, 210); _title(s, '온디바이스 AI — 네 단계가 모두 기기 안에서 일어난다')
    s.rect(12, 42, 676, 100, GREEN, '#f8fafc', 12, 1.5)
    s.text(26, 60, '라즈베리파이 (기기) 안', 12, GREEN, 'start', True)
    _flow(s, 72, [('① 입력', '카메라 · 센서', BLUE), ('② 전처리', '크기 · 단위 맞추기', BLUE), ('③ 추론', '배운 모델로 판단', ORANGE), ('④ 결과', '표시 · 모터 제어', GREEN)], 138, 54, 30)
    s.box(420, 162, 260, 36, '학습은 PC · 클라우드에서 해도 된다', PURPLE, None, 12.5)
    s.line(437, 160, 437, 129, PURPLE, 2, True)
    s.save('d1-ondevice.svg')


def d1_remote():
    s = Svg(700, 190); _title(s, 'VS Code Remote-SSH — 화면은 노트북, 실행은 라즈베리파이')
    s.box(40, 55, 230, 90, '노트북', BLUE, '글자를 치고 결과를 본다')
    s.box(430, 55, 230, 90, '라즈베리파이', GREEN, '파일이 있고 코드가 돈다')
    s.line(275, 85, 425, 85, MUTED, 2, True); s.text(350, 76, 'SSH: 명령 · 코드', 12, MUTED, 'middle')
    s.line(425, 118, 275, 118, MUTED, 2, True); s.text(350, 136, 'print 결과', 12, MUTED, 'middle')
    s.text(350, 175, '그래서 센서를 읽는 코드는 노트북이 아니라 라즈베리파이의 핀을 움직인다', 12.5, MUTED, 'middle')
    s.save('d1-remote.svg')


# ---------------- Day 2 · GPIO ----------------

def d2_divider():
    s = Svg(700, 250); _title(s, '분압 — 5V 신호를 저항 두 개로 나눠 3.3V 핀이 견디는 전압으로')
    x = 170
    s.text(x, 52, 'Echo 5V', 13, RED, 'middle', True)
    s.line(x, 58, x, 78, INK); s.rect(x - 16, 78, 32, 44, ORANGE, None, 4); s.text(x + 26, 105, 'R₁ = 10kΩ', 13)
    s.line(x, 122, x, 164, INK); s.circle(x, 143, 4, INK, INK); s.line(x, 143, x + 150, 143, INK)
    s.text(x + 158, 140, 'GPIO 입력', 13, BLUE, 'start', True); s.text(x + 158, 157, '2.5V', 13, BLUE)
    s.rect(x - 16, 164, 32, 44, ORANGE, None, 4); s.text(x + 26, 191, 'R₂ = 10kΩ', 13)
    s.line(x, 208, x, 226, INK); s.text(x, 242, 'GND 0V', 13, MUTED, 'middle')
    s.rect(430, 60, 255, 140, LINE, '#f8fafc', 8, 1.2)
    for i, (t, c) in enumerate([('Vout = 5 × R₂ / (R₁ + R₂)', INK), ('비율이 같으면 전압은 같다', INK), ('220Ω 두 개 → 11.36mA', RED), ('10kΩ 두 개 → 0.25mA', GREEN), ('전류가 적은 쪽이 센서에 안전', MUTED)]):
        s.text(446, 86 + i * 24, t, 13, c, 'start', i == 0)
    s.save('d2-divider.svg')


def d2_level():
    s = Svg(700, 170); _title(s, 'GPIO 입력이 전압을 0 과 1 로 읽는 기준')
    X = lambda v: 60 + v / 3.3 * 580
    for a, b, c, t, sub in [(0, .8, BLUE, 'LOW (0)', '0 ~ 0.8V'), (.8, 2, LINE, '보장 못 함', '0.8 ~ 2.0V'), (2, 3.3, GREEN, 'HIGH (1)', '2.0 ~ 3.3V')]:
        s.rect(X(a), 52, X(b) - X(a), 52, c, '#f1f5f9' if c == LINE else None, 0, 1.5)
        s.text((X(a) + X(b)) / 2, 76, t, 14, INK, 'middle', True); s.text((X(a) + X(b)) / 2, 94, sub, 12, MUTED, 'middle')
    for v in (1.5, 2.5):
        s.line(X(v), 128, X(v), 108, RED if v == 1.5 else GREEN, 2, True)
        s.text(X(v), 144, '1.5V: 0 일지 1 일지 모름' if v == 1.5 else '2.5V: 1 로 읽힘', 12.5, RED if v == 1.5 else GREEN, 'middle')
    s.save('d2-level.svg')


def d2_pull():
    s = Svg(700, 270); _title(s, '풀다운 · 풀업 — 버튼을 놓았을 때의 값을 저항이 정해 준다')
    for x, name, top, bot, up, off, on, c in [(165, '풀다운', '3.3V', 'GND', False, '놓음 0V (LOW)', '누름 3.3V (HIGH)', BLUE), (515, '풀업', '3.3V', 'GND', True, '놓음 3.3V (HIGH)', '누름 0V (LOW)', ORANGE)]:
        s.text(x, 52, name, 14, c, 'middle', True); s.text(x, 72, top, 12.5, RED, 'middle')
        s.line(x, 77, x, 90, INK); s.line(x, 134, x, 164, INK); s.line(x, 208, x, 220, INK); s.text(x, 235, bot, 12.5, MUTED, 'middle')
        for y, kind in ((90, 'R' if up else 'S'), (164, 'S' if up else 'R')):
            s.rect(x - 34, y, 68, 44, ORANGE if kind == 'R' else GREEN, None, 5)
            s.text(x, y + 27, '저항' if kind == 'R' else '버튼', 13, INK, 'middle', True)
        s.circle(x, 149, 4, INK, INK); s.line(x, 149, x + 62, 149, INK); s.text(x + 68, 153, 'GPIO', 12.5, INK, 'start', True)
        s.text(x, 256, off + '  ·  ' + on, 12.5, c, 'middle')
    s.save('d2-pull.svg')


def d2_polling():
    s = Svg(700, 210); _title(s, '2초마다 확인하면 그 사이의 짧은 누름은 놓친다')
    X = lambda t: 110 + t * 95
    s.text(100, 82, '버튼', 13, INK, 'end', True); s.text(100, 142, '확인 시점', 13, INK, 'end', True)
    _wave(s, X(0), 60, 32, [(.7, 0), (.4, 1), (2.5, 0), (1.0, 1), (1.4, 0)], 95, BLUE)
    s.text(X(.9), 52, '0.4초 누름', 12, RED, 'middle'); s.text(X(4.1), 52, '1초 누름', 12, GREEN, 'middle')
    s.line(X(0), 138, X(6), 138, LINE, 1.5)
    for t in (2, 4, 6):
        ok = t == 4; s.line(X(t), 66, X(t), 130, GREEN if ok else LINE, 1.5, False, '4,4'); s.circle(X(t), 138, 7, GREEN if ok else RED)
        s.text(X(t), 164, f'{t}초', 12, MUTED, 'middle'); s.text(X(t), 182, '눌림 확인' if ok else '못 봄', 12, GREEN if ok else RED, 'middle')
    s.save('d2-polling.svg')


def d2_pwm():
    s = Svg(700, 250); _title(s, 'PWM — 주기는 10 ms 로 그대로, 켜 둔 비율만 바꾼다 (100 Hz)')
    for i, (d, c) in enumerate([(.25, BLUE), (.5, GREEN), (.75, ORANGE)]):
        y = 48 + i * 62
        s.text(20, y + 26, f'{d * 100:.0f}%', 15, c, 'start', True)
        _wave(s, 80, y, 38, [(d, 1), (1 - d, 0)] * 3, 130, c)
        s.text(490, y + 16, f'켜진 시간 {d * 10:g} ms', 13); s.text(490, y + 35, f'평균 전압 (6V 모터) {6 * d:g}V', 13, MUTED)
    s.line(80, 230, 210, 230, MUTED, 1.5, True); s.line(210, 230, 80, 230, MUTED, 1.5, True); s.text(220, 235, '한 주기 T = 10 ms', 12.5, MUTED)
    s.save('d2-pwm.svg')


def d2_echo():
    s = Svg(700, 230); _title(s, 'HC-SR04 — Echo 가 켜져 있는 시간 = 소리가 갔다 온 시간')
    s.text(20, 78, 'Trig (명령)', 13, BLUE, 'start', True); _wave(s, 130, 58, 28, [(1, 0), (.5, 1), (10, 0)], 45, BLUE)
    s.text(190, 54, '10 µs 이상', 12, MUTED, 'start')
    s.text(20, 138, 'Echo (답)', 13, ORANGE, 'start', True); _wave(s, 130, 118, 28, [(3, 0), (6, 1), (2.5, 0)], 45, ORANGE)
    s.text(400, 137, '왕복 시간 5.83 ms', 13, INK, 'middle', True)
    for x, t in ((265, 'start'), (535, 'end')): s.line(x, 150, x, 170, MUTED, 1.5, False, '4,3'); s.text(x, 185, t, 12.5, MUTED, 'middle')
    s.text(350, 215, '거리 = 343 m/s × 0.00583 s ÷ 2 = 1.00 m   (÷ 2 는 가는 길만 세려고)', 13.5, INK, 'middle')
    s.save('d2-echo.svg')


# ---------------- Day 3 · 통신 ----------------

def d3_bus():
    s = Svg(700, 250); _title(s, 'I2C 는 주소로, SPI 는 CS 선으로 상대를 고른다')
    s.text(175, 52, 'I2C — 선 2개를 함께 쓴다', 13, BLUE, 'middle', True)
    s.box(20, 72, 310, 38, '라즈베리파이', BLUE)
    for y, n in ((132, 'SDA'), (150, 'SCL')): s.line(30, y, 320, y, INK, 2); s.text(14, y + 4, n, 10.5, MUTED, 'middle')
    for i, (n, a) in enumerate([('MPU6050', '0x68'), ('BH1750', '0x23'), ('INA219', '0x40')]):
        x = 30 + i * 100; s.line(x + 35, 132, x + 35, 178, INK, 1.5); s.circle(x + 35, 132, 3, INK, INK); s.line(x + 55, 150, x + 55, 178, INK, 1.5); s.circle(x + 55, 150, 3, INK, INK); s.box(x, 178, 90, 46, n, GREEN, a, 12.5)
    s.text(525, 52, 'SPI — 장치마다 CS 선이 따로', 13, ORANGE, 'middle', True)
    s.box(380, 72, 300, 38, '라즈베리파이', ORANGE)
    s.line(420, 110, 420, 146, INK, 4); s.line(420, 146, 640, 146, INK, 4); s.text(530, 137, 'SCLK · MOSI · MISO (공유)', 11.5, MUTED, 'middle')
    for x, n, c, t in ((400, '센서 A', GREEN, 'CS0 = LOW (선택)'), (570, '센서 B', LINE, 'CS1 = HIGH')):
        s.line(x + 40, 146, x + 40, 178, INK, 3); s.box(x, 178, 110, 46, n, c, t, 12.5)
    s.save('d3-bus.svg')


def d3_i2cread():
    s = Svg(700, 190); _title(s, '레지스터 읽기 — "몇 번 서랍" 을 먼저 말하고, 방향을 바꿔 받는다')
    items = [('S', 'START', LINE, 40), ('0x53 + W', '장치 주소', BLUE, 92), ('A', '', GREEN, 24), ('0x00', '레지스터', ORANGE, 74), ('A', '', GREEN, 24), ('Sr', '다시 START', LINE, 62), ('0x53 + R', '장치 주소', BLUE, 92), ('A', '', GREEN, 24), ('0xE5', '받은 값', PURPLE, 78), ('N', '그만', RED, 30), ('P', 'STOP', LINE, 40)]
    x = (700 - sum(i[3] for i in items) - 4 * 10) / 2
    for t, sub, c, w in items:
        s.rect(x, 60, w, 40, c, None if c != LINE else '#f1f5f9', 4, 1.5); s.text(x + w / 2, 85, t, 13, INK, 'middle', True)
        s.text(x + w / 2, 118, sub, 11, MUTED, 'middle'); x += w + 4
    s.text(350, 150, 'A = ACK (받았어요, 센서가 보냄)   ·   N = NACK (이제 그만, 라즈베리파이가 보냄)', 12.5, MUTED, 'middle')
    s.text(350, 172, 'bus.read_byte_data(0x53, 0x00) 한 줄이 이 전부를 대신한다', 13, INK, 'middle', True)
    s.save('d3-i2cread.svg')


def d3_rmw():
    s = Svg(700, 230); _title(s, 'Read-Modify-Write — 바꿀 비트만 켜고 나머지는 그대로')
    for r, (name, v, c) in enumerate([('① 읽은 값', 0x04, BLUE), ('② OR 마스크', 0x08, ORANGE), ('③ 쓸 값', 0x0C, GREEN)]):
        y = 58 + r * 50; s.text(30, y + 23, name, 13.5, c, 'start', True)
        for b in range(8):
            on = v >> (7 - b) & 1; x = 150 + b * 52
            s.rect(x, y, 46, 34, c if on else LINE, None if on else '#f8fafc', 4, 1.5); s.text(x + 23, y + 23, str(on), 15, INK, 'middle', bool(on))
        s.text(580, y + 23, f'0x{v:02X}', 15, INK, 'start', True)
    for b in range(8): s.text(173 + b * 52, 52, f'Bit {7 - b}', 11, MUTED, 'middle')
    s.text(350, 222, '0x08 을 바로 쓰면 원래 켜져 있던 Bit 2 가 꺼진다', 12.5, RED, 'middle')
    s.save('d3-rmw.svg')


def d3_uart():
    s = Svg(700, 190); _title(s, 'UART 한 바이트 = 10칸 — 0x55 를 8N1 로 보낼 때')
    bits = [0] + [0x55 >> i & 1 for i in range(8)] + [1]
    x0, px = 80, 50
    _wave(s, 30, 60, 46, [(1, 1)] + [(1, b) for b in bits] + [(.8, 1)], px, BLUE)
    for i, b in enumerate(bits):
        x = x0 + i * px; c = RED if i == 0 else GREEN if i == 9 else INK
        s.line(x, 52, x, 114, '#e2e8f0', 1); s.text(x + 25, 134, 'Start' if i == 0 else 'Stop' if i == 9 else f'D{i - 1}', 12, c, 'middle', i in (0, 9)); s.text(x + 25, 152, str(b), 13, c, 'middle')
    s.text(350, 180, '한 칸 = 1 / 115200 초 = 8.68 µs   →   한 바이트 = 86.8 µs   →   1초에 최대 11,520 바이트', 12.5, MUTED, 'middle')
    s.save('d3-uart.svg')


def d3_txtime():
    s = Svg(700, 250); _title(s, '1 ms 마다 보내려면 메시지 하나가 1 ms 안에 나가야 한다 (115,200 bps)')
    X = lambda ms: 190 + ms * 220
    for i, (n, b, c) in enumerate([('ASCII 3축', 22, RED), ('Binary + 번호', 10, GREEN), ('Binary', 8, GREEN)]):
        y = 50 + i * 48; ms = b * 10 / 115200 * 1000
        s.text(180, y + 15, n, 13, INK, 'end', True); s.text(180, y + 31, f'{b} 바이트', 12, MUTED, 'end')
        s.rect(X(0), y, X(ms) - X(0), 34, c, None, 3, 1.5); s.text(X(ms) - 10, y + 22, f'{ms:.3f} ms', 13, INK, 'end', True)
    s.line(X(1), 42, X(1), 202, ORANGE, 2.5, False, '6,4'); s.text(X(1), 220, '한도 1 ms', 13, ORANGE, 'middle', True)
    s.text(350, 242, '전송 시간 = 바이트 수 × 10 ÷ 115,200', 12.5, MUTED, 'middle')
    s.save('d3-txtime.svg')


def d3_packet():
    s = Svg(700, 190); _title(s, 'Binary 메시지 10 바이트 — 시작 표시 + 번호 + 값 3개')
    data = [('AA', RED), ('55', RED), ('65', PURPLE), ('00', PURPLE), ('2E', BLUE), ('FB', BLUE), ('E1', GREEN), ('F9', GREEN), ('9E', ORANGE), ('F8', ORANGE)]
    for i, (h, c) in enumerate(data):
        s.rect(50 + i * 60, 52, 54, 42, c, None, 4, 1.5); s.text(77 + i * 60, 79, h, 15, INK, 'middle', True)
    for i, (n, v, c) in enumerate([('Header', '시작 표시', RED), ('SEQ', '101번', PURPLE), ('X', '−1234', BLUE), ('Y', '−1567', GREEN), ('Z', '−1890', ORANGE)]):
        x = 107 + i * 120; s.text(x, 116, n, 13.5, c, 'middle', True); s.text(x, 134, v, 12.5, MUTED, 'middle')
    s.text(350, 170, 'struct.unpack("<Hhhh", data[2:])   ·   작은 자리 바이트가 먼저 (Little Endian)', 12.5, MUTED, 'middle')
    s.save('d3-packet.svg')


# ---------------- Day 4 · 데이터 취득 ----------------

def d4_target():
    s = Svg(700, 240); _title(s, '읽는 시간이 쌓이면 뒤로 갈수록 늦어진다 (차이는 크게 과장)')
    for i in range(6): s.line(50 + i * 115, 50, 50 + i * 115, 205, '#cbd5e1', 1.2, False, '4,4'); s.text(50 + i * 115, 224, f'0.{i}초', 12, MUTED, 'middle')
    for y, step, c, t in ((92, 115, BLUE, '목표 시각 방식 — 시간표대로 읽는다'), (172, 125, ORANGE, '그냥 0.1초씩 쉬는 방식 — 점점 밀린다')):
        s.text(58, y - 22, t, 13, c, 'start', True); s.line(40, y, 685, y, LINE, 1.5)
        for i in range(6): s.circle(50 + i * step, y, 7, c, c)
    s.save('d4-target-time.svg')


def d4_axes():
    s = Svg(700, 210); _title(s, '가속도는 "속도가 변하는 정도", 각속도는 "도는 빠르기"')
    for x, t, sub, c, rows in ((30, '가만히 두기', '+Z 가 위', BLUE, ['az ≈ +1 g (중력)', 'gx, gy, gz ≈ 0']), (260, 'X축으로 밀기', '직선 왕복', ORANGE, ['ax 가 크게 변함', '방향 바꿀 때 가장 큼']), (490, '수평으로 돌리기', '제자리 회전', GREEN, ['gz 가 크게 변함', '방향 따라 부호가 바뀜'])):
        s.rect(x, 48, 180, 142, c, None, 10, 1.6); s.text(x + 90, 74, t, 14.5, INK, 'middle', True); s.text(x + 90, 93, sub, 12, MUTED, 'middle')
        s.line(x + 14, 106, x + 166, 106, c, 1); s.text(x + 90, 134, rows[0], 13, INK, 'middle', True); s.text(x + 90, 160, rows[1], 12.5, MUTED, 'middle')
    s.save('d4-axes.svg')


def d4_alias():
    s = Svg(700, 300); _title(s, '8 Hz 진동을 10 Hz 로 재면 2 Hz 로 보인다')
    for y, f, c, t in ((48, lambda x: math.sin(TAU * 8 * x), BLUE, '실제 신호 8 Hz'), (172, lambda x: -math.sin(TAU * 2 * x), GREEN, '점만 이으면 보이는 2 Hz')):
        p = Plot(s, 60, y, 610, 88, (0, 1), (-1.2, 1.2)); p.axes((0, .2, .4, .6, .8, 1) if y > 100 else (), (-1, 1)); p.curve(f, c, 600, 2)
        for k in range(11): s.circle(p.X(k / 10), p.Y(math.sin(TAU * .8 * k)), 4.5, ORANGE, ORANGE)
        s.text(62, y - 4, t, 13, c, 'start', True)
    s.text(350, 292, '주황 점(0.1초마다 잰 값)은 두 그림에서 똑같다 — 점만 보고는 구분할 수 없다', 12.5, MUTED, 'middle')
    s.save('d4-alias.svg')


def d4_mix():
    s = Svg(700, 300); _title(s, '사인파 세 개를 더한 신호와 그 재료')
    A = lambda x: math.sin(TAU * 2 * x); B = lambda x: .5 * math.sin(TAU * 5 * x); C = lambda x: .2 * math.sin(TAU * 13 * x)
    p = Plot(s, 50, 46, 380, 210, (0, 1), (-1.8, 1.8)); p.axes((0, .25, .5, .75, 1), (-1, 1)); p.curve(lambda x: A(x) + B(x) + C(x), GREEN, 500, 2.5)
    s.circle(p.X(.25), p.Y(.7), 5, RED, RED); s.text(p.X(.25) - 25, p.Y(1.62), '0.25초: 0 + 0.5 + 0.2 = 0.7', 12, RED)
    s.text(240, 288, '합친 신호 (첫 1초)', 12.5, MUTED, 'middle')
    q = Plot(s, 500, 46, 180, 210, (0, 15), (0, 1.1)); q.axes((2, 5, 13), (.2, .5, 1), grid=False)
    for f, a, e, c in ((2, 1, '77.5%', BLUE), (5, .5, '19.4%', ORANGE), (13, .2, '3.1%', RED)):
        s.line(q.X(f), q.Y(0), q.X(f), q.Y(a), c, 5); s.text(q.X(f) + (8 if f < 13 else 0), q.Y(a) + (4 if f < 13 else -8), e, 12, c, 'start' if f < 13 else 'middle', True)
    s.text(590, 288, '주파수(Hz)별 진폭 · 에너지 비율', 12.5, MUTED, 'middle')
    s.save('d4-mix.svg')


def d4_fourier():
    s = Svg(700, 230); _title(s, '사인파를 더할수록 네모에 가까워진다 (1 Hz 구형파)')
    for i, n in enumerate((1, 3, 20)):
        p = Plot(s, 40 + i * 222, 60, 190, 125, (0, 1), (-1.45, 1.45)); p.axes((0, .5, 1), (-1, 1) if i == 0 else ())
        s.poly([(p.X(0), p.Y(1)), (p.X(.5), p.Y(1)), (p.X(.5), p.Y(-1)), (p.X(1), p.Y(-1))], LINE, 1.5, dash='5,4')
        p.curve(lambda x: 4 / math.pi * sum(math.sin(TAU * k * x) / k for k in range(1, 2 * n, 2)), GREEN, 600, 2.2)
        s.text(p.x0 + 95, 50, f'N = {n} (최고 {2 * n - 1} Hz)', 13, INK, 'middle', True)
    s.text(350, 220, '꺾이는 곳에서 목표를 살짝 넘는 현상은 N 을 늘려도 남는다 (약 1.18)', 12.5, MUTED, 'middle')
    s.save('d4-fourier.svg')


def d4_jitter():
    s = Svg(700, 220); _title(s, '평균이 같은 20 ms 라도 간격은 다를 수 있다')
    for y, gaps, c, t in ((95, [20, 20, 20], BLUE, '기록 A — 고르다'), (170, [15, 25, 20], ORANGE, '기록 B — 흔들린다 (지터)')):
        s.text(50, y - 30, t, 13, c, 'start', True); s.line(40, y, 670, y, LINE, 1.5); x = 60
        s.circle(x, y, 7, c, c)
        for g in gaps:
            s.text(x + g * 4.7, y - 10, f'{g} ms', 12.5, INK, 'middle'); x += g * 9.4; s.circle(x, y, 7, c, c)
    s.text(350, 208, '두 기록 모두 60 ms 동안 간격 3개 → 평균 20 ms', 12.5, MUTED, 'middle')
    s.save('d4-jitter.svg')


# ---------------- Day 5 · 특성 추출 ----------------

def d5_window():
    s = Svg(700, 240); _title(s, '5초 원본 250행 → 앞 50행 버리기 → 4초 하나 또는 2초 둘')
    X = lambda t: 110 + t * 112
    for y, name, segs in ((52, '원본', [(0, 5, BLUE, '250행 × 6축')]), (102, '4초 구간', [(0, 1, LINE, '버림 50행'), (1, 5, GREEN, '200행 → 특성 1줄')]), (152, '2초 구간', [(0, 1, LINE, '버림 50행'), (1, 3, ORANGE, '100행 → 1줄'), (3, 5, ORANGE, '100행 → 1줄')])):
        s.text(100, y + 24, name, 13, INK, 'end', True)
        for a, b, c, t in segs: s.rect(X(a), y, X(b) - X(a), 38, c, '#f1f5f9' if c == LINE else None, 4, 1.5); s.text((X(a) + X(b)) / 2, y + 24, t, 12.5, MUTED if c == LINE else INK, 'middle')
    for t in range(6): s.text(X(t), 212, f'{t}초', 12, MUTED, 'middle')
    s.text(350, 234, '앞 1초는 막 움직이기 시작한 순간이라 그 동작답지 않다', 12.5, MUTED, 'middle')
    s.save('d5-window.svg')


def d5_pc1():
    """직접 만든 가상 데이터 (seed 0) — 비율은 세 축 모두로 계산"""
    s = Svg(700, 280); _title(s, '방향 집중도 — 점이 한 줄로 모이면 1, 두 방향으로 퍼지면 0.5')
    rng = np.random.default_rng(0); t = np.arange(200) / 50; n = lambda: rng.normal(0, .02, 200); w = TAU * 1.5 * t
    for i, (name, x, y, c) in enumerate([('직선 왕복 (45° 방향)', .3 * np.sin(w) * .707, .3 * np.sin(w) * .707, BLUE), ('원운동', .3 * np.cos(w), .3 * np.sin(w), ORANGE)]):
        d = np.c_[x + n(), y + n(), 1 + n()]; e = np.linalg.eigvalsh(np.cov(d.T)); r = e[-1] / e.sum()
        p = Plot(s, 100 + i * 320, 48, 180, 180, (-.4, .4), (-.4, .4)); p.axes((), (), 'ax', 'ay', False)
        for a, b in d[:, :2]: s.circle(p.X(a), p.Y(b), 2.2, c, c, 0)
        s.text(p.x0 + 90, 250, name, 13.5, INK, 'middle', True); s.text(p.x0 + 90, 270, f'acc_pc1_ratio = {r:.2f}', 13, c, 'middle')
    s.save('d5-pc1.svg')


# ---------------- Day 7 · 모델 학습과 평가 ----------------

def d7_overfit():
    s = Svg(700, 290); _title(s, '깊이를 늘리면 학습 점수만 오른다 (교안 결과, 분할 시드 45)')
    p = Plot(s, 70, 44, 440, 200, (.7, 5.3), (50, 102)); p.axes((1, 2, 3, 4, 5), (50, 60, 70, 80, 90, 100))
    for v, c, t in (([48 / 88, 76 / 88, 81 / 88, 86 / 88, 1], BLUE, '학습 정확도'), ([12 / 22, 16 / 22, 20 / 22, 18 / 22, 17 / 22], ORANGE, '테스트 정확도')):
        pts = [(p.X(i + 1), p.Y(100 * a)) for i, a in enumerate(v)]; s.poly(pts, c)
        for q in pts: s.circle(*q, 5, c, c)
        s.text(pts[-1][0] + 24, pts[-1][1] + 5, f'{t} {100 * v[-1]:.1f}%', 13, c, 'start', True)
    s.line(p.X(3), p.Y(90.9) + 34, p.X(3), p.Y(90.9) + 9, MUTED, 2, True); s.text(p.X(3) - 12, p.Y(90.9) + 52, '깊이 3 이 가장 좋다 90.9%', 12.5, MUTED)
    s.text(290, 278, '결정 트리의 최대 깊이', 12.5, MUTED, 'middle')
    s.save('d7-overfit.svg')


def d7_kfold():
    s = Svg(700, 270); _title(s, '5겹 교차 검증 — 다섯 묶음이 한 번씩 시험지가 된다')
    for r in range(5):
        y = 62 + r * 34; s.text(110, y + 20, f'{r + 1}회차', 13, INK, 'end', True)
        for k in range(5):
            c = ORANGE if k == r else BLUE; s.rect(125 + k * 92, y, 86, 28, c, None, 4, 1.4); s.text(168 + k * 92, y + 19, '평가' if k == r else '학습', 12.5, INK, 'middle', k == r)
        s.text(600, y + 20, '22개 예측', 12.5, MUTED)
    for k in range(5): s.text(168 + k * 92, 54, f'{"ABCDE"[k]} 22개', 12, MUTED, 'middle')
    s.text(350, 256, '다섯 번의 예측을 합치면 110개가 한 번씩 평가된다 → 정확도 하나', 12.5, MUTED, 'middle')
    s.save('d7-kfold.svg')


def d7_confusion():
    s = Svg(700, 300); _title(s, '혼동행렬 읽기 — 행은 실제, 열은 예측 (DT 4초 12개, 교안 결과)')
    M = [[20, 0, 0, 0], [0, 18, 2, 0], [0, 3, 21, 6], [0, 0, 9, 31]]; N = ['정지', '미세 진동', '직선 왕복', '원운동']
    for j, n in enumerate(N): s.text(170 + j * 82, 60, n, 12.5, MUTED, 'middle')
    for i, row in enumerate(M):
        s.text(120, 94 + i * 48, N[i], 12.5, MUTED, 'end')
        for j, v in enumerate(row):
            c = GREEN if i == j else RED if v else LINE
            s.rect(131 + j * 82, 68 + i * 48, 78, 44, c, '#f8fafc' if c == LINE else None, 4, 1.4); s.text(170 + j * 82, 96 + i * 48, str(v), 16, INK, 'middle', i == j)
    s.rect(128, 161, 330, 50, BLUE, 'none', 6, 3); s.rect(292, 64, 84, 200, ORANGE, 'none', 6, 3)
    for y, c, a, b in ((100, BLUE, '행 = 실제 직선 30개', '재현율 21 ÷ 30 = 70.0%'), (160, ORANGE, '열 = 직선이라 예측 32개', '정밀도 21 ÷ 32 = 65.6%'), (220, GREEN, '대각선 = 맞힌 것 90개', '정확도 90 ÷ 110 = 81.8%')):
        s.text(485, y, a, 13.5, c, 'start', True); s.text(485, y + 20, b, 13, INK)
    s.save('d7-confusion.svg')


if __name__ == '__main__':
    pre = sys.argv[1:] or ['']
    for name, f in list(globals().items()):
        if name.startswith('d') and name[1:2].isdigit() and callable(f) and any(name.startswith(p) for p in pre): f()
