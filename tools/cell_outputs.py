#!/usr/bin/env python3
r"""강의 노트북을 셀 순서대로 실행해 "빈칸 정답 코드 + 바로 뒤 검증 셀" 의 출력을 모은다
→ notes/cell_outputs.<sid><day>.json

    python3 -I tools/cell_outputs.py nn 3                       # NN Day 3
    python3 -I tools/cell_outputs.py vb 2 --timeout 900         # 셀 하나에 최대 900초
    python3 -I tools/cell_outputs.py all                        # NN · VB 전체 (Day 마다 새 프로세스)
    python3 -I tools/cell_outputs.py all --only assert          # "교안 기대값" 이 남은 Day 만
    py -3 -I tools\cell_outputs.py all                           # Windows (PowerShell)

교안(AI_CAMPUS) 위치: --root <AI_CAMPUS 가 들어 있는 폴더> → 환경변수 STUDY_ROOT → 저장소 옆 폴더(midterm2 와 같은 곳에
AI_CAMPUS 를 clone 해 두면 아무것도 안 줘도 된다). 필요한 것: numpy · matplotlib · ipython · torch · torchvision ·
opencv-python-headless (VB Day 4 는 ultralytics). 자세한 PC 사용법은 .claude/skills/cell-outputs/SKILL.md.

사이트의 강의 코드 화면은 검증 셀(assert … print("✅")) 대신 이 출력을 "▶ 실행하면" 상자로 보여 준다
(tools/nbparse.py). 빌드가 매번 돌리지 않는다 — 학습이 오래 걸리고 데이터 · GPU 가 필요하기 때문.
실행하지 못한 문제는 JSON 에 넣지 않고, 빌드가 assert 에서 기대값을 뽑는다 ("교안 기대값").

JSON: {"문제번호": {"text": 출력, "check": 검증 셀이 있었나, "fixed": 손으로 고친 값이면 true}}
"""
import contextlib, glob, io, json, linecache, os, re, shutil, signal, sys, tempfile, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nbparse

FOLDER = {'nn': 'NN', 'vb': 'VB', 'ot': 'OT', 'qp': 'QP', 'ye': 'YE'}


class CellTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise CellTimeout()


class Deadline:
    """셀 하나의 시간 제한. 리눅스 · 맥은 SIGALRM, Windows(SIGALRM 없음)는 타이머 스레드가
    메인 스레드에 CellTimeout 예외를 던진다 (파이썬 코드 실행 중이면 바로, 긴 C 연산 중이면 그것이 끝난 뒤)."""
    def __init__(self, force_thread=False):
        self.use_signal = hasattr(signal, 'SIGALRM') and not force_thread
        self.timer = None
        if self.use_signal: signal.signal(signal.SIGALRM, _alarm)

    def start(self, sec):
        if self.use_signal:
            signal.alarm(sec); return
        import ctypes, threading
        tid = threading.main_thread().ident
        def fire():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(CellTimeout))
        self.timer = threading.Timer(sec, fire); self.timer.daemon = True; self.timer.start()

    def stop(self):
        if self.use_signal: signal.alarm(0)
        elif self.timer: self.timer.cancel(); self.timer = None


def _stub_ipython():
    """IPython 이 없는 곳에서도 display · Image · HTML 이 오류 없이 지나가게"""
    try:
        import IPython.display  # noqa: F401
        return
    except Exception:
        pass
    ip = types.ModuleType('IPython'); disp = types.ModuleType('IPython.display')
    class _Any:
        def __init__(self, *a, **k): pass
    disp.display = lambda *a, **k: None
    disp.Image = disp.HTML = disp.Video = disp.Markdown = _Any
    ip.display = disp
    sys.modules['IPython'] = ip; sys.modules['IPython.display'] = disp


def _prep(src):
    """IPython 문법을 순수 파이썬으로: %%writefile, %magic, !shell 줄"""
    lines = src.split('\n')
    m = re.match(r'^%%writefile\s+(-a\s+)?(\S+)', lines[0]) if lines else None
    if m:
        body = '\n'.join(lines[1:]) + '\n'
        return f'open({m.group(2)!r}, {"a" if m.group(1) else "w"!r}, encoding="utf-8").write({body!r})'
    out = []
    for l in lines:
        s = l.lstrip()
        if s.startswith(('%', '!')):
            out.append(l[:len(l) - len(s)] + 'pass  # ' + s)
        else:
            out.append(l)
    return '\n'.join(out)


def _clean(text):
    lines = [l.rstrip() for l in text.replace('\r', '\n').split('\n')]
    lines = [l for l in lines if l.strip() and l.strip() != '✅']
    # 다운로드 진행 표시 · 터미널 제어 문자 줄은 출력이 아니다 (ultralytics 가중치 받기 등)
    lines = [re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', l) for l in lines
             if not re.search(r'Downloading |^내려받기 실패|\d+%\s*[━─]|^\s*\x1b\[K', l)]
    lines = [l for l in lines if l.strip()]
    if len(lines) > 40: lines = lines[:38] + ['…', lines[-1]]
    return '\n'.join(lines)


def _round(v):
    if isinstance(v, float): return round(v, 4)
    if isinstance(v, (list, tuple)): return type(v)(_round(x) for x in v)
    if isinstance(v, dict): return {k: _round(x) for k, x in v.items()}
    return v


def _fmt(v):
    try:
        import numpy as np
        if isinstance(v, np.generic): v = v.item()
        if isinstance(v, np.ndarray):
            return np.array2string(v, precision=4, suppress_small=True, threshold=20, max_line_width=100)
        if isinstance(v, (float, np.floating)): return f'{float(v):.6g}'
    except Exception:
        pass
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return _fmt(v.detach().cpu().numpy()) if v.numel() > 1 else _fmt(v.item())
    except Exception:
        pass
    r = repr(_round(v))
    return r if len(r) <= 200 else r[:197] + '…'


def is_check(src):
    return nbparse.is_check(src)


def study_root(argv):
    """AI_CAMPUS 가 들어 있는 폴더"""
    if '--root' in argv: return os.path.abspath(argv[argv.index('--root') + 1])
    if os.environ.get('STUDY_ROOT'): return os.environ['STUDY_ROOT']
    return os.path.dirname(os.path.dirname(HERE))                         # midterm2 와 같은 폴더


def notebook(root, sid, day):
    nbs = glob.glob(os.path.join(root, 'AI_CAMPUS', f'{FOLDER[sid]}-day{day}', '*lecture*.ipynb'))
    return nbs[0] if nbs else None


def run(sid, day, timeout, root, force_thread=False):
    nb_path = notebook(root, sid, day)
    if not nb_path: sys.exit(f'노트북 없음: {os.path.join(root, "AI_CAMPUS", f"{FOLDER[sid]}-day{day}")}')
    work = tempfile.mkdtemp(prefix=f'cellout_{sid}{day}_')
    for f in os.listdir(os.path.dirname(nb_path)):                      # mynn_day4.py 같은 동봉 파일
        p = os.path.join(os.path.dirname(nb_path), f)
        if os.path.isfile(p): shutil.copy(p, work)
        elif f == 'data' and os.path.isdir(p): shutil.copytree(p, os.path.join(work, 'data'))   # QP: 교안의 data 폴더 (내려받지 않게)
    os.chdir(work); sys.path.insert(0, work)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    _stub_ipython()
    nb_main = types.ModuleType('__main__')                             # 셀에서 정의한 클래스를 torch.save(모델) 이 찾을 수 있게
    sys.modules['__main__'] = nb_main                                  # (pickle 은 __main__ 모듈에서 클래스를 찾는다)
    g = nb_main.__dict__
    try:                                                                # Colab 처럼 display 를 import 없이 쓸 수 있게
        from IPython.display import display as _disp
        g['display'] = _disp
    except Exception:
        g['display'] = lambda *a, **k: None
    nb = json.load(open(nb_path, encoding='utf8'))
    deadline = Deadline(force_thread)

    def execute(src, label):
        buf = io.StringIO(); t0 = time.time(); err = None
        deadline.start(timeout)
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                code_src = _prep(src)
                fname = f'<{label}>'                                   # inspect.getsource 가 셀 코드를 읽을 수 있게
                linecache.cache[fname] = (len(code_src), None, code_src.splitlines(True), fname)
                exec(compile(code_src, fname, 'exec'), g)
        except CellTimeout:
            err = 'timeout'
        except BaseException as e:                                     # SystemExit 포함
            err = f'{type(e).__name__}: {e}'
        finally:
            deadline.stop()
            try:
                import matplotlib.pyplot as plt; plt.close('all')
            except Exception:
                pass
        print(f'  [{label}] {time.time() - t0:5.1f}s {err or "ok"}', file=sys.__stderr__, flush=True)
        return buf.getvalue(), err

    res, pending, last = {}, False, None       # pending: 실행을 미룬 빈칸 셀 / last: 방금 실행한 정답 번호
    deferred = []                               # 빈칸 뒤 · 정답 앞에 온 셀 (NN: 빈칸 → 검증 → 정답 순서)
    blank_src = ''

    def values(src):
        """assert 의 왼쪽 식을 실제로 계산한 값 — 검증 셀이 ✅ 만 찍을 때 보여 줄 것"""
        lines = []
        for expr, _, sym in nbparse.assert_parts(src):
            if not sym: continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    v = eval(expr, g)
                lines.append(f'{expr} {"=" if sym == "=" else "→"} {_fmt(v)}')
            except Exception:
                pass
        return '\n'.join(lines)

    def after(num, i, src):
        out, err = execute(src, f'셀 {i}')
        if num and is_check(src):
            r = res[num]
            if not _clean(r['text'] + out) and not err: out = values(src)   # 정답 · 검증 셀 모두 아무것도 안 찍었을 때만
            r['text'] += ('\n' if r['text'] and out else '') + out; r['check'] = True
            if err and not r['err']: r['err'] = err
            return True
        return False

    qp_next = None
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'markdown':
            m = nbparse.qp_md(nbparse._src(c))
            if m: qp_next = m[0]
            continue
        if c['cell_type'] != 'code': continue
        src = nbparse._src(c).strip('\n')
        if not src.strip(): continue
        first = src.split('\n', 1)[0]
        qt = nbparse.QP_TODO.match(first)
        nxt = None if nbparse.QP_HINT.match(first) else qp_next
        if not nbparse.QP_HINT.match(first): qp_next = None
        if qt or (nxt and 'TODO' in src):                               # QP 직접 구현: 풀이(notes/qp_solutions)로 채워 실행
            num = qt.group(1) if qt else nxt
            sol = nbparse.qp_fill(src, nbparse.qp_solutions(nb_path).get(num))
            if sol is None:
                print(f'  [{num}] 풀이 없음 — TODO 그대로라 건너뜀', file=sys.__stderr__); last = None; continue
            out, err = execute(sol, f'풀이 {num}')
            res[num] = {'text': out, 'err': err, 'check': False}; last = num
            continue
        if nbparse.QP_HINT.match(first) or (first.startswith('#@title') and '🔒' in first and 'show_answer' in src):
            continue                                                    # QP 힌트 · 잠긴 정답 셀
        if '정답 보기' in first or ('b64decode' in src and '@title' in first):
            num, sol = nbparse._solution(nbparse._answer(src))
            if num and sol and pending:
                sol = nbparse.fill_blanks(blank_src, sol) or nbparse.fill_hints(blank_src, sol) or sol           # 빈칸 셀의 나머지 코드(도우미 함수 등)도 실행
                out, err = execute(sol, f'정답 {num}')
                res[num] = {'text': out, 'err': err, 'check': False}
                last = num
                for j, d in deferred:
                    if after(last, j, d) is False: last = None
            pending, deferred = False, []
            continue
        if src.lstrip().startswith('#@title') and 'display(' in src:   # 그림 셀
            continue
        if '____' in src:
            pending = True; last = None; blank_src = src; continue
        if pending:
            deferred.append((i, src)); continue
        if not after(last, i, src): last = None
        else: last = None

    final = {}
    for num, r in res.items():
        text = _clean(r['text'])
        ok = text and not r['err']
        print(f'{num:6s} {"OK " if ok else "-- "} {(r["err"] or "")[:70]}', file=sys.__stderr__)
        if ok:
            final[num] = {'text': text, 'check': r['check']}
    return final


def _days(root, sid):
    return sorted(int(m.group(1)) for d in glob.glob(os.path.join(root, 'AI_CAMPUS', f'{FOLDER[sid]}-day*'))
                  for m in [re.search(r'day(\d+)$', d)] if m and notebook(root, sid, int(m.group(1))))


def _assert_days(root, jobs):
    """사이트에 "교안 기대값" 상자가 남는 Day 만"""
    out = []
    for sid, day in jobs:
        n = sum(b.get('run') == 'assert' for L in nbparse.parse(notebook(root, sid, day)) if L
                for t in L['topics'] for b in t['blocks'])
        print(f'{sid}{day}: 교안 기대값 {n}개', file=sys.__stderr__)
        if n: out.append((sid, day))
    return out


def save(sid, day, final):
    path = os.path.join(os.path.dirname(HERE), 'notes', f'cell_outputs.{sid}{day}.json')
    old = json.load(open(path, encoding='utf8')) if os.path.exists(path) else {}
    for k, v in old.items():                                            # 손으로 고친 항목(fixed)은 지키고, 이번에 실패한 것은 이전 값 유지
        if v.get('fixed') or k not in final: final[k] = v
    with open(path, 'w', encoding='utf8') as f:
        json.dump(dict(sorted(final.items(), key=lambda kv: [(0, int(x)) if x.isdigit() else (1, x) for x in re.split(r'[-· ]', kv[0])])),
                  f, ensure_ascii=False, indent=1)
        f.write('\n')
    print(f'→ {path}  {len(final)}개', file=sys.__stderr__)


def main():
    argv = sys.argv[1:]
    opts = {'--timeout', '--root', '--only'}
    args = [a for i, a in enumerate(argv) if not a.startswith('--') and (i == 0 or argv[i - 1] not in opts)]
    timeout = int(argv[argv.index('--timeout') + 1]) if '--timeout' in argv else 600
    root = study_root(argv)
    if not os.path.isdir(os.path.join(root, 'AI_CAMPUS')):
        sys.exit(f'AI_CAMPUS 폴더를 못 찾았습니다: {root}\n  → --root "<AI_CAMPUS 가 들어 있는 폴더>" 를 붙이세요')
    if args and args[0] == 'all':
        jobs = [(sid, d) for sid in ('nn', 'vb', 'ot', 'qp', 'ye') for d in _days(root, sid)]
        if '--only' in argv and argv[argv.index('--only') + 1] == 'assert':
            jobs = _assert_days(root, jobs)
        import subprocess
        for sid, d in jobs:                                             # Day 마다 새 프로세스 (변수 · 모듈이 섞이지 않게)
            print(f'\n===== {sid} Day {d} =====', file=sys.__stderr__, flush=True)
            subprocess.run([sys.executable, '-X', 'utf8', '-I', os.path.abspath(__file__), sid, str(d),
                            '--timeout', str(timeout), '--root', root])
        return
    if not sys.flags.utf8_mode:                                         # Windows: 노트북의 open() 이 한글을 cp949 로 쓰지 않게
        import subprocess
        sys.exit(subprocess.run([sys.executable, '-X', 'utf8', '-I', os.path.abspath(__file__)] + argv).returncode)
    sid, day = args[0], int(args[1])
    save(sid, day, run(sid, day, timeout, root, force_thread='--thread-timeout' in argv))


if __name__ == '__main__':
    main()
