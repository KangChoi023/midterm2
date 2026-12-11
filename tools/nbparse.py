#!/usr/bin/env python3
"""주피터 노트북(.ipynb) · 파워포인트(.pptx) 강의 -> lecture_parse.parse 와 같은 교시별 구조.

    parse(path) -> [ {n, title, goals, topics:[{id,title,example,html,text,blocks,files,desc}], fills} x8 ]

.ipynb : 마크다운 머리글 "# 1교시 · 제목" / "## 1교시 — 제목" 이 교시, 그 아래 "###" 하나가 토픽.
         "#### ✏️ 빈칸 채우기 · 괄호 넣기" 는 fills 로 (바로 뒤 "🔒 정답 보기" 셀의 base64 를 풀어 해설로).
         빈칸(____) 코드 셀은 강의 원문 · 코드 패널에서 그 "🔒 정답 보기" 의 정답 코드로 바꿔 보여 준다 (빈칸 탭은 문제 그대로).
.pptx  : 슬라이드 글자만 읽는다. 바닥글 "… · S3 제목" 이나 "11:00 · S3 제목" 으로 교시를 나누고 슬라이드 하나가 토픽.

사용(확인용):  python3 -I nbparse.py <파일> [교시]
"""
import re, html, sys, json, zipfile, base64

# ---------------- 아주 작은 마크다운 → html (노트북 설명 셀용) ----------------

def _inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r'`([^`]+)`', lambda m: '<code>' + m.group(1) + '</code>', t)
    t = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', t)
    t = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<em>\1</em>', t)
    t = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', t)                       # 그림은 노트북 밖에서 깨지므로 뺀다
    t = re.sub(r'\[([^\]]+)\]\((https?://[^)\s]+)\)', r'<a href="\2" target="_blank" rel="noopener">\1</a>', t)
    return t

def md_html(md):
    """제목(h5)·문단·목록·표·인용·코드 펜스 정도만. 코드 펜스는 <pre> 로 두고 lecture 쪽 블록 처리에 맡기지 않는다."""
    out, lines, i = [], md.split('\n'), 0
    while i < len(lines):
        l = lines[i]
        if l.strip().startswith('```'):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith('```'): j += 1
            out.append('<pre><code>' + html.escape('\n'.join(lines[i + 1:j])) + '</code></pre>'); i = j + 1; continue
        if re.match(r'^\s*\|', l):
            rows = []
            while i < len(lines) and re.match(r'^\s*\|', lines[i]):
                if not re.match(r'^\s*\|[\s:|-]+\|\s*$', lines[i]):
                    rows.append([c.strip() for c in lines[i].strip().strip('|').replace('\\|', '\x00').split('|')])
                i += 1
            if rows:
                h = '<table><thead><tr>' + ''.join(f'<th>{_inline(c.replace(chr(0), "|"))}</th>' for c in rows[0]) + '</tr></thead><tbody>'
                h += ''.join('<tr>' + ''.join(f'<td>{_inline(c.replace(chr(0), "|"))}</td>' for c in r) + '</tr>' for r in rows[1:])
                out.append(h + '</tbody></table>')
            continue
        m = re.match(r'^\s*(#{1,6})\s+(.*)$', l)
        if m: out.append(f'<h5>{_inline(m.group(2))}</h5>'); i += 1; continue
        if re.match(r'^\s*>', l):
            buf = []
            while i < len(lines) and re.match(r'^\s*>', lines[i]): buf.append(re.sub(r'^\s*>\s?', '', lines[i])); i += 1
            out.append('<blockquote>' + md_html('\n'.join(buf)) + '</blockquote>'); continue
        if re.match(r'^\s*([-*+]|\d+[.)])\s+', l):
            tag = 'ol' if re.match(r'^\s*\d', l) else 'ul'; items = []
            while i < len(lines) and (re.match(r'^\s*([-*+]|\d+[.)])\s+', lines[i]) or (lines[i].startswith('  ') and lines[i].strip() and items)):
                mm = re.match(r'^\s*(?:[-*+]|\d+[.)])\s+(.*)$', lines[i])
                if mm: items.append(mm.group(1))
                else: items[-1] += ' ' + lines[i].strip()
                i += 1
            out.append(f'<{tag}>' + ''.join(f'<li>{_inline(x)}</li>' for x in items) + f'</{tag}>'); continue
        if re.match(r'^\s*(---+|\*\*\*+)\s*$', l) or not l.strip(): i += 1; continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r'^\s*(#|>|\||```|[-*+]\s|\d+[.)]\s)', lines[i]):
            buf.append(lines[i].strip()); i += 1
        if buf: out.append('<p>' + '<br>'.join(_inline(x) for x in buf) + '</p>')
        else: i += 1
    return '\n'.join(out)

def _text(h):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', h))).strip()

# ---------------- 노트북 ----------------

LESSON_RE = re.compile(r'^#{1,2}\s*(\d+)\s*교시\s*[·:—–-]?\s*(.*?)\s*(?:\(\d{1,2}:\d{2}\s*[–~-]\s*\d{1,2}:\d{2}\))?\s*$')
TOPIC_RE = re.compile(r'^###\s+(.*)$')
FILL_RE = re.compile(r'^(?:####|##)\s*✏️?\s*(.*)$')     # YE 는 '## ✏️ 빈칸 채우기 N' (교시 제목이 아니다)

def _src(c):
    s = c.get('source', '')
    return ''.join(s) if isinstance(s, list) else s

def _outputs(c):
    """코드 셀의 텍스트 출력만 (그림·html 출력은 뺀다)"""
    out = []
    for o in c.get('outputs', []):
        if o.get('output_type') == 'stream': out.append(''.join(o.get('text', '')))
        elif 'data' in o and 'text/plain' in o['data']: out.append(''.join(o['data']['text/plain']))
        elif o.get('output_type') == 'error': out.append(f"{o.get('ename', '')}: {o.get('evalue', '')}")
    return '\n'.join(x.rstrip('\n') for x in out if x.strip())

def _answer(code):
    """'🔒 정답 보기' 셀: base64 문자열 조각을 이어 붙여 푼다."""
    parts = re.findall(r'"([A-Za-z0-9+/=]+)"', code)
    try: return base64.b64decode(''.join(parts)).decode('utf8')
    except Exception: return ''

def _solution(ans):
    """정답 글 '── 정답 1-1 ──\\n코드\\n\\n💡 해설\\n…' → (번호, 코드). 코드가 없으면 ('', '')"""
    m = re.match(r'\s*──\s*정답\s*([^─\n]*?)\s*──\s*\n', ans)
    if not m: return '', ''
    code = re.split(r'\n\s*💡\s*해설', ans[m.end():], 1)[0].strip('\n')
    return m.group(1).strip(), code if code.strip() else ''

def fill_blanks(blank, sol):
    """빈칸(____) 셀의 빈칸 줄을 정답 코드의 같은 줄로 바꿔 끼운다 — 셀에 있던 다른 코드(도우미 함수 등)를 지키려고.
    빈칸 줄 하나라도 정답에서 짝을 못 찾으면 None (그때는 정답 코드만 쓴다)."""
    if '____' not in blank: return None
    code = lambda l: re.split(r'\s+#', l, 1)[0].strip()                 # 끝 주석 · 들여쓰기 무시
    sl = sol.split('\n'); out, j = [], 0
    for line in blank.split('\n'):
        if '____' not in line:                                          # 같은 줄이 정답에도 있으면 그 뒤에서부터 찾는다
            out.append(line)                                            # (x = torch.zeros(…) 다음의 x = ____ 가 앞줄과 짝지어지지 않게)
            k = next((k for k in range(j, len(sl)) if code(sl[k]) == code(line) and code(line)), None)
            if k is not None: j = k + 1
            continue
        pat = re.compile('^' + '(.+?)'.join(re.escape(part) for part in code(line).split('____')) + '$')
        for k in range(j, len(sl)):
            if pat.match(code(sl[k])):
                out.append(line[:len(line) - len(line.lstrip())] + sl[k].strip()); j = k + 1; break
        else:
            return None
    return '\n'.join(out)

def fill_hints(blank, sol):
    """정답이 '# 빈칸: 답1 / 답2 / …' 한 줄 힌트뿐일 때 — 빈칸(____)마다 앞뒤 글자가 맞는 힌트에서 빈칸 값을 꺼내 차례로 채운다.
    (VB D5 7-3: 정답 셀에 run_intrusion 코드 없이 힌트만 있음) 하나라도 못 채우면 None."""
    m = re.match(r'\s*#\s*빈칸\s*[:：]\s*(.+)$', sol.strip())
    if not m or '\n' in sol.strip() or '____' not in blank: return None
    hints = [h.strip() for h in m.group(1).split(' / ') if h.strip()]
    used, out = set(), []
    for line in blank.split('\n'):
        while '____' in line:
            i = line.index('____')
            before = re.split(r'\s+#', line[:i])[0].lstrip()[-24:]
            after = re.split(r'\s+#', line[i + 4:])[0].strip()
            got = None
            for bl, al in [(b, a) for b in (24, 12, 6) for a in (24, 12, 6, 3, 1, 0)]:   # 앞뒤 글자는 힌트에 일부만 있을 수 있다 — 줄여 가며
                pat = re.escape(before[-bl:]) + r'(.+)' + (re.escape(after[:al]) if al and after else r'$')
                got = next(((k, mm) for k, h in enumerate(hints) if k not in used for mm in [re.search(pat, h)] if mm), None)
                if got: break
            if not got: return None
            used.add(got[0]); line = line[:i] + got[1].group(1).strip() + line[i + 4:]
        out.append(line)
    return '\n'.join(out)

def _block(code):
    lines = code.split('\n')
    shell = [l for l in lines if l.strip() and not l.strip().startswith('#')]
    if shell and all(l.lstrip().startswith(('!', '%')) for l in shell): return {'kind': 'cmd', 'lang': 'bash', 'text': code}
    return {'kind': 'code', 'lang': 'python', 'text': code}

# ---------------- 검증 셀 → "▶ 실행하면" ----------------
# 빈칸 정답 코드 바로 뒤의 검증 셀(assert … print("✅"))은 코드로 보여 주지 않고, 정답 코드를 돌렸을 때의 출력으로 바꾼다.
#   출력: notes/cell_outputs.<sid><day>.json (tools/cell_outputs.py 가 실제로 실행해 모은 값)
#   없으면: assert 에서 기대값을 뽑는다 ("교안 기대값")

def is_check(src):
    return bool(re.search(r'^\s*assert\b', src, re.M) or re.search(r'print\(\s*["\']✅', src))

_OUTS = {}

def _cell_outputs(path):
    m = re.search(r'(NN|VB|OT|QP)-day(\d+)', path.replace('\\', '/'))
    if not m: return {}
    key = m.group(1).lower() + m.group(2)
    if key not in _OUTS:
        import os
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notes', f'cell_outputs.{key}.json')
        _OUTS[key] = json.load(open(f, encoding='utf8')) if os.path.exists(f) else {}
    return _OUTS[key]

# ---- QP 노트북: "✍️ 직접 구현 N-M" 셀 (TODO 칸) · 💡 힌트 셀 · 🔒 잠긴 정답 ----
# 정답이 강사 잠금 코드로 잠겨 있어, 풀이는 notes/qp_solutions.qp<N>.json (YE 는 .ye<N>.json) 에 직접 쓴다 (assert 로 실행해 확인한 것):
#   {"1-1": ["n_params = …", "fp32_mb = …"], …}  — TODO 줄 순서대로 하나씩 바꿔 끼운다 (여러 줄은 \n,
#   들여쓰기는 TODO 줄을 따른다). "# TODO …" 주석 줄 바로 다음의 pass 줄은 지운다.
QP_TODO_RE = re.compile(r'^#\s*✍️\s*(?:직접 구현\s*(\d+-\d+)|과제\s*(\d+))')
QP_MD_RE = re.compile(r'^\s*\*\*(?:✍️\s*직접 구현\s*(\d+-\d+)|과제\s*(\d+)\s*\(\d+\s*점\))\*\*\s*(.*)', re.S)

class _QPMatch:
    def __init__(self, k): self.k = k
    def group(self, i=0): return self.k

class QP_TODO:
    """'# ✍️ 직접 구현 3-1 …' → 키 '3-1', '# ✍️ 과제 2 …' (미니 프로젝트) → 키 '과제 2'"""
    @staticmethod
    def match(first):
        m = QP_TODO_RE.match(first)
        return _QPMatch(m.group(1) or f'과제 {m.group(2)}') if m else None

def qp_md(body):
    """문제 문장 마크다운 → (키, 문장) 또는 None"""
    m = QP_MD_RE.match(body)
    return (m.group(1) or f'과제 {m.group(2)}', m.group(3)) if m else None
QP_HINT = re.compile(r'^#@title\s*💡\s*힌트')
_SOLS = {}

def qp_solutions(path):
    m = re.search(r'(QP|YE)-day(\d+)', path.replace('\\', '/'))
    if not m: return {}
    key = m.group(1).lower() + m.group(2)
    if key not in _SOLS:
        import os
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notes', f'qp_solutions.{key}.json')
        _SOLS[key] = json.load(open(f, encoding='utf8')) if os.path.exists(f) else {}
    return _SOLS[key]

def qp_fill(src, sol):
    """TODO 줄을 풀이로 바꾼 코드. 풀이 수가 TODO 줄 수와 다르면 None"""
    lines = src.split('\n'); todo = [i for i, l in enumerate(lines) if 'TODO' in l]
    if not sol or len(sol) != len(todo): return None
    out, skip = [], set()
    for i, l in enumerate(lines):
        if i in skip: continue
        if i in todo:
            ind = l[:len(l) - len(l.lstrip())]
            rep = sol[todo.index(i)]
            out.extend(ind + r for r in rep.split('\n'))
            if l.lstrip().startswith('#'):                             # "# TODO …" 다음의 (주석 줄들 +) pass 는 지운다
                j = i + 1
                while j < len(lines) and lines[j].strip().startswith('#') and 'TODO' not in lines[j]: j += 1
                if j < len(lines) and lines[j].strip() == 'pass': skip.update(range(i + 1, j + 1))
            continue
        out.append(l)
    return '\n'.join(out)

def qp_hints(src):
    b = re.findall(r'"([A-Za-z0-9+/=]{16,})"', src)
    try: return [h.strip() for h in base64.b64decode(''.join(b)).decode('utf8').split('\x1e') if h.strip()]
    except Exception: return []

def assert_parts(src):
    """검증 셀의 assert 들 → [(식, 기대값 또는 None, 표시 기호)]  (식 = 실행하면 값을 얻을 수 있는 코드)"""
    import ast
    parts = []
    def walk(e):
        if isinstance(e, ast.BoolOp) and isinstance(e.op, ast.And):
            for v in e.values: walk(v)
        elif isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], ast.Eq):
            parts.append((ast.unparse(e.left), ast.unparse(e.comparators[0]), '='))
        elif isinstance(e, ast.Call) and getattr(e.func, 'attr', getattr(e.func, 'id', '')) in ('allclose', 'isclose', 'array_equal') and len(e.args) >= 2:
            parts.append((ast.unparse(e.args[0]), ast.unparse(e.args[1]), '≈'))
        else:
            parts.append((ast.unparse(e), None, ''))
    for line in re.findall(r'^[ \t]*(assert\b.*)$', src, re.M):
        stmt = re.sub(r';\s*print\(.*$', '', line).strip()
        try:
            node = ast.parse(stmt).body[0]
            walk(node.test)
        except Exception:
            parts.append((stmt[6:].strip(), None, ''))
    return parts

def _asserts(src):
    """검증 셀의 assert · ✅ 메시지 → 기대값 줄 (실행하지 못했을 때)"""
    out = []
    for a, b, sym in assert_parts(src):
        line = f'{a} {sym} {b}' if b is not None else a
        if re.search(r'\bfor\b', line) or len(line) > 140: continue       # all(… for …) 같은 검사식은 값이 아니라서 뺀다
        out.append(line)
    out += [m.strip() for m in re.findall(r'print\(\s*f?["\'](✅[^"\']+)["\']', src) if m.strip() != '✅']
    return '\n'.join(out)

def _tidy(text):
    """출력에서 검증용 표시를 걷어 낸다: 줄 앞뒤 ✅, 채점 셀 줄(과제 N +20 · 자동 채점)"""
    out = []
    for l in text.split('\n'):
        if re.match(r'^\s*(✅\s*)?과제\s*\d+\s+\+\d+', l) or re.match(r'^\s*자동 채점', l): continue
        l = re.sub(r'^(\s*)✅\s?', r'\1', l)
        l = re.sub(r'\s*✅\s*$', '', l)
        if l.strip(): out.append(l.rstrip())
    return '\n'.join(out)

def _run_blocks(outs, num, check_src):
    """정답 번호의 출력 블록 — 검증 셀의 코드(print · assert · 그래프)는 보여 주지 않는다 (사이트는 그림을 못 그린다)"""
    blocks = []
    o = outs.get(num)
    text = _tidy(o['text']) if o and o.get('text') else ''
    if text:
        if re.search(r'\d\s*(ms|초)(?![가-힣])|\(\d+(\.\d+)?\s*s\)|\d\s*시간', text):
            text += '\n(시간 · 속도 숫자는 실행한 컴퓨터마다 다릅니다)'
        blocks.append({'kind': 'out', 'lang': 'text', 'text': text, 'run': 'run'})
    elif check_src:
        exp = _tidy(_asserts(check_src))
        if exp: blocks.append({'kind': 'out', 'lang': 'text', 'text': exp, 'run': 'assert'})
    return blocks

def _chunks(src):
    """마크다운 셀을 머리글(#…) 줄마다 잘라 [(머리글 줄 또는 '', 본문)]"""
    out, head, buf, fence = [], '', [], False
    for line in src.split('\n'):
        if line.lstrip().startswith('```'): fence = not fence       # 코드 상자 안의 '# 주석' 은 머리글이 아니다
        if not fence and re.match(r'^#{1,4}\s', line):
            if head or any(x.strip() for x in buf): out.append((head, '\n'.join(buf)))
            head, buf = line.strip(), []
        else: buf.append(line)
    if head or any(x.strip() for x in buf): out.append((head, '\n'.join(buf)))
    return out

PROBLEM_RE = re.compile(r'^\s*\*\*문제\s*([\d·\s-]+)\*\*')

def parse_ipynb(path):
    nb = json.load(open(path, encoding='utf8'))
    lessons = {}
    st = {'cur': None, 'topic': None, 'fill': None, 'blank': None,   # blank: 마지막 빈칸(____) 코드가 들어간 곳
          'checks': [], 'solved': None, 'qp_q': {}, 'qp_hint': []}    # checks: 빈칸 뒤 · 정답 앞에 온 검증 셀 / solved: 방금 넣은 정답 (번호, 토픽, 위치)
    outs = _cell_outputs(path)
    sols = qp_solutions(path)
    is_qp = bool(re.search(r'(?:QP|YE)-day\d+', path.replace('\\', '/')))

    def insert_after(t, k, blocks):
        """토픽 t 의 블록 k 바로 뒤에 blocks 를 넣고 md 의 [[BLOCK]] 순서도 맞춘다"""
        if not blocks: return
        n0 = len(t['blocks']); t['blocks'].extend(blocks)
        tag = f'[[BLOCK {k}]]'
        new = ''.join(f'\n[[BLOCK {n0 + j}]]' for j in range(len(blocks)))
        for j, x in enumerate(t['md']):
            if tag in x: t['md'][j] = x.replace(tag, tag + new, 1); return
        t['md'].extend(f'[[BLOCK {n0 + j}]]' for j in range(len(blocks)))

    def flush(check_src=''):
        """정답 → 검증 순서(VB)에서 미뤄 둔 출력 상자를 넣는다"""
        if st['solved'] is None: return
        num, t, pos = st['solved']; st['solved'] = None
        insert_after(t, pos, _run_blocks(outs, num, check_src))

    def new_topic(title, md=''):
        st['fill'] = None
        st['topic'] = {'title': title, 'md': [md] if md.strip() else [], 'blocks': []}
        st['cur']['topics'].append(st['topic'])

    for c in nb.get('cells', []):
        src = _src(c).strip('\n')
        if not src.strip(): continue
        if c['cell_type'] == 'markdown':
            flush()
            for head, body in _chunks(src):
                m = LESSON_RE.match(head) if head else None
                if m:
                    n = int(m.group(1))
                    st['cur'] = lessons.setdefault(n, {'n': n, 'title': m.group(2).strip() or f'{n}교시', 'goals': [], 'topics': [], 'fills': []})
                    st['topic'] = st['fill'] = None
                    gm = re.search(r'\*\*학습 목표\*\*\s*\n((?:\s*[-*]\s+.*\n?)+)', body)
                    if gm:
                        st['cur']['goals'] = [_text(_inline(g)) for g in re.findall(r'^\s*[-*]\s+(.*)$', gm.group(1), re.M)]
                        body = body[:gm.start()] + body[gm.end():]
                    if re.sub(r'(?m)^\s*(---+)?\s*$', '', body).strip(): new_topic('들어가며', body)
                    continue
                if st['cur'] is None: continue                  # 1교시 앞(사용법·자료 목록)은 건너뛴다
                dm = re.match(r'^##\s*✍️\s*(?:직접 구현\s*(\d+-\d+))', head or '')
                if dm:                                          # YE: '## ✍️ 직접 구현 N-M — …' → 문제 문장 + 다음 코드 셀이 TODO
                    new_topic(re.sub(r'^#+\s*✍️\s*', '', head).strip(), '')
                    st['qp_q'][dm.group(1)] = re.split(r'\n\s*#{3,}', body)[0].strip(); st['qp_next'] = dm.group(1); continue
                fm0 = FILL_RE.match(head) if head else None
                if head and re.match(r'^#{1,2}\s', head) and not (fm0 and re.search(r'빈칸|괄호|과제', fm0.group(1))): st['cur'] = st['topic'] = st['fill'] = None; continue   # 교시가 아닌 큰 제목
                fm = FILL_RE.match(head) if head else None
                if fm and re.search(r'빈칸|괄호|과제', fm.group(1)):
                    st['fill'] = {'title': fm.group(1).strip(), 'q': [body], 'code': [], 'ans': ''}
                    st['cur']['fills'].append(st['fill']); st['topic'] = None; continue
                if head:
                    new_topic(re.sub(r'^#+\s*', '', head).strip(), body); continue
                qm = qp_md(body)
                if qm: st['qp_q'][qm[0]] = re.split(r'\n\s*>|막히면 아래', qm[1])[0].strip(); st['qp_next'] = qm[0]
                pm = PROBLEM_RE.match(body)
                if pm:                                          # NN 노트북: "**문제 1-1** …" 다음 코드 셀이 빈칸
                    st['fill'] = {'title': '빈칸 채우기 ' + pm.group(1).strip(), 'q': [body], 'code': [], 'ans': ''}
                    st['cur']['fills'].append(st['fill']); continue
                if st['fill'] is not None and not st['fill']['ans']: st['fill']['q'].append(body); continue
                if st['topic'] is None: new_topic('들어가며')
                st['topic']['md'].append(body)
        elif c['cell_type'] == 'code' and st['cur'] is not None:
            first = src.split('\n', 1)[0]
            if QP_HINT.match(first):                                      # QP 💡 힌트 — 다음 직접 구현 블록의 해설로
                flush(); st['qp_hint'] = qp_hints(src); continue
            qt = QP_TODO.match(first)
            nxt = st.pop('qp_next', None)
            if qt or (nxt and 'TODO' in src):                             # QP 직접 구현 — TODO 를 풀이로 채운 코드
                flush()                                                   # (첫 줄이 %%writefile 이어도 바로 앞 문제 문장으로 번호를 안다)
                num = qt.group(1) if qt else nxt
                filled = qp_fill(src, sols.get(num))
                q = _text(md_html(st['qp_q'].get(num, '')))
                q = re.split(r'(?<=[.?!다요])\s', q, 1)[0] if len(q) > 90 else q
                hint = '\n'.join(f'{k + 1}. {h}' for k, h in enumerate(st['qp_hint']))      # 강사님 힌트 (번호 목록)
                body = filled if filled is not None else src
                b = dict(_block(f'# ✏️ 문제 {num} — ' + ('풀이를 채운 코드' if filled is not None else '빈칸(TODO) 그대로') + '\n' + (body.split('\n', 1)[1] if qt else body)),
                         solved=num, q=q, expl=hint, qp=('solved' if filled is not None else 'todo'))
                if st['topic'] is None: new_topic('들어가며')
                t = st['topic']; t['blocks'].append(b); t['md'].append(f'[[BLOCK {len(t["blocks"]) - 1}]]')
                st['solved'] = (num, t, len(t['blocks']) - 1); st['qp_hint'] = []
                continue
            if '정답 보기' in first or ('b64decode' in src and '@title' in first):
                ans = _answer(src)
                if st['fill'] is not None: st['fill']['ans'] += ('\n' if st['fill']['ans'] else '') + ans
                # 강의 원문 · 코드 패널에는 빈칸(____) 코드 대신 정답을 채운 코드를 보여 준다 (빈칸·괄호 탭은 문제 그대로)
                num, sol = _solution(ans)
                flush()
                if sol and st['blank'] is not None:
                    where, k = st['blank']
                    blank_src = k[0]['blocks'][k[1]]['text'] if where == 'topic' and k[0] is st['topic'] else \
                        (st['fill']['code'][-1] if st['fill'] is not None and st['fill']['code'] else '')
                    sol = fill_blanks(blank_src, sol) or fill_hints(blank_src, sol) or sol   # 빈칸 셀의 나머지 코드도 지킨다
                    sol = f'# ✏️ 문제 {num} — 빈칸을 정답으로 채운 코드\n' + sol if num else sol
                    t, pos = None, None
                    if where == 'topic' and k[0] is st['topic']:
                        k[0]['blocks'][k[1]] = dict(_block(sol), solved=num); t, pos = k
                    elif where == 'fill' and st['topic'] is not None:
                        t = st['topic']
                        t['blocks'].append(dict(_block(sol), solved=num)); t['md'].append(f'[[BLOCK {len(t["blocks"]) - 1}]]')
                        pos = len(t['blocks']) - 1
                    if t is not None and num:
                        chk = '\n'.join(st['checks'])                      # NN: 빈칸 → 검증 → 정답 순서
                        if chk: insert_after(t, pos, _run_blocks(outs, num, chk))
                        else: st['solved'] = (num, t, pos)                # VB: 정답 → 검증 순서 — 다음 셀을 보고 넣는다
                st['blank'] = None; st['checks'] = []
                continue
            if '____' in src: st['blank'] = ('fill', None) if (st['fill'] is not None and not st['fill']['ans']) else ('topic', None)
            if st['blank'] is not None and '____' not in src and is_check(src):
                st['checks'].append(src); continue                          # 정답이 나오면 출력 상자로
            if st['solved'] is not None and is_check(src):
                flush(src); continue
            if sols is not None and is_qp and is_check(src) and st['topic'] is not None and st['topic']['blocks'] \
                    and st['topic']['blocks'][-1]['kind'] in ('code', 'out'):        # QP: 시연 코드 뒤 확인 셀 → 그 코드의 기대값 상자
                flush()
                t = st['topic']
                for b in _run_blocks({}, '', src):
                    t['blocks'].append(b); t['md'].append(f'[[BLOCK {len(t["blocks"]) - 1}]]')
                continue
            if re.match(r'\s*score\s*=\s*0\b', src) and is_check(src):        # 과제 채점 셀 — 점수만 매기는 검증 코드라 보여 주지 않는다
                flush(); continue
            flush()
            if st['fill'] is not None and not st['fill']['ans']: st['fill']['code'].append(src); continue
            if st['topic'] is None: new_topic('들어가며')
            t = st['topic']
            t['blocks'].append(_block(src)); t['md'].append(f'[[BLOCK {len(t["blocks"]) - 1}]]')
            if '____' in src: st['blank'] = ('topic', (t, len(t['blocks']) - 1))
            out = _outputs(c)
            if out:
                t['blocks'].append({'kind': 'out', 'lang': 'text', 'text': out}); t['md'].append(f'[[BLOCK {len(t["blocks"]) - 1}]]')
    flush()
    res = []
    for n in range(1, 9):
        L = lessons.get(n)
        if not L: res.append(None); continue
        topics = []
        for t in L['topics']:
            h = '\n'.join(x if x.startswith('[[BLOCK') else md_html(x) for x in t['md'] if x.strip())
            title = re.sub(r'^[▶📌⚠️\s]+', '', _text(_inline(t['title'])))
            topics.append({'id': len(topics), 'title': title, 'example': '예제' in title, 'html': h,
                           'text': _text(re.sub(r'\[\[BLOCK \d+\]\]', ' ', h)), 'blocks': t['blocks'], 'files': [], 'desc': ''})
        fills = []
        for f in L['fills']:
            q = '\n'.join(md_html(x) for x in f['q'] if x.strip())
            q += ''.join('<pre class="fillpre"><code data-hl="1">' + html.escape(c) + '</code></pre>' for c in f['code'])
            w = ('<pre class="fillpre"><code>' + html.escape(f['ans']) + '</code></pre>') if f['ans'] else ''
            kind = 'blank' if '빈칸' in f['title'] else 'paren' if '괄호' in f['title'] else 'task'
            fills.append({'id': '', 'title': _text(_inline(f['title'])), 'kind': kind, 'q': q, 'w': w, 'text': _text(q + ' ' + w)})
        res.append({'n': n, 'title': _text(_inline(L['title'])), 'goals': L['goals'], 'topics': topics, 'fills': fills,
                    'codes': lesson_codes(n, L['topics'], L['fills'])})
    return res

# ---------------- 교시의 코드 목록 (상세 학습의 코드 블록) ----------------
# 강의 원문 · 빈칸 섹션 대신, 노트의 <<CODE 키 | 제목>> 자리에 붙는다. 교안 코드가 하나도 빠지지 않게:
#   ① 토픽의 코드 셀 전부 (정답을 채운 빈칸 셀 = 키 '3-1', 시연 셀 = 키 '3-c1') — 그림만 띄우는 셀(#@title 🖼)은 뺀다
#   ② 빈칸 정답에만 있고 코드 셀로는 안 나온 코드 (NN D4 처럼) — 정답 글에서 꺼낸다
# 빈칸 문제의 문장(q) · 💡 해설(expl)도 같은 키의 블록에 붙는다.

FIG_CELL = re.compile(r'^\s*#@title\s*🖼')
SOLVED_HEAD = re.compile(r'^# ✏️ 문제 [^\n]*\n')

def _fill_info(f):
    """빈칸 하나 → (번호, 문제 문장, 해설, 정답 코드)"""
    num, sol = _solution(f['ans']) if f['ans'] else ('', '')
    q0 = _text(md_html(f['q'][0])) if f['q'] else ''
    m = re.match(r'\s*문제\s*([\d]+\s*-\s*[\d]+)\s*', q0)
    if not num and m: num = re.sub(r'\s', '', m.group(1))
    q = q0[m.end():] if m else q0
    q = re.split(r'(?<=[.?!다요])\s', q, 1)[0] if len(q) > 90 else q            # 첫 문장
    parts = re.split(r'\n\s*💡\s*해설\s*\n?', f['ans'] or '', 1)
    expl = parts[1].strip() if len(parts) > 1 else ''
    expl = re.split(r'\n\s*[─—-]{2,}\s*정답', expl, 1)[0].strip()      # 정답 셀 하나에 다음 문제 정답이 이어 붙은 경우 (NN D4 4-3 → 4-4)
    return num, q.strip(), expl, sol

def lesson_codes(n, topics, fills):
    info = {}
    for f in fills:
        num, q, expl, sol = _fill_info(f)
        if num: info[num] = {'q': q, 'expl': expl, 'sol': sol}
    codes, used, demo = [], set(), 0
    for t in topics:
        title = re.sub(r'^[▶📌⚠️\s]+', '', _text(_inline(t['title'])))
        toks, seen = [], set()
        for x in t['md']:                        # 본문 순서대로: [[BLOCK i]] (코드 셀) 와 마크다운 속 ```코드```
            for m in re.finditer(r'\[\[BLOCK (\d+)\]\]|```(\w*)[^\n]*\n(.*?)```', x, re.S):
                if m.group(1) is not None:
                    i = int(m.group(1))
                    if i < len(t['blocks']) and i not in seen: seen.add(i); toks.append(('b', i))
                elif m.group(3).strip(): toks.append(('m', m.group(2) or 'python', m.group(3).rstrip()))
        toks += [('b', i) for i in range(len(t['blocks'])) if i not in seen]
        cur, skip = None, False
        for tk in toks:
            if tk[0] == 'm':                     # ③ 강의 글 속 코드 (예: ImageFolder 폴더 구조)
                demo += 1
                codes.append({'k': f'{n}-c{demo}', 'lang': tk[1] if tk[1] != 'python' or re.search(r'[(=]', tk[2]) else 'text', 'code': tk[2], 'outs': [], 'topic': title, 'from': 'md'})
                cur = None; continue
            b = t['blocks'][tk[1]]
            if b['kind'] in ('code', 'cmd'):
                skip = bool(FIG_CELL.match(b['text']))
                if skip: cur = None; continue
                k = b.get('solved') or ''
                if not k: demo += 1; k = f'{n}-c{demo}'
                cur = {'k': k, 'lang': 'bash' if b['kind'] == 'cmd' else 'python', 'code': SOLVED_HEAD.sub('', b['text'], 1),
                       'outs': [], 'topic': title}
                if b.get('solved') in info:
                    cur.update(q=info[b['solved']]['q'], expl=info[b['solved']]['expl']); used.add(b['solved'])
                elif b.get('qp'):                        # QP 직접 구현: 문제 문장 · 힌트 · 풀이 여부
                    cur.update(q=b.get('q', ''), expl=b.get('expl', ''), qp=b['qp'])
                codes.append(cur)
            elif b['kind'] == 'out' and cur is not None and not skip:
                cur['outs'].append({'text': b['text'], 'run': b.get('run', '')})
    for num, x in info.items():                  # ② 빈칸 정답에만 있는 코드
        if num not in used and x['sol'].strip():
            codes.append({'k': num, 'lang': 'python', 'code': x['sol'], 'outs': [], 'topic': '', 'q': x['q'], 'expl': x['expl'], 'from': 'answer'})
    return codes

# ---------------- 파워포인트 ----------------

A_NS = '{http://schemas.openxmlformats.org/drawingml/2006/main}'

def _slides(path):
    """[(슬라이드 번호, [문단 글자…])] — 문단(<a:p>) 단위로 모은다."""
    import xml.etree.ElementTree as ET
    z = zipfile.ZipFile(path)
    names = sorted((n for n in z.namelist() if re.match(r'ppt/slides/slide\d+\.xml$', n)), key=lambda n: int(re.findall(r'\d+', n)[-1]))
    out = []
    for nm in names:
        root = ET.fromstring(z.read(nm))
        paras = []
        for p in root.iter(A_NS + 'p'):
            t = ''.join(x.text or '' for x in p.iter(A_NS + 't')).strip()
            if t: paras.append(t)
        out.append((int(re.findall(r'\d+', nm)[-1]), paras))
    return out

def _session(paras):
    """슬라이드가 속한 교시(S번호)와 제목. 믿을 순서: ① 바닥글 '컴퓨터 구조 · Day 1 · S3 CPU와 메모리'
    ② 머리 '11:00 · S3 File System' 또는 첫 문단 'S2 Operating System' ③ 섹션 표지의 단독 문단 'S3.' + 다음 문단 제목."""
    for p in paras:
        m = re.search(r'·\s*Day\s*\d+\s*·\s*S(\d)\s+(.*)$', p, re.I)
        if m: return int(m.group(1)), m.group(2).strip(' ·—-')
    for k, p in enumerate(paras[:2]):
        m = re.match(r'^(?:\d{1,2}:\d{2}\s*·\s*)S(\d)\s*·?\s+(.*)$', p) or (k == 0 and re.match(r'^S(\d)\s+(\S.*)$', p))
        if m: return int(m.group(1)), m.group(2).strip(' ·—-')
    for k, p in enumerate(paras[:3]):
        m = re.match(r'^S(\d)\.?$', p)
        if m: return int(m.group(1)), (paras[k + 1] if k + 1 < len(paras) else '')
    return None, ''

def parse_pptx(path):
    lessons, cur, intro = {}, None, []
    for no, paras in _slides(path):
        if not paras: continue
        n, stitle = _session(paras)
        if paras[0] in ('다음 시간',): continue                   # 다음 시간 예고 슬라이드는 건너뛴다
        if n is None:
            if cur is None: intro.append((no, paras)); continue
            n = cur
        if n not in lessons: lessons[n] = {'title': stitle or f'{n}교시', 'slides': []}
        cur = n
        # 바닥글(과목 · Day · S제목)과 머리 글자(S제목)는 본문에서 뺀다
        body = [p for p in paras if not re.search(r'·\s*Day\s*\d+\s*·\s*S\d', p, re.I) and not re.match(r'^(\d{1,2}:\d{2}\s*·\s*)?S\d(\s|\.?$)', p)
                and not re.match(r'^.{0,20}·\s*DAY\s*\d+$', p, re.I)]
        lessons[n]['slides'].append((no, body))
    if 1 not in lessons and intro:                         # S1 표시가 없는 앞 슬라이드(오프닝)를 1교시로
        lessons[1] = {'title': '오프닝', 'slides': intro}
    res = []
    for n in range(1, 9):
        L = lessons.get(n)
        if not L: res.append(None); continue
        topics, goals = [], []
        for no, body in L['slides']:
            if not body: continue
            title, rest = body[0], body[1:]
            if title in ('이 시간의 도착점', '이 섹션의 도착') and rest:
                g = ''
                for x in rest:                                   # 한 문장이 여러 문단으로 나뉜 경우 '…다' 까지 잇는다
                    g = (g + ' ' + x).strip()
                    if re.search(r'다[.]?$', x): break
                goals.append(g)
            h = '<ul>' + ''.join(f'<li>{html.escape(x)}</li>' for x in rest) + '</ul>' if rest else ''
            topics.append({'id': len(topics), 'title': title, 'example': bool(re.match(r'실습\s*\d', title)), 'html': h,
                           'text': _text(' '.join(rest)), 'blocks': [], 'files': [], 'desc': '', 'slide': no})
        res.append({'n': n, 'title': L['title'], 'goals': goals, 'topics': topics, 'fills': []})
    return res

def day_title(path, d=None):
    if path.endswith('.ipynb'):
        nb = json.load(open(path, encoding='utf8'))
        for c in nb.get('cells', [])[:6]:
            if c['cell_type'] != 'markdown': continue
            for line in _src(c).split('\n'):
                m = re.match(r'^#\s+(.*Day\s*\d+.*)$', line.strip())
                if m:
                    t = m.group(1)
                    return t.split('—', 1)[1].strip() if '—' in t else t
        return ''
    dn = str(d) if d else r'\d+'
    for no, paras in _slides(path):
        for k, p in enumerate(paras):
            m = re.match(r'^Day\s*' + dn + r'\s*[—–-]\s*(.+)$', p)
            if m: return m.group(1).strip()
            if k == 0 and re.search(r'·\s*Day\s*' + dn + r'$', p, re.I) and len(paras) > 1 and not re.match(r'^S\d', paras[1]): return paras[1]
        if no > 6: break
    return ''

def parse(path):
    return parse_ipynb(path) if path.endswith('.ipynb') else parse_pptx(path)

if __name__ == '__main__':
    L = parse(sys.argv[1])
    only = int(sys.argv[2]) if len(sys.argv) > 2 else None
    print('Day 제목:', day_title(sys.argv[1]))
    for les in L:
        if not les or (only and les['n'] != only): continue
        print(f"=== {les['n']}교시 · {les['title']}  (토픽 {len(les['topics'])} · 빈칸 {len(les['fills'])})")
        for g in les['goals']: print('  목표:', g)
        for t in les['topics']:
            print(f"  -- [{t['id']}] {t['title']}  ({', '.join(b['kind'] for b in t['blocks'])})")
            if only: print('     ' + t['text'][:400])
        if only:
            for f in les['fills']: print('  ✏️', f['title'], '|', _text(f['w'])[:120])
