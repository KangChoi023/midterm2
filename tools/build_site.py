#!/usr/bin/env python3
"""정리 노트(.src/*.md) + 강의(lecture.html) + 워크시트(worksheet.html) -> 위키 데이터(data/*.js).

    python3 -I tools/build_site.py            # 전 과목
    python3 -I tools/build_site.py c linux    # 일부 과목

경로 기본값은 ~/c_study 기준. 바꾸려면 환경변수 STUDY_ROOT.
노트 원본은 저장소의 notes/ 가 있으면 그것을, 없으면 ~/c_study/summary/.src 를 쓴다.
결과:
    data/index.js   과목·Day·교시 목차, 검색 색인, 용어/함수/연결 사전
    data/<id>.js    과목별 교시 본문(노트 섹션, 강의 토픽, 예제 코드, 문항)
"""
import os, re, sys, json, datetime, html as htmlmod
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wsparse, lecture_parse, nbparse

REPO = os.path.dirname(HERE)
ROOT = os.environ.get('STUDY_ROOT', os.path.expanduser('~/c_study'))
CAMPUS = os.path.join(ROOT, 'AI_CAMPUS')
NOTES = os.path.join(REPO, 'notes') if os.path.isdir(os.path.join(REPO, 'notes')) else os.path.join(ROOT, 'summary', '.src')

# 배운 순서. 경로는 AI_CAMPUS 기준이고 목록이면 앞에서부터 있는 파일을 쓴다.
# lecture: .html(lecture_parse) · .ipynb/.pptx(nbparse).  anim_dir=True 면 애니메이션 파일이 든 폴더를 통째로 복사.
# ws_practice=True: 워크시트가 문항형이 아니라 칸 채우기 실습지(예측표·기록지) → 퀴즈로 옮기지 않는다.
SUBJECTS = [
    dict(id='arch', name='컴퓨터 구조', short='구조', days=3, flow='컴퓨터 부품과 숫자 표현',
         lecture='컴퓨터구조_Day{d}.pptx', ws=['Day{d}/day{d}_worksheet.html'], ws_practice=True, note='ARCH_day{d}.md',
         anim=['Day{d}/index.html', 'anim/day{d}/index.html', 'anim/index.html'], anim_dir=True),   # 맨 위 anim/ = Day 1
    dict(id='os', name='운영체제 활용', short='OS', days=3, flow='파일 시스템 · 프로세스 · 셸',
         lecture='os-day{d}/운영체제_Day{d}.pptx', ws=['os-day{d}/worksheet.html', 'os-day{d}/anim/worksheet.html'], ws_practice=True, note='OS_day{d}.md',
         anim='os-day{d}/anim/index.html', anim_dir=True),
    dict(id='py', name='Python', short='PY', days=4, flow='Colab과 파이썬 기초',
         lecture='python-day{d}/Day{d}_lecture.ipynb', ws='python-day{d}/anim/worksheet.html', note='PY_day{d}.md',
         anim='python-day{d}/anim/index.html', anim_dir=True),
    dict(id='c', name='C 언어', short='C', days=4, flow='C 언어 문법과 메모리',
         lecture='C-day{d}/C_Day{d}_lecture.html', ws='C-day{d}/anim/worksheet.html', note='C_day{d}.md', anim='C-day{d}/anim/index.html'),
    dict(id='linux', name='LINUX', short='LINUX', days=5, flow='리눅스 시스템 프로그래밍',
         lecture='Linux-day{d}/lecture.html', ws='Linux-day{d}/worksheet.html', note='LINUX_day{d}.md', anim='Linux-day{d}/animation.html'),
    dict(id='mcu', name='MCU', short='MCU', days=4, flow='ESP32 마이크로컨트롤러',
         lecture='MCU-day{d}/MCU_Day{d}_lecture.html', ws='MCU-day{d}/worksheet.html', note='MCU_day{d}.md', anim='MCU-day{d}/index.html'),
    dict(id='eio', name='Embedded IO', short='EIO', days=5, flow='라즈베리파이 I/O 제어',
         lecture='EmbeddedIO-day{d}/lecture.html', ws='EmbeddedIO-day{d}/worksheet.html', note='EIO_day{d}.md', anim='EmbeddedIO-day{d}/animation.html'),
    dict(id='nn', name='Neural Network', short='NN', days=5, flow='NumPy로 만드는 신경망',
         lecture='NN-day{d}/NN_Day{d}_lecture.ipynb', ws='NN-day{d}/worksheet.html', note='NN_day{d}.md', anim='NN-day{d}/animation.html'),
    dict(id='vb', name='Vision 기본 모델', short='VB', days=5, flow='PyTorch로 이미지 · 영상 인식',
         lecture='VB-day{d}/VB_Day{d}_lecture.ipynb', ws='VB-day{d}/worksheet.html', note='VB_day{d}.md', anim='VB-day{d}/animation.html'),
    dict(id='ot', name='ONNX · TensorRT', short='OT', days=5, flow='학습한 모델을 내보내 빠르게 실행',
         lecture='OT-day{d}/OT_Day{d}_lecture.ipynb', ws='OT-day{d}/worksheet.html', note='OT_day{d}.md', anim='OT-day{d}/animation.html'),
    dict(id='qp', name='양자화 · 가지치기', short='QP', days=6, flow='모델을 작게 · 빠르게 (INT8 · Pruning)',
         lecture='QP-day{d}/QP_Day{d}_lecture.ipynb', ws=['QP-day{d}/worksheet.html', 'QP-day{d}/review_quiz.html'],
         note='QP_day{d}.md', anim='QP-day{d}/animation.html'),
    dict(id='ye', name='YOLO · SafetyCam Edge', short='YE', days=6, flow='YOLO26 으로 사람 탐지 · SafetyCam Edge 만들기',
         lecture=['YE-day{d}/YE_Day{d}_lecture.ipynb', 'YE-day{d}/YE_Day{d}_guide.html'], ws='YE-day{d}/review_quiz.html', note='YE_day{d}.md', anim='YE-day{d}/animation.html'),
    dict(id='ys', name='시퀀스 특강', short='YS', days=1, flow='RNN → LSTM → Attention → Transformer 로 1초 뒤 위치 예측',
         lecture='YE-seq/YE_Seq_lecture.ipynb', ws='YE-seq/review_quiz.html', note='YS_day{d}.md', anim='YE-seq/animation.html'),
    # 교안(PDF)은 AI_CAMPUS 에 없다 — 노트만 있는 과목이라 경로는 비워 둔 자리 (파일이 없으면 빌드가 건너뛴다)
    dict(id='ms', name='Multisensor', short='MS', days=7, flow='라즈베리파이로 센서 읽기 → 데이터 모으기 → 센서 AI',
         lecture='Multisensor-day{d}/lecture.html', ws='Multisensor-day{d}/worksheet.html', note='MS_day{d}.md', anim='Multisensor-day{d}/animation.html'),
]

def campus_path(pat, d):
    """경로 패턴(또는 후보 목록) → 실제로 있는 첫 파일. 없으면 첫 후보 경로."""
    pats = pat if isinstance(pat, list) else [pat]
    paths = [os.path.join(CAMPUS, x.format(d=d)) for x in pats]
    return next((x for x in paths if os.path.exists(x)), paths[0])

# 노트 소제목 -> 정해진 키 (앞부분 일치)
SECTION_KEYS = [('키워드', 'kw'), ('개요', 'overview'), ('한눈에 보기', 'glance'), ('핵심 용어', 'terms'), ('새로 나온', 'funcs'),
                ('이 교시에서 만드는', 'funcs'), ('예제 코드가 하는 일', 'examples'), ('핵심 내용', 'core'),
                ('기본 사용형태', 'usage'), ('연결', 'links'), ('상세 학습', 'study'), ('연관 문제', 'quiz')]
HEAD_RE = re.compile(r'^\*\*([^*]+?):?\*\*:?(.*)$')

def strip_md(t):
    t = re.sub(r'```[\w+-]*\n?', '', t)
    t = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', t)
    t = re.sub(r'[*`|]', ' ', t)
    t = re.sub(r'^[-\s]*-{3,}.*$', '', t, flags=re.M)
    return re.sub(r'\s+', ' ', t).strip()

def fix_links(md):
    """로컬 폴더 링크(예: [02_shell/](Linux_day1/02_shell/))는 사이트에서 깨지므로 코드 표기로 (그림 ![..](assets/fig/…) 은 그대로).
    코드 블록(```)과 인라인 코드(`…`) 안의 `a[i](x)` 같은 코드는 건드리지 않는다."""
    out = []
    for i, part in enumerate(re.split(r'(```[\s\S]*?```)', md)):
        if i % 2: out.append(part); continue
        segs = re.split(r'(`[^`\n]*`)', part)
        out.append(''.join(seg if j % 2 else re.sub(r'(?<!!)\[([^\]]+)\]\((?!#|https?:)([^)\s]+)\)', r'`\1`', seg)
                           for j, seg in enumerate(segs)))
    return ''.join(out)

def parse_notes(path):
    """Day 노트 하나 -> {title, lessons:{n:{title, sections:[{key,label,inline,md}]}}}"""
    txt = open(path, encoding='utf8').read()
    m = re.search(r'^## Day \d+\s*[—-]\s*(.+)$', txt, re.M)
    day = {'title': m.group(1).strip() if m else '', 'lessons': {}}
    for blk in re.split(r'^### ', txt, flags=re.M)[1:]:
        head, _, body = blk.partition('\n')
        hm = re.match(r'(\d+)교시\s*[·:-]?\s*(.*)', head.strip())
        if not hm: continue
        n = int(hm.group(1)); secs = []; cur = None
        in_code = False
        for line in body.split('\n'):
            if line.startswith('```'): in_code = not in_code
            mm = None if in_code else HEAD_RE.match(line.strip())
            # 상세 학습(공부용 설명)은 안의 굵은 글씨 줄을 소제목으로 보지 않는다 — "**연관 문제**" 에서만 끝난다
            if cur is not None and cur['key'] == 'study' and not (mm and mm.group(1).strip().startswith('연관 문제')):
                cur['md'] += '\n' + line; continue
            key = None
            if mm:
                label = mm.group(1).strip()
                for pre, k in SECTION_KEYS:
                    if label.startswith(pre): key = k; break
                if key is None and not line.startswith('**Q') and (mm.group(2).strip() == '' or mm.group(2).lstrip().startswith(('(', ':'))):
                    key = 'extra'
            if key:
                rest = mm.group(2).strip()
                inline = ''
                if rest.startswith(':'): inline = rest[1:].strip(); rest = ''
                elif key in ('kw', 'overview') and rest: inline = rest.lstrip(': '); rest = ''
                cur = {'key': key, 'label': (label + (' ' + rest if rest else '')).strip(), 'md': inline}
                secs.append(cur)
            elif cur is not None:
                cur['md'] += '\n' + line
            elif line.strip():
                cur = {'key': 'extra', 'label': '', 'md': line}; secs.append(cur)
        secs = [dict(s, md=fix_links(s['md'].strip()), label=fix_links(s['label'])) for s in secs if s['key'] != 'quiz']
        day['lessons'][n] = {'title': hm.group(2).strip(), 'sections': [s for s in secs if s['md'] or s['key'] == 'extra']}
    return day

TERM_RE = re.compile(r'^\s*-\s*\*\*(.+?)\*\*\s*(\([^)]*\))?\s*[:：]\s*(.+)$')

def parse_terms(md):
    out = []
    for line in md.split('\n'):
        m = TERM_RE.match(line)
        if m:
            name = m.group(1).replace('`', '').strip()
            if m.group(2): name += ' ' + m.group(2)
            out.append({'name': name, 'def': m.group(3).strip()})
    return out

# 일정·설정·핀 분류·비교 표 — 노트에는 남기고 함수 색인에서만 뺀다
NON_FUNC_TABLES = {'', 'Day', '설정', '분류', '모드', '구성', '값', '필요'}

def parse_funcs(md):
    out = []
    lines = md.split('\n')
    sep = re.compile(r'^\|[\s:|-]+\|$')
    skip = False
    for k, line in enumerate(lines):
        if not line.startswith('|') or sep.match(line): continue
        cells = [c.strip().replace('\x00', '|') for c in line.replace('\\|', '\x00').strip().strip('|').split('|')]
        if k + 1 < len(lines) and sep.match(lines[k + 1].strip()):              # 표 머리글 행
            skip = cells[0] in NON_FUNC_TABLES; continue
        if skip or len(cells) < 2: continue
        if not re.search(r'[A-Za-z0-9가-힣_]', cells[0]): continue       # "→" 같은 기호만 있는 행은 함수가 아님
        out.append({'name': cells[0].replace('`', '').strip(), 'sig': cells[1] if len(cells) > 2 else '',
                    'use': cells[-1]})
    return out

def parse_kw(md):
    # 백틱 안의 쉼표는 구분자가 아니다
    parts, buf, inq = [], '', False
    for ch in md:
        if ch == '`': inq = not inq; continue
        if ch == ',' and not inq: parts.append(buf); buf = ''; continue
        buf += ch
    parts.append(buf)
    return [p.strip() for p in parts if p.strip()]

def parse_links(md):
    return [{'text': t, 'href': h} for t, h in re.findall(r'\[([^\]]+)\]\((#/[^)]+)\)', md)]

CODE_FILE = re.compile(r'[\w./-]+\.(?:c|h|py|sh|ino|cpp)\b')

def example_rows(sections):
    """노트 '예제 코드가 하는 일' 표 → [(첫 칸, 하는 일)]"""
    out = []
    for s in sections:
        if s['key'] != 'examples': continue
        for line in s['md'].split('\n'):
            if not line.startswith('|') or re.match(r'^\|[\s:|-]+\|$', line.strip()): continue
            cells = [c.strip() for c in line.replace('\\|', '\x00').strip().strip('|').split('|')]
            if len(cells) < 2 or re.match(r'^(예제|파일|프로그램|이름)$', strip_md(cells[0])): continue
            out.append((cells[0].replace('\x00', '|'), cells[-1].replace('\x00', '|')))
    return out

def row_topic(cell, n, topics):
    """표의 첫 칸("1-1 `hello.c`", "`02_nice_race.c`") → 강의 토픽 id  (assets/concepts.js rowTopic 과 같은 규칙)"""
    t = strip_md(cell)
    def by_title(pat):
        for tp in topics:
            if re.search(pat, tp['title']): return tp['id']
        return None
    m = re.search(r'(\d+)-(\d+)', t)
    if m:
        r = by_title(r'예제\s*' + m.group(1) + '-' + m.group(2) + r'(?!\d)')
        if r is not None: return r
    for f in CODE_FILE.findall(t):
        base = f.split('/')[-1]
        for tp in topics:
            if base in tp.get('files', []): return tp['id']
        k = re.match(r'^0?(\d+)_', base)
        if k:
            r = by_title(r'예제\s*(' + str(n) + '-' + k.group(1) + '|0?' + k.group(1) + r')(?!\d)')
            if r is not None: return r
    # 노트북 교안(NN · VB)은 예제 번호 · 파일명이 없다 → 첫 칸이 코드가 있는 토픽의 제목(앞부분)이면 그 토픽
    tt = re.sub(r'\s+', ' ', t).strip()
    if len(tt) >= 4:
        for tp in topics:
            if re.sub(r'\s+', ' ', tp['title']).startswith(tt) and any(b['kind'] in ('code', 'cmd') for b in tp['blocks']): return tp['id']
    return None

def attach_figs(topics, n, intro):
    """예제마다 붙일 배선·보드 그림: ① 자기 그림 ② 같은 교시에서 가장 가까운 앞 토픽의 그림 ③ 이 교시가 포함된 Day 공통 그림
    결과는 topic['figRefs'] = [{'t': 'self'} | {'t': 'topic', 'id': n} | {'t': 'intro', 'k': n}]"""
    for i, tp in enumerate(topics):
        if not any(b['kind'] in ('code', 'cmd') for b in tp['blocks']): continue
        if '<figure>' in tp['html']: tp['figRefs'] = [{'t': 'self'}]; continue
        prev = next((p for p in reversed(topics[:i]) if '<figure>' in p['html']), None)
        if prev: tp['figRefs'] = [{'t': 'topic', 'id': prev['id']}]; continue
        ks = [k for k, f in enumerate(intro) if n in f['lessons']]
        if ks: tp['figRefs'] = [{'t': 'intro', 'k': k} for k in ks]

# ---- 앞에서 만든 것: 노트북 코드가 같은 Day 의 앞 코드에서 만든 이름을 가져다 쓰면 그 위치 ----
import ast as _ast, builtins as _bi
DEP_SKIP = set(dir(_bi)) | {'np', 'torch', 'plt', 'nn', 'F', 'cv2', 'ort', 'onnx', 'trt', 'pd', 'time', 'math', 'os', 'json',
                            'copy', 'random', 'display', 'IPython', 'importlib', 'mynn', 'my_quant', 'mtq', 'mto', 'tp', 'self'}

def _dep_parse(src):
    src = '\n'.join('' if re.match(r'\s*[%!]', l) else l for l in src.lstrip(' ').split('\n'))   # 셀 매직 · 셸 명령 줄은 빼고
    try: return _ast.parse(src), src.split('\n')
    except SyntaxError: return None, None

USERDEF = set()          # 노트북에서 def · class 로 만든 이름 (과목 순서대로 쌓인다 — VB 함수를 OT 에서 다시 써도 직접 만듦)

LIB_OF = {'np': 'NumPy', 'numpy': 'NumPy', 'ndarray': 'NumPy', 'rng': 'NumPy', 'torch': 'PyTorch', 'F': 'PyTorch', 'nn': 'PyTorch',
          'Tensor': 'PyTorch', 'Module': 'PyTorch', 'Optimizer': 'PyTorch', 'Parameter': 'PyTorch', 'optim': 'PyTorch', 'prune': 'PyTorch',
          'DataLoader': 'PyTorch', 'CosineAnnealingLR': 'PyTorch', 'OneCycleLR': 'PyTorch', 'register_buffer': 'PyTorch',
          'torchvision': 'torchvision', 'transforms': 'torchvision', 'datasets': 'torchvision', 'models': 'torchvision', 'detection': 'torchvision',
          'cv2': 'OpenCV', 'VideoCapture': 'OpenCV', 'VideoWriter': 'OpenCV', 'ort': 'ONNX Runtime', 'onnxruntime': 'ONNX Runtime', 'sess': 'ONNX Runtime',
          'onnx': 'ONNX', 'numpy_helper': 'ONNX', 'onnxslim': 'onnxslim', 'trt': 'TensorRT', 'tensorrt': 'TensorRT', 'builder': 'TensorRT',
          'config': 'TensorRT', 'parser': 'TensorRT', 'engine': 'TensorRT', 'context': 'TensorRT', 'pd': 'pandas', 'DataFrame': 'pandas',
          'plt': 'matplotlib', 'ax': 'matplotlib', 'mtq': 'ModelOpt', 'mto': 'ModelOpt', 'TensorQuantizer': 'ModelOpt', 'tp': 'torch-pruning',
          'polygraphy': 'Polygraphy', 'YOLO': 'ultralytics', 'model': 'ultralytics', 'yolo': 'ultralytics',
          'time': '파이썬 표준', 'os': '파이썬 표준', 'json': '파이썬 표준', 're': '파이썬 표준', 'copy': '파이썬 표준', 'math': '파이썬 표준',
          'random': '파이썬 표준', 'collections': '파이썬 표준', 'itertools': '파이썬 표준', 'shutil': '파이썬 표준', 'io': '파이썬 표준',
          'gzip': '파이썬 표준', 'zipfile': '파이썬 표준', 'csv': '파이썬 표준', 'importlib': '파이썬 표준', 'inspect': '파이썬 표준',
          'Counter': '파이썬 표준', 'setattr': '파이썬 표준', 'pickle': '파이썬 표준'}
ORT_QUANT = {'quantize_dynamic', 'quantize_static', 'quant_pre_process', 'QuantType', 'QuantFormat', 'CalibrationDataReader',
             'CalibrationMethod', 'get_providers', 'get_available_providers', 'CUDAExecutionProvider', 'end_profiling', 'optimized_model_filepath',
             'modify_model_output_intermediate_tensors', 'collect_activations', 'extra_options', 'nodes_to_quantize', 'nodes_to_exclude'}

ORIGIN_FIX = {'A @ B': 'NumPy', 'Weights.transforms': 'torchvision', 'Model.SerializeToString': 'ONNX', 'deserialize_cuda_engine': 'TensorRT',
              'create_engine_inspector': 'TensorRT', 'get_engine_information': 'TensorRT', 'get_tensor_mode': 'TensorRT', 'idxmax': 'pandas',
              'on_epoch': '직접 만듦', 'Counter': '파이썬 표준', 'kthvalue': 'PyTorch', 'topk': 'PyTorch', 'scatter_': 'PyTorch', 'argsort': 'PyTorch',
              'named_buffers': 'PyTorch', 'register_forward_hook': 'PyTorch', 'register_buffer': 'PyTorch', 'drop_duplicates': 'pandas',
              'DataLoader': 'PyTorch', 'OneCycleLR': 'PyTorch', 'CosineAnnealingLR': 'PyTorch', 'YOLO': 'ultralytics'}
LIB_NAME = {'torch_pruning': 'torch-pruning', 'onnxruntime': 'ONNX Runtime', 'torch': 'PyTorch', 'numpy': 'NumPy', 'cv2': 'OpenCV'}

def func_origin(sid, name, detail=None):
    """'직접 만듦' · '라이브러리 이름' · '' (모름 — 틀리게 붙이느니 비운다). 노트북 과목만."""
    if detail and detail.get('origin'): return detail['origin']       # api_detail 에서 직접 지정 (판정이 틀렸을 때)
    if sid not in ('nn', 'vb', 'ot', 'qp', 'ye', 'ys'): return ''
    n = re.sub(r'[`*]', '', name).strip()
    base = re.split(r'[(\s]', n)[0].rstrip('.')
    first, last = base.split('.')[0], base.split('.')[-1]
    hdr = (detail or {}).get('hdr', '')
    if base in ORIGIN_FIX: return ORIGIN_FIX[base]
    if re.search(r'환경 셀 제공|데이터 셀|도우미', ' '.join((detail or {}).get('desc', [])[:1] + [hdr])): return '직접 만듦'
    if first in ('mynn', 'my_quant') or re.search(r'직접|교안에서 정의|만든 함수|에서 정의|환경 셀|제공|과제|실습', hdr): return '직접 만듦'
    if base in USERDEF or (first == base and last in USERDEF): return '직접 만듦'
    if '.' in base and base.split('.', 1)[1] in USERDEF and first not in LIB_OF: return '직접 만듦'
    if first in LIB_OF: return LIB_OF[first]
    if base in ORT_QUANT: return 'ONNX Runtime'
    if '.' not in base and base not in DEP_SKIP: return '직접 만듦'     # 모듈 이름 없이 부르는 함수 = 노트북에서 만든 것 (라이브러리 것은 위에서 걸러짐)
    m = re.search(r'import (\w+)|from (\w+)', hdr)
    if m: w = m.group(1) or m.group(2); return LIB_OF.get(w) or LIB_NAME.get(w, w)
    return ''

def attach_deps(D):
    """D['lessons'][*]['codes'][*]['deps'] = [[이름, 교시, 코드 번호(j), 만든 줄], …] — 같은 Day 안에서만 (다른 Day · 과목의 같은 이름과 섞이지 않게)"""
    defs, n_dep = {}, 0
    for L in D['lessons']:
        for j, c in enumerate(L.get('codes') or []):
            if c.get('lang') != 'python': continue
            tree, lines = _dep_parse(c['code'])
            if tree is None: continue
            local = set()
            for nd in _ast.walk(tree):
                if isinstance(nd, _ast.Name) and isinstance(nd.ctx, (_ast.Store, _ast.Del)): local.add(nd.id)
                elif isinstance(nd, (_ast.FunctionDef, _ast.ClassDef, _ast.AsyncFunctionDef)): local.add(nd.name)
                elif isinstance(nd, (_ast.Import, _ast.ImportFrom)): local |= {(a.asname or a.name).split('.')[0] for a in nd.names}
                elif isinstance(nd, _ast.arg): local.add(nd.arg)
            used = []
            for nd in _ast.walk(tree):
                if isinstance(nd, _ast.Name) and isinstance(nd.ctx, _ast.Load) and nd.id in defs and nd.id not in local and nd.id not in DEP_SKIP and nd.id not in used:
                    used.append(nd.id)
            if used: c['deps'] = [[u] + defs[u] for u in used[:10]]; n_dep += 1
            for nd in tree.body:                       # 이 코드가 맨 바깥에서 만든 이름 → 뒤 코드가 가져다 쓸 수 있다
                names = []
                if isinstance(nd, (_ast.FunctionDef, _ast.ClassDef, _ast.AsyncFunctionDef)):
                    names = [nd.name]; USERDEF.add(nd.name)
                    if isinstance(nd, _ast.ClassDef): USERDEF.update(f'{nd.name}.{m.name}' for m in nd.body if isinstance(m, _ast.FunctionDef))
                elif isinstance(nd, (_ast.Assign, _ast.AnnAssign, _ast.AugAssign)):
                    for t in (nd.targets if isinstance(nd, _ast.Assign) else [nd.target]):
                        names += [x.id for x in _ast.walk(t) if isinstance(x, _ast.Name)]
                elif isinstance(nd, (_ast.Import, _ast.ImportFrom)): continue
                for nm in names:
                    if not isinstance(nd, _ast.AugAssign) or nm not in defs:
                        defs[nm] = [L['n'], j, lines[nd.lineno - 1].strip()[:90]]
    return n_dep

def code_index(sid, d, n, topics, sections, with_text=False):
    """오른쪽 💻 코드 목차용: 코드·명령이 있는 토픽마다 [과목, day, 교시, 토픽 id, 파일명, 하는 일, 강의 번호, 제목, 그림, 가이드 (, 코드)]
    with_text: 코드 블록 화면(.ipynb) 교시는 검색 색인에 토픽 코드가 없어(K 블록만) 코드 탭 본문 검색용으로 코드를 붙인다"""
    rows = {}
    for cell, what in example_rows(sections):
        tid = row_topic(cell, n, topics)
        if tid is not None and tid not in rows: rows[tid] = (cell, what)
    out = []
    for tp in topics:
        if not any(b['kind'] in ('code', 'cmd') for b in tp['blocks']): continue
        row = rows.get(tp['id'])
        files = tp.get('files') or ([CODE_FILE.findall(strip_md(row[0]))[0].split('/')[-1]] if row and CODE_FILE.findall(strip_md(row[0])) else [])
        num = (re.match(r'^(\d+-\d+)\.', tp['title']) or re.search(r'예제\s*(\d+-\d+)', tp['title']))
        bare = re.sub(r'^예제\s*[\d-]+\s*[·—-]\s*', '', re.sub(r'^\d+-\d+\.\s*', '', tp['title'])).strip()
        what = strip_md(row[1]) if row else (tp.get('desc') or bare)
        out.append([sid, d, n, tp['id'], ' · '.join(files[:1]) + (f' 외 {len(files) - 1}' if len(files) > 1 else ''), what[:120], num.group(1) if num else '', bare, 1 if tp.get('figRefs') else 0, len(tp.get('guide', []))]
                   + (['\n'.join(b['text'] for b in tp['blocks'] if b['kind'] in ('code', 'cmd'))] if with_text else []))
    return out

def review_quiz(sid, d, n):
    """summary/.src/review_quiz.json (tools/reviewquiz.py 가 만듦) 에서 이 교시 문항 → quiz 형식"""
    out = []
    for q in REVIEW.get(sid, {}).get(str(d), []):
        if q.get('n') != n or q.get('a') is None: continue
        w = re.sub(r'^\s*(정답입니다\.|정답:\s*[①②③④⑤]?[^—]*—)\s*', '', q.get('w', ''))
        w = re.sub(r'\s*\[복습:[^\]]*\]\s*$', '', w).strip()
        item = {'ty': 'mc', 'p': htmlmod.escape(q['p']), 'o': q['o'], 'a': q['a'], 'w': htmlmod.escape(w), 'src': {'wiki': 'review-wiki', 'final': 'review-final'}.get(q.get('by'), 'review')}
        if q.get('c'): item['c'] = q['c']
        out.append(item)
    return out


# ---------------- 강사님 Google Form 퀴즈 (AI_CAMPUS/*/*_GoogleForm.gs) ----------------
# 스크립트 안의 QUESTIONS 배열 = 문제 · 보기 · 공식 정답 · 해설 · anim("D2-3" = Day 2 · 3교시).
# 복습 퀴즈(Day N 복습)와 최종 필기 퀴즈(30문항)를 그 교시의 "연관 문제" 에 붙인다. 교시 표시가 없는 파일(Python)은 건너뛴다.
GS_SUBJ = [(r'^Neural Network', 'nn'), (r'^Vision 기본 모델', 'vb'), (r'^ONNX', 'ot'), (r'^양자화|^Quantization', 'qp'), (r'^YOLO|^SafetyCam', 'ye')]
GS_STAT = []
# 해설의 anim("D2-7")은 애니메이션 장면 번호 — VB · OT 는 장면 = 교시지만, NN 은 장면이 교시와 어긋나는 Day 가 있다
# (NN Day 2 는 장면 9개). 장면 제목과 교시 제목을 맞춰 본 표: {(과목, Day): {장면: 교시}} — 없는 장면은 그대로
ANIM_LESSON = {('nn', 2): {7: 6, 8: 7, 9: 8},          # D2-7 손실 함수 → 6교시 출력층 · 손실, D2-8 선형 회귀 → 7, D2-9 로지스틱 → 8
               ('nn', 5): {3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}}   # D5-3 다채널 → 2교시 합성곱, D5-4 im2col → 3, … D5-8 비용 계산기 → 7

def load_gs_quizzes():
    import glob
    got = {}
    for path in sorted(glob.glob(os.path.join(CAMPUS, '*', '*GoogleForm.gs'))):
        src = open(path, encoding='utf8').read()
        head = re.search(r'^\s*\*\s*(.+?)\s*—', src, re.M)
        title = head.group(1).strip() if head else ''
        sid = next((s for pat, s in GS_SUBJ if re.search(pat, title)), None)
        m = re.search(r'var\s+QUESTIONS\s*=\s*(\[.*?\]);', src, re.S)
        if not sid or not m: continue
        body = re.sub(r'(?m)^\s*//.*$', '', m.group(1))                 # 줄 주석 (// ── D4-1 … ──)
        body = re.sub(r'(?<=[{,])(\s*)(title|options|answer|why|anim|code)\s*:', r'\1"\2":', body)
        body = re.sub(r',(\s*[\]}])', r'\1', body)                   # 끝 쉼표
        try: qs = json.loads(body)
        except Exception as e: print(f'  ! 구글 폼 퀴즈를 못 읽음: {os.path.relpath(path, CAMPUS)} — {e}'); continue
        final = '최종' in title
        n_ok = 0
        for q in qs:
            a = re.match(r'D(\d+)-(\d+)', q.get('anim') or '')
            if not a or not isinstance(q.get('answer'), int): continue
            d, n = int(a.group(1)), int(a.group(2))
            n = ANIM_LESSON.get((sid, d), {}).get(n, n)
            got.setdefault(sid, {}).setdefault(str(d), []).append(
                {'n': n, 'p': q['title'], 'c': q.get('code'), 'o': q['options'], 'a': q['answer'], 'w': q.get('why', ''),
                 'by': 'final' if final else 'gs'})
            n_ok += 1
        GS_STAT.append(f'{sid} {os.path.basename(path).replace("_GoogleForm.gs", "")} {n_ok}/{len(qs)}')
    return got

def merge_review(review, gs):
    """공식 정답이 있는 구글 폼 문항을 넣고, 같은 문제를 직접 푼 예전 풀이(by=wiki)는 뺀다"""
    norm = lambda s: re.sub(r'\W+', '', s or '')
    for sid, days in gs.items():
        for d, qs in days.items():
            have = review.setdefault(sid, {}).setdefault(d, [])
            official = {norm(q['p']) for q in qs}
            have[:] = [q for q in have if not (q.get('by') == 'wiki' and norm(q.get('p')) in official)]
            have.extend(qs)
    return review


def load_json(name):
    """name.json 과 name.*.json (Day 별로 나눠 쓴 파일) 을 모두 합친다. 키가 겹치면 뒤 파일이 이김."""
    import glob
    base = os.path.join(NOTES, name)
    out = {}
    for p in [base] + sorted(glob.glob(base[:-5] + '.*.json')):
        if not os.path.exists(p): continue
        try: out.update({k: v for k, v in json.load(open(p, encoding='utf8')).items() if k != '_설명'})   # _exit 같은 이름은 살린다
        except Exception as e: print('  !', os.path.basename(p), e)
    return out

API = {}      # api_detail.json  (main 에서 읽음)
API_BY = {}   # 과목 id → 그 과목 파일(api_detail.<id>*.json)만 합친 것 — 이름이 같은 다른 과목 상세보다 먼저 본다
REVIEW = {}   # review_quiz.json (복습 퀴즈, main 에서 읽음)
GUIDE = {}    # code_guide.json
UNSUPPORTED_WS = []   # 아직 읽는 법이 없는 워크시트 형식

def api_detail(name, sid=None):
    """함수 표 이름 → 상세. 이름 전체 → 첫 낱말(sudo 건너뜀) → 괄호 앞 식별자 순서로 찾는다.
    자기 과목 파일을 먼저 보고, 없으면 다른 과목 것 (C free ≠ Linux free -h)."""
    n = name.replace('`', '').strip()
    words = [w for w in n.split() if w != 'sudo']
    m = re.match(r'^([A-Za-z_][\w.]*)\s*\(', n)
    keys = [n] + words[:1] + ([m.group(1)] if m else [])
    for D in (API_BY.get(sid, {}), API):
        for k in keys:
            if k in D: return D[k]
    return None

EX_SKIP = re.compile(r'^\s*(#(?:\s|!|$)|//|/\*|\*|>>>?\s*$|"""|\'\'\')')
EX_DEF = re.compile(r'^\s*(def|class|void|int|char|long|float|double|static|unsigned|bool|size_t|ssize_t|pid_t|esp_err_t)\s+\**\s*[A-Za-z_][\w.]*\s*\([^)]*\)\s*[{:;]?\s*$|^\s*class\s+\w+\s*(\([^)]*\))?\s*:\s*$')
EX_NOISE = re.compile(r'\b(perror|fprintf|printf|print|puts|Serial\.print\w*)\s*\(\s*f?["\']')

def ex_code(t):
    """줄 끝 주석을 뺀 코드 부분 — 주석 속 낱말로 고르지 않게"""
    return re.split(r'\s+(?:#|//)\s', t, maxsplit=1)[0]

def ex_keys(name):
    """함수 표 이름 → 코드에서 찾을 낱말 후보 (긴 것 먼저). 'np.dot()' → ['np.dot', 'dot'], 'sudo apt install …' → ['apt']"""
    n = name.replace('`', '').strip()
    m = re.match(r'^(?:sudo\s+)?([A-Za-z_][\w.-]*)', n)
    if not m: return []
    w = m.group(1).rstrip('.-')
    keys = [w] + ([w.split('.')[-1]] if '.' in w else [])
    return [k for k in keys if len(k) >= 2]

def attach_examples(sid, S, rows):
    """과목 교안의 코드 줄에서 함수마다 '실제로 쓰인 한 줄'을 골라 f['ex'] 와 색인 행에 붙인다.
    같은 Day · 가까운 교시 → 호출 모양 → 짧은 줄 순. api_detail 의 "ex" 로 직접 지정("" 이면 끔)."""
    lines = []          # (day, 교시, 토픽 id, 토픽 제목, 줄, 블록 종류)
    for D in S['days']:
        for L in D['lessons']:
            for tp in L['topics']:
                for b in tp['blocks']:
                    if b['kind'] not in ('code', 'cmd'): continue
                    for ln in b['text'].split('\n'):
                        t = ln.strip()
                        if 4 <= len(t) <= 110 and not EX_SKIP.match(t) and '___' not in t:     # 빈칸 문제 줄은 뺀다
                            lines.append((D['n'], L['n'], tp['id'], tp['title'], t, b['kind']))
    hit = 0
    for d, n, f, row in rows:
        det = f.get('detail') or {}
        want = det.get('ex')
        if want == '': continue
        best, mk = None, ''
        if want:
            c = [x for x in lines if want in x[4]]
            best = min(c, key=lambda x: (abs(x[0] - d) * 100 + abs(x[1] - n), len(x[4])), default=None)
            if not best: print(f'  ! 예제 줄 못 찾음: {sid} {f["name"]} — ex={want!r}')
        for k in ([] if want else ex_keys(f['name'])):
            word = re.compile(r'(?<![\w-])' + re.escape(k) + r'(?![\w-])')
            call = re.compile(r'(?<![\w-])' + re.escape(k) + r'\s*\(')
            c = [x for x in lines if word.search(ex_code(x[4]))]
            if not c: continue
            def rank(x):
                t = ex_code(x[4])
                used = (call.search(t) or (x[5] == 'cmd' and re.match(r'^(\$\s*)?(sudo\s+)?' + re.escape(k) + r'\b', t))) and not EX_DEF.match(t)
                noise = any(m.group(1) != k for m in EX_NOISE.finditer(t))    # 다른 출력 함수의 "문자열" 안에 이름만 나온 줄
                return (0 if used else 1, 1 if noise else 0, abs(x[0] - d) * 100 + abs(x[1] - n), len(t))
            best, mk = min(c, key=rank), k; break
        if not best: continue
        # 강조할 낱말 — 코드 패널(codeHl)처럼 앞뒤가 영문·숫자·_ 가 아닌 자리에 있어야 강조된다 (my_strcmp 속 strcmp 는 안 됨)
        alone = lambda w: re.search(r'(?<![A-Za-z0-9_])' + re.escape(w) + r'(?![A-Za-z0-9_])', best[4])
        mk = mk or next((w for w in reversed(ex_keys(f['name'])) if alone(w)), '')   # np.sum → sum (코드 색칠이 np · . · sum 으로 나눈다)
        if re.fullmatch(r'[A-Za-z_][\w.]*\.\w+', mk): mk = mk.split('.')[-1]
        if not mk:      # '%02X' · '조건' 처럼 이름으로 못 찾으면 그 줄의 가장 긴 낱말로 (코드 패널이 이 줄로 이동하는 데 쓴다)
            code = ex_code(best[4])
            ws = re.findall(r'(?<![A-Za-z0-9_])[A-Za-z_]\w+', code) or code.split()
            mk = max(ws, key=len) if ws else ''
        ex = [best[0], best[1], best[2], best[4], best[3], mk]     # day, 교시, 토픽 id, 줄, 토픽 제목, 강조할 낱말
        f['ex'] = ex; row.append(ex); hit += 1
    return hit, len(rows)

EX_STAT = []

GUIDE_MISS = {}   # 키 → 못 찾은 단계 (어느 토픽에서도 못 찾았을 때만 경고)
GUIDE_HIT = set()

# ---- 함수 · 명령의 종류 (말풍선 오른쪽 위 표시) ----
# 이름 모양으로 판별한다. 틀린 것은 api_detail 의 "kind" 로 고친다 (예: {"Tensor.zero_grad()": {"kind": "메서드", …}}).
PY_SUBJ = {'nn', 'vb', 'ot', 'qp', 'ye', 'ys', 'ms', 'py'}
C_SUBJ = {'c', 'mcu'}
PY_MODULES = {'np', 'numpy', 'torch', 'F', 'nn', 'cv2', 'os', 'ort', 'onnx', 'onnxruntime', 'plt', 'pd', 'tp', 'mtq', 'mto',
              'trt', 'time', 'json', 're', 'math', 'random', 'sys', 'copy', 'torchvision', 'collections', 'csv', 'pathlib',
              'itertools', 'shutil', 'glob', 'gzip', 'io', 'pickle', 'base64', 'hashlib', 'subprocess', 'warnings',
              'inspect', 'importlib', 'datetime', 'onnxslim', 'polygraphy', 'prune', 'numpy_helper', 'transforms',
              'datasets', 'models', 'optim', 'utils', 'cuda', 'linalg', 'IPython', 'ultralytics', 'modelopt', 'scipy',
              'my_quant', 'mynn', 'zipfile', 'tensorrt', 'lr_scheduler'}
PY_SYNTAX = {'lambda', 'f-string', 'with', 'yield', 'try', 'except', 'class', 'def', 'import', 'for', 'while', 'if',
             'list comprehension', 'dict comprehension', 'assert', 'global', 'del', 'return'}
C_KEYWORDS = ('switch', 'do-while', 'static', 'sizeof', 'const', 'typedef', 'volatile', 'struct', 'enum', 'union', 'if',
              'for', 'while', 'break', 'continue', 'return', 'goto', 'extern', 'register', 'unsigned', 'signed', 'void',
              'inline', 'case', 'default', 'else')
SHELL_HEAD = {'gcc', 'g++', 'nm', 'make', 'touch', 'objdump', 'wc', 'echo', 'arduino-cli', 'cc', 'ldd', 'file', 'ar',
              'strip', 'size', 'readelf', 'gdb', 'valgrind', 'time', 'cat', 'ls', 'xxd', 'hexdump', 'od', 'man'}
KIND_FIX = {'Tensor.zero_grad': '메서드', 'duel_df': '변수', 'CUDAExecutionProvider': '실행기 이름', 'A @ B': '연산자'}

def func_kind(sid, name, detail=None):
    if detail and detail.get('kind'): return detail['kind']
    n = re.sub(r'[`*]', '', name).strip()
    n = re.sub(r'^\((구|\d+\.x)\)\s*', '', n)                             # (구) ledcSetup · (2.x) timerBegin(…) → 이름만
    base = n.split('(')[0].strip()
    if base in KIND_FIX or n in KIND_FIX: return KIND_FIX.get(base) or KIND_FIX[n]
    if re.match(r'^[가-힣]', n) or not re.search(r'[A-Za-z]', n):
        if re.search(r'법칙|=', n): return '공식'
        if '→' in n: return '메뉴'
        if not re.search(r'[A-Za-z가-힣]', n): return '연산자'
        return '문법' if sid in ('c', 'linux') else '개념'
    if sid in PY_SUBJ:
        if n[:1] in '%!': return '매직 명령'
        if n in PY_SYNTAX: return '문법'
        if ' ' in base and '(' not in n: return '명령'                     # polygraphy run · polygraphy inspect model
        last = base.split('.')[-1]
        pre = base.rsplit('.', 1)[0] if '.' in base else ''
        first = base.split('.')[0]
        is_mod = first in PY_MODULES
        if '(' in n:
            if pre and not is_mod: return '메서드'                           # Tensor.mean() · Model.SerializeToString()
            if last[:1].isupper(): return '클래스'                           # nn.Conv2d() · TRTInfer()
            return '함수'
        if re.fullmatch(r'[A-Z][A-Z0-9]*_[A-Z0-9_]+', last): return '상수'   # INT8_DEFAULT_CFG
        if pre and not is_mod:
            return '상수' if pre.split('.')[-1][:1].isupper() and last[:1].isupper() else '속성'   # QuantType.QInt8 · Tensor.grad · ndarray.T
        if last[:1].isupper(): return '클래스'                               # MulLayer · nn.Module · SGD
        if pre: return '함수'                                               # csv.writer
        return '인자 · 옵션'
    if sid in C_SUBJ:
        if n.startswith('%'): return '서식 지정자'
        if n.startswith('#'): return '전처리 지시자'
        if 'Ctrl+' in n: return '단축키'
        if '→' in n: return '메뉴'
        head = n.split()[0]
        if head in SHELL_HEAD or n.startswith('-') or re.search(r'\s-{1,2}[A-Za-z]', n): return '명령'
        if re.match(r'^\((unsigned|signed|const|char|int|long|short|float|double|void|uint\w*|int\w*)\b[^)]*\)', n): return '형 변환'
        if n.startswith('(') or re.search(r'<<|>>', n): return '비트 연산'
        if any(n == k or n.startswith(k + ' ') for k in C_KEYWORDS): return '문법'
        if re.fullmatch(r'[A-Z][A-Z0-9_]+(\s*/\s*[A-Z0-9_]+)*', n): return '상수 · 매크로'
        if re.match(r'^[A-Za-z_][\w:]*\s+[A-Za-z_]\w*\s*=', n): return '선언'   # portMUX_TYPE mux = …
        return '함수'
    # linux · os · eio — 셸 명령이 중심, C 함수 호출 모양이면 함수
    if re.match(r'^[A-Za-z_]\w*\s*\(', n) and not n.startswith('sudo'): return '함수'
    if re.match(r'^(\d?>|<)', n): return '리다이렉션'
    if re.fullmatch(r'[A-Z][A-Z0-9_]+', n): return '상수'
    return '명령'

def attach_guides(sid, d, topics, n=0):
    """code_guide.json 의 단계(at/to 글자)를 실제 코드 블록의 줄 범위로 바꿔 topic['guide'] 에.
    같은 파일명이 본문에만 언급된 토픽도 있으므로, 그 파일의 코드 블록이 실제로 있는 토픽에만 붙인다."""
    for tp in topics:
        for f in tp.get('files', []):
            key = f'{sid}/{d}/{n}/{f}' if f'{sid}/{d}/{n}/{f}' in GUIDE else f'{sid}/{d}/{f}'   # 같은 Day 에 같은 파일명이 있으면 교시 번호로 구분
            steps = GUIDE.get(key)
            if not steps: continue
            if not any(b['kind'] == 'code' and b.get('file') == f for b in tp['blocks']): continue
            miss = []
            out, pos = [], {}
            for st in steps:
                hit = None
                order = [i for i, b in enumerate(tp['blocks']) if b['kind'] == 'code' and b.get('file') == f] + \
                        [i for i, b in enumerate(tp['blocks']) if b['kind'] == 'code' and b.get('file') != f]
                for bi in order:
                    lines = tp['blocks'][bi]['text'].split('\n')
                    start = pos.get(bi, 0)
                    a = next((i for i in range(start, len(lines)) if st['at'] in lines[i]), None)
                    if a is None: continue
                    z = a
                    if st.get('to'):
                        z = next((i for i in range(a, len(lines)) if st['to'] in lines[i]), None)
                        if z is None: continue
                    hit = (bi, a, z); break
                if not hit:
                    miss.append(f'{st["t"]} (at={st["at"]!r})'); continue
                bi, a, z = hit; pos[bi] = z + 1
                out.append({'b': bi, 'from': a, 'to': z, 't': st['t'], 'd': st.get('d', '')})
            if out: tp['guide'] = out; GUIDE_HIT.add(key)
            if miss: GUIDE_MISS.setdefault(key, miss)

CODE_MARK = re.compile(r'^<<CODE\s+([\w-]+(?: \d+)?)\s*(?:\|\s*(.*?))?\s*>>\s*$', re.M)
CODE_WARN = []

def code_title(c):
    """제목이 없을 때: 빈칸 문제 문장 → 코드 첫 줄 주석 → 토픽 제목"""
    q = (c.get('q') or '').strip()
    if q: return q[:60] + ('…' if len(q) > 60 else '')
    m = re.match(r'\s*#\s*(?!@)(.+)', c['code'])
    return (m.group(1).strip()[:60] if m else '') or (c.get('topic') or '강의 코드')

def attach_codes(sid, d, n, codes, sections):
    """상세 학습의 <<CODE 키 | 제목>> → 교안 코드 블록에 제목 · 코드 읽기 가이드(줄 범위)를 붙인다.
    상세 학습에 마커가 하나도 없으면 [] (예전 화면: 강의 원문 · 빈칸 섹션)."""
    study = next((s['md'] for s in sections if s['key'] == 'study'), '')
    marks = CODE_MARK.findall(study)
    if not marks: return []
    keys = {c['k'] for c in codes}
    titles = {}
    for k, title in marks:
        if k not in keys: CODE_WARN.append(f'{sid} D{d}·{n}교시 <<CODE {k}>> — 교안에 없는 키 (있는 키: {", ".join(sorted(keys))})')
        titles[k] = title.strip()
    out = []
    for c in codes:
        c = dict(c, t=titles.get(c['k']) or code_title(c), ref=c['k'] in titles)
        key = f'{sid}/{d}/{c["k"]}'
        steps = GUIDE.get(key)
        if steps:
            lines, pos, g, miss = c['code'].split('\n'), 0, [], []
            for st in steps:
                a = next((i for i in range(pos, len(lines)) if st['at'] in lines[i]), None)
                z = a if a is None or not st.get('to') else next((i for i in range(a, len(lines)) if st['to'] in lines[i]), None)
                if a is None or z is None: miss.append(f'{st["t"]} (at={st["at"]!r})'); continue
                g.append({'from': a, 'to': z, 't': st['t'], 'd': st.get('d', '')}); pos = z + 1
            if g: c['guide'] = g
            GUIDE_HIT.add(key)
            if miss: GUIDE_MISS.setdefault(key, miss)
        out.append(c)
    return out

def build_subject(cfg, index):
    sid = cfg['id']; S = {'id': sid, 'name': cfg['name'], 'days': []}
    meta = {'id': sid, 'name': cfg['name'], 'short': cfg['short'], 'flow': cfg.get('flow', ''), 'days': []}
    fn_rows = []        # (day, 교시, 함수, 색인 행) — 과목을 다 읽은 뒤 교안 예제 줄을 붙인다
    for d in range(1, cfg['days'] + 1):
        lp = campus_path(cfg['lecture'], d)
        wp = campus_path(cfg['ws'], d)
        np_ = os.path.join(NOTES, cfg['note'].format(d=d))
        html_lec = lp.endswith('.html')
        lp_ok = os.path.exists(lp)
        lec = (lecture_parse.parse(lp) if html_lec else nbparse.parse(lp)) if lp_ok else [None] * 8
        ws = []
        if os.path.exists(wp) and not cfg.get('ws_practice'):
            if wsparse.supported(wp):
                try: ws = wsparse.load(wp)
                except Exception as e: print('  ! worksheet', wp, e)
            else: UNSUPPORTED_WS.append(os.path.relpath(wp, CAMPUS))
        notes = parse_notes(np_) if os.path.exists(np_) else {'title': '', 'lessons': {}}
        dtitle = notes['title'] or ((lecture_parse.day_title(lp) if html_lec else nbparse.day_title(lp, d)) if lp_ok else '')
        figs = lecture_parse.intro_figs(lp) if lp_ok and html_lec else []
        D = {'n': d, 'title': dtitle, 'lessons': [], 'figs': figs}
        pending_code = []
        anim = copy_anim(cfg, d)
        dm = {'n': d, 'title': dtitle, 'lessons': []}
        for n in range(1, 9):
            L = lec[n - 1] if n - 1 < len(lec) else None
            N = notes['lessons'].get(n)
            Q = ws[n - 1]['qs'] if n - 1 < len(ws) else []
            if not L and not N and not Q: continue
            title = (N and N['title']) or (L and L['title']) or f'{n}교시'
            sections = N['sections'] if N else []
            terms, funcs, kws, links = [], [], [], []
            for s in sections:
                if s['key'] == 'terms':
                    got = parse_terms(s['md']); s['t0'] = len(terms); s['tn'] = len(got); terms += got
                    s['rest'] = '\n'.join(l for l in s['md'].split('\n') if not TERM_RE.match(l)).strip() if got else s['md']
                if s['key'] == 'funcs':
                    got = parse_funcs(s['md'])
                    for f in got:
                        det = api_detail(f['name'], sid)
                        if det: f['detail'] = det
                    s['f0'] = len(funcs); s['fn'] = len(got); funcs += got
                    s['rest'] = '\n'.join(l for l in s['md'].split('\n') if not l.startswith('|')).strip() if got else s['md']
                if s['key'] == 'kw': kws += parse_kw(s['md'])
                if s['key'] == 'links': links += parse_links(s['md'])
            status = 'done' if N else 'todo'
            quiz = [{k: q.get(k) for k in ('ty', 'p', 'c', 'o', 'a', 'w', 'left', 'right', 'steps', 'svg', 'vb', 'sw', 'regions', 'src', 'ro', 'parts', 'opts', 'full') if q.get(k) is not None} for q in Q]
            quiz += review_quiz(sid, d, n)                         # 복습 퀴즈는 worksheet 문항 뒤에 (오답 기록 번호 유지)
            topics = L['topics'] if L else []
            attach_figs(topics, n, figs)
            attach_guides(sid, d, topics, n)
            codes = attach_codes(sid, d, n, (L.get('codes') or []) if L else [], sections)
            S_l = {'n': n, 'title': title, 'status': status, 'goals': L['goals'] if L else [],
                   'lectureTitle': L['title'] if L else '', 'sections': sections, 'terms': terms, 'funcs': funcs,
                   'keywords': kws, 'topics': topics, 'quiz': quiz,
                   'fills': [] if codes else [{'t': x['title'], 'k': x['kind'], 'q': x['q'], 'w': x['w']} for x in (L['fills'] if L else [])],
                   'codes': codes,
                   'anim': f'{anim}#l{n}' if anim else ''}
            D['lessons'].append(S_l)
            dm['lessons'].append({'n': n, 'title': title, 'status': status, 'nq': len(quiz),
                                  'nex': sum(1 for t in topics if any(b['kind'] in ('code', 'cmd') for b in t['blocks']))})
            loc = [sid, d, n]
            # ---- 색인 ----
            for i, t in enumerate(terms):
                index['terms'].append(loc + [t['name'], t['def'], i])
                index['search'].append(loc + ['term', f't{i}', t['name'], strip_md(t['def'])])
            for i, f in enumerate(funcs):
                f['kind'] = func_kind(sid, f['name'], f.get('detail'))
                index['funcs'].append(loc + [f['name'], f['sig'], f['use'], i, f.get('detail'), f['kind']])
                fn_rows.append((d, n, f, index['funcs'][-1]))
                index['search'].append(loc + ['func', f'f{i}', f['name'], strip_md(f['sig'] + ' ' + f['use'])])
            if kws: index['search'].append(loc + ['kw', 's-kw', '키워드', ' · '.join(kws)])
            for si, s in enumerate(sections):
                if s['key'] in ('kw', 'terms', 'funcs'): continue
                index['search'].append(loc + ['note', f's{si}', s['label'] or '노트', strip_md(s['md'])])
            for l in links: index['links'].append(loc + [l['text'], l['href']])
            pending_code.append((n, topics, sections, bool(codes)))
            for ci, c in enumerate(codes):                # 코드 블록 화면: 강의 원문 · 빈칸 대신 블록 하나가 검색 결과 하나
                index['search'].append(loc + ['code', f'K{ci}', c['t'], ' '.join([c.get('q', ''), c['code'], c.get('expl', '')])])
            for t in ([] if codes else topics):
                index['search'].append(loc + ['topic', f'L{t["id"]}', t['title'], t['text']])
                code = '\n'.join(b['text'] for b in t['blocks'] if b['kind'] in ('code', 'cmd'))
                if code: index['search'].append(loc + ['code', f'X{t["id"]}', t['title'], code])
            for qi, q in enumerate(quiz):
                body = ' '.join([q.get('p', ''), q.get('c', '') or '', ' '.join(q.get('o') or []), q.get('w', '')])
                index['search'].append(loc + ['quiz', f'q{qi}', f'Q{qi + 1}', re.sub(r'<[^>]+>', '', body)])
            for fi, x in enumerate(L['fills'] if L and not codes else []):
                index['search'].append(loc + ['fill', f'F{fi}', x['title'], x['text']])
        # ④ 그래도 그림이 없는 '코드가 있는' 예제: 같은 Day 앞 교시의 가장 가까운 그림 (보드를 이어서 쓰는 경우)
        last = None
        for ln, tps, _, _ in pending_code:
            for tp in tps:
                if '<figure>' in tp['html']: last = (ln, tp['id'])
                elif last and not tp.get('figRefs') and any(b['kind'] == 'code' for b in tp['blocks']) and last[0] != ln:
                    tp['figRefs'] = [{'t': 'other', 'n': last[0], 'id': last[1]}]
        for ln, tps, secs, cm in pending_code:
            index['code'] += code_index(sid, d, ln, tps, secs, cm)
        attach_deps(D)
        S['days'].append(D); meta['days'].append(dm)
    EX_STAT.append((sid,) + attach_examples(sid, S, fn_rows))
    for d, n, f, row in fn_rows:
        f['origin'] = func_origin(sid, f['name'], f.get('detail'))
        if f['origin']: row[8] = [f['kind'], f['origin']]
    return S, meta

ANIM_EXT = ('.html', '.css', '.js', '.png', '.jpg', '.jpeg', '.gif', '.svg', '.json')

def copy_anim_dir(cfg, d, src):
    """애니메이션 목차(index.html)가 옆 파일들을 상대 경로로 부르는 과목: 그 폴더의 웹 파일을 anim/<과목>/dayN/ 으로 통째로 복사."""
    import shutil
    base = os.path.dirname(src)
    dst_root = os.path.join(REPO, 'anim', cfg['id'], f'day{d}')
    if os.path.isdir(dst_root): shutil.rmtree(dst_root)
    for dp, dns, fns in os.walk(base):
        dns[:] = [x for x in dns if not x.startswith('.') and x != 'src']
        for fn in fns:
            if not fn.lower().endswith(ANIM_EXT): continue
            rel = os.path.relpath(os.path.join(dp, fn), base)
            os.makedirs(os.path.dirname(os.path.join(dst_root, rel)), exist_ok=True)
            shutil.copyfile(os.path.join(dp, fn), os.path.join(dst_root, rel))
    return f'anim/{cfg["id"]}/day{d}/{os.path.basename(src)}'

def copy_anim(cfg, d):
    """강의 애니메이션(교시별 #l1~#l8)을 위키 저장소 anim/<과목>/dayN.html 로 복사. 없으면 None."""
    src = campus_path(cfg['anim'], d)
    if not os.path.exists(src): return None
    if cfg.get('anim_dir'): return copy_anim_dir(cfg, d, src)
    html = open(src, encoding='utf8').read()
    sid = cfg['id']
    # 애니메이션 안의 강의 자료 · 워크시트 상대 링크는 위키에서 깨지므로 위키 교시 · 퀴즈로 바꾼다
    html = html.replace('href="lecture.html"', f'href="../../index.html#/{sid}/{d}/1"')
    html = html.replace('href="worksheet.html"', f'href="../../index.html#/quiz?s={sid}&d={d}&m=all"')
    rel = f'anim/{sid}/day{d}.html'
    dst = os.path.join(REPO, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'w', encoding='utf8') as f: f.write(html)
    return rel

def main():
    global API, GUIDE
    API, GUIDE = load_json('api_detail.json'), load_json('code_guide.json')
    import glob
    for p in sorted(glob.glob(os.path.join(NOTES, 'api_detail.*.json'))):
        sid = re.match(r'api_detail\.([a-z]+)', os.path.basename(p)).group(1)
        API_BY.setdefault(sid, {}).update({k: v for k, v in json.load(open(p, encoding='utf8')).items() if k != '_설명'})
    global REVIEW
    rq = os.path.join(NOTES, 'review_quiz.json')
    REVIEW = json.load(open(rq, encoding='utf8')) if os.path.exists(rq) else {}
    REVIEW = merge_review(REVIEW, load_gs_quizzes())
    want = [a.lower() for a in sys.argv[1:]]
    index = {'built': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'subjects': [],
             'search': [], 'terms': [], 'funcs': [], 'links': [], 'code': []}
    os.makedirs(os.path.join(REPO, 'data'), exist_ok=True)
    for cfg in SUBJECTS:
        S, meta = build_subject(cfg, index)
        index['subjects'].append(meta)
        if want and cfg['id'] not in want: continue
        p = os.path.join(REPO, 'data', f"{cfg['id']}.js")
        with open(p, 'w', encoding='utf8') as f:
            f.write('(window.WIKI=window.WIKI||{})[%s]=' % json.dumps(cfg['id']))
            json.dump(S, f, ensure_ascii=False, separators=(',', ':')); f.write(';\n')
        done = sum(l['status'] == 'done' for d in meta['days'] for l in d['lessons'])
        tot = sum(len(d['lessons']) for d in meta['days'])
        print(f"{p}  {os.path.getsize(p) // 1024}KB  정리 {done}/{tot}교시")
    # 캐시 무효화: index.html 의 로컬 스크립트·스타일 주소에 빌드 버전을 붙인다 (Pages 는 10분 캐시)
    ver = datetime.datetime.now().strftime('%y%m%d%H%M')
    ip = os.path.join(REPO, 'index.html')
    html = open(ip, encoding='utf8').read()
    html = re.sub(r'((?:src|href)="(?:assets|data)/[\w.-]+\.(?:js|css))(?:\?v=\w+)?"', r'\1?v=' + ver + '"', html)
    open(ip, 'w', encoding='utf8').write(html)
    print('  · 함수 예제 줄: ' + ' · '.join(f'{s} {h}/{t}' for s, h, t in EX_STAT))
    if GS_STAT: print('  · 구글 폼 퀴즈: ' + ' · '.join(GS_STAT))
    if UNSUPPORTED_WS: print(f'  · 아직 문항을 못 읽는 워크시트 형식 {len(UNSUPPORTED_WS)}개: ' + ', '.join(UNSUPPORTED_WS))
    for k in GUIDE:
        if k not in GUIDE_HIT: print(f'  ! 코드 가이드 파일을 못 찾음: {k}')
    for w in CODE_WARN: print('  ! ' + w)
    for k, ms in GUIDE_MISS.items():
        for m in ms: print(f'  ! 코드 가이드 단계 못 찾음: {k} — {m}')
    p = os.path.join(REPO, 'data', 'index.js')
    with open(p, 'w', encoding='utf8') as f:
        f.write('window.WIKI_INDEX=')
        json.dump(index, f, ensure_ascii=False, separators=(',', ':')); f.write(';\n')
    print(f"{p}  {os.path.getsize(p) // 1024}KB  검색 {len(index['search'])}건 · 용어 {len(index['terms'])} · 함수 {len(index['funcs'])} · 연결 {len(index['links'])} · 예제 {len(index['code'])}")

if __name__ == '__main__':
    main()
