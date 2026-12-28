/* 노트 정리 — 해시 라우팅 단일 페이지 앱.
 * 데이터: data/index.js (목차·검색 색인·사전), data/<과목>.js (교시 본문, 필요할 때 로드)
 * 주소:   #/                 홈
 *         #/c                과목
 *         #/c/2/7?a=t3&q=…   교시 (a = 이동할 앵커, q = 강조할 검색어)
 *         #/search?q=…  #/terms  #/funcs  #/links  #/quiz?s=c&d=2
 */
(function () {
  'use strict';
  const IDX = window.WIKI_INDEX;
  const W = (window.WIKI = window.WIKI || {});
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const main = $('#main'), side = $('#side'), sideToc = $('#sideToc'), sideDict = $('#sideDict');   // sideDict = 오른쪽 사전 패널 본문
  const SUBJ = IDX.subjects;
  const SORDER = Object.fromEntries(SUBJ.map((s, i) => [s.id, i]));
  const sById = id => SUBJ.find(s => s.id === id);
  const KIND = { term: '용어', func: '함수·명령', kw: '키워드', note: '정리 노트', topic: '강의 개념', code: '예제 코드', fill: '빈칸·괄호', quiz: '문항' };
  const KIND_W = { term: 40, func: 34, kw: 20, note: 14, topic: 12, fill: 6, code: 4, quiz: 0 };

  /* ---------- 유틸 ---------- */
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const store = {
    get(k, d) { try { const v = localStorage.getItem('wiki.' + k); return v ? JSON.parse(v) : d; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('wiki.' + k, JSON.stringify(v)); } catch (e) { /* 저장 불가 환경 */ } },
  };
  function md(text) {
    if (!text) return '';
    if (window.marked) return marked.parse(text, { gfm: true, breaks: false });
    return '<pre>' + esc(text) + '</pre>';
  }
  function mdInline(text) {
    if (!text) return '';
    if (window.marked) return marked.parseInline(text, { gfm: true });
    return esc(text);
  }
  function highlightIn(el) {
    if (!window.hljs) return;
    $$('pre code', el).forEach(c => {
      if (c.dataset.hl) return; c.dataset.hl = 1;
      let lang = (c.className.match(/language-([\w+-]+)/) || [])[1] || c.dataset.lang;
      if (lang === 'text' || lang === 'plaintext') return;
      if (lang && !hljs.getLanguage(lang)) lang = null;
      try {
        const r = lang ? hljs.highlight(c.textContent, { language: lang, ignoreIllegals: true }) : hljs.highlightAuto(c.textContent, ['c', 'bash', 'makefile', 'python']);
        c.innerHTML = r.value;
      } catch (e) { /* 그대로 둔다 */ }
      if (c.dataset.deps) depMark(c);
    });
  }
  // 앞에서 만든 이름(낱말 전체 일치)에 밑줄 — 주석 · 문자열 안은 건드리지 않는다
  function depMark(code) {
    let deps; try { deps = JSON.parse(code.dataset.deps); } catch (e) { return; }
    const by = new Map(deps.map(x => [x[0], x])), re = new RegExp(`\\b(${deps.map(x => x[0]).join('|')})\\b`, 'g');
    const tw = document.createTreeWalker(code, NodeFilter.SHOW_TEXT), nodes = [];
    while (tw.nextNode()) { const nd = tw.currentNode; if (!nd.parentElement.closest('.hljs-comment, .hljs-string')) nodes.push(nd); }
    nodes.forEach(nd => {
      if (!re.test(nd.data)) return; re.lastIndex = 0;
      const f = document.createDocumentFragment(); let p = 0;
      nd.data.replace(re, (m, w, at) => { f.append(nd.data.slice(p, at)); const x = by.get(w), s = document.createElement('span');
        s.className = 'depv'; s.textContent = w; s.title = `${w} — ${CX && x[1] === CX.n ? '이 교시 앞 코드' : x[1] + '교시'}에서 만듦\n${x[2]}`; f.append(s); p = at + m.length; return m; });
      f.append(nd.data.slice(p)); nd.replaceWith(f);
    });
  }
  const loc = (s, d, n) => `${sById(s).short} D${d}·${n}교시`;
  const href = (s, d, n, a, q) => `#/${s}/${d}/${n}` + (a || q ? '?' + new URLSearchParams(Object.assign({}, a ? { a } : {}, q ? { q } : {})).toString() : '');
  function lessonMeta(s, d, n) {
    const S = sById(s); const D = S && S.days.find(x => x.n === d);
    return D && D.lessons.find(x => x.n === n);
  }
  function flatLessons() {
    const out = [];
    SUBJ.forEach(S => S.days.forEach(D => D.lessons.forEach(L => out.push({ s: S.id, d: D.n, n: L.n, L, D, S }))));
    return out;
  }

  /* ---------- 과목 데이터 로드 ---------- */
  const loading = {};
  function loadSubject(id) {
    if (W[id]) return Promise.resolve(W[id]);
    if (loading[id]) return loading[id];
    loading[id] = new Promise((res, rej) => {
      const sc = document.createElement('script');
      sc.src = `data/${id}.js?v=${encodeURIComponent(IDX.built)}`;
      sc.onload = () => { if (!W[id]) return rej(new Error('데이터 없음')); migrateWrong(id, W[id]); res(W[id]); };
      sc.onerror = () => { delete loading[id]; rej(new Error(`data/${id}.js 를 불러오지 못했습니다`)); };
      document.head.appendChild(sc);
    });
    return loading[id];
  }

  /* 그림 클릭(hot) 문항이 퀴즈에 들어오기 전에는 그 문항을 빼고 번호를 셌다 → 그때 저장된 오답 노트 번호를 새 번호로 (과목마다 한 번) */
  function migrateWrong(id, S) {
    const done = store.get('wrongHot', {}); if (done[id]) return;
    const wrong = store.get('wrong', {}); let moved = false;
    S.days.forEach(D => D.lessons.forEach(L => {
      const keep = L.quiz.map((q, i) => i).filter(i => L.quiz[i].ty !== 'hot');      // 옛 번호 k → 새 번호 keep[k]
      if (keep.length === L.quiz.length) return;
      const pre = `${id}|${D.n}|${L.n}|`, old = {};
      Object.keys(wrong).filter(k => k.startsWith(pre)).forEach(k => { old[k] = wrong[k]; delete wrong[k]; moved = true; });
      Object.entries(old).forEach(([k, t]) => { const j = keep[+k.slice(pre.length)]; if (j !== undefined) wrong[pre + j] = t; });
    }));
    if (moved) store.set('wrong', wrong);
    done[id] = 1; store.set('wrongHot', done);
  }

  /* ---------- 사이드바 ---------- */
  function renderSide(cur) {
    let h = '<div class="mobile-nav"><a class="tool" href="#/links">🔗 과목 연결</a><a class="tool" href="#/quiz">📝 퀴즈</a></div>';
    h += '<div class="stitle">과목</div>';
    SUBJ.forEach((S, si) => {
      const isCur = cur && cur.s === S.id;
      h += `<details class="subj sc-${S.id}" data-s="${S.id}" ${isCur ? 'open' : ''}><summary><span class="dot" style="background:var(--sc)"></span>${si + 1}. ${esc(S.name)}</summary>`;
      S.days.forEach(D => {
        const isCurD = isCur && cur.d === D.n;
        const done = D.lessons.filter(l => l.status === 'done').length;
        h += `<details class="day" ${isCurD ? 'open' : ''} data-k="${S.id}${D.n}"><summary><span class="tw">└</span>Day ${D.n} <span class="hit-loc">${esc(D.title)} · ${done}/${D.lessons.length}</span></summary>`;
        D.lessons.forEach(L => {
          const on = isCurD && cur.n === L.n;
          h += `<a class="les${on ? ' on' : ''}" href="${href(S.id, D.n, L.n)}"><span class="tw">└</span><span class="dot ${L.status}"></span><span>${L.n}. ${esc(L.title)}</span></a>`;
        });
        h += '</details>';
      });
      h += '</details>';
    });
    h += `<div class="stitle">빌드 ${esc(IDX.built)}</div>`;
    sideToc.innerHTML = h;
    // 기본은 지금 보고 있는 과목 · Day 만 펼침 — 다른 곳은 눌러서 펼치고, 페이지를 옮기면 다시 지금 위치만
    const on = $('.les.on', sideToc); if (on) side.scrollTop = Math.max(0, on.offsetTop - side.clientHeight / 2);   // 창은 움직이지 않고 목차 안에서만
    SIDE_CUR = cur; rpRefresh();
  }

  /* ---------- 왼쪽 사전 패널: 용어 + 함수·명령을 한 목록으로 ----------
   * 페이지를 옮겨도 남아 있어 교시 본문과 나란히 본다. 항목을 누르면 그 자리에서 정의·기본형·나온 교시가 펼쳐진다.
   * 검색어가 없고 교시 페이지면 "이 교시의 용어·코드" 를 먼저 보여 준다. */
  let SIDE_CUR = null, DICT = null, dictKind = 'all', dictSubj = 'all', dictRaf = 0;
  function dictBuild() {
    const map = new Map();
    const add = (kind, s, d, n, name, def, sig, a) => {
      const k = kind + '|' + name.toLowerCase().replace(/\s+/g, ' ').trim();
      if (!map.has(k)) map.set(k, { kind, name, def, sig, src: [], o: SORDER[s] * 1e4 + d * 100 + n });
      map.get(k).src.push({ s, d, n, a });
    };
    IDX.terms.forEach(r => add('term', r[0], r[1], r[2], r[3], r[4], '', 't' + r[5]));
    IDX.funcs.forEach(r => { add('code', r[0], r[1], r[2], r[3], r[5], r[4], 'f' + r[6]); const e = map.get('code|' + r[3].toLowerCase().replace(/\s+/g, ' ').trim()); if (e && r[7] && !e.detail) e.detail = r[7]; if (e && !e.fk) { const k = Array.isArray(r[8]) ? r[8] : [r[8], '']; e.fk = k[0]; e.fo = k[1]; } if (e && r[9] && !e.ex) { e.ex = r[9]; e.exS = r[0]; } });
    DICT = [...map.values()].sort((a, b) => a.o - b.o);
    DICT.forEach((e, i) => { e.i = i; e.nameLo = e.name.toLowerCase(); e.key = (e.name + ' ' + stripTags(e.def) + ' ' + stripTags(e.sig)).toLowerCase(); e.subj = [...new Set(e.src.map(x => x.s))]; });
  }
  function dictSetup() {
    sideDict.innerHTML = `<div class="dict-top">
        <input class="dict-q" type="search" placeholder="용어·함수·명령 걸러 보기" autocomplete="off" spellcheck="false" aria-label="사전 검색">
        <div class="dict-chips" data-g="kind"><button data-v="all" class="on">전체</button><button data-v="term">용어</button><button data-v="code">코드</button></div>
        <div class="dict-chips sm" data-g="subj"><button data-v="all" class="on">전 과목</button>${SUBJ.map(x => `<button data-v="${x.id}">${esc(x.short)}</button>`).join('')}</div>
      </div><div class="dict-list"></div>
      <div class="dict-foot"><a href="#/terms">용어 전체 화면</a> · <a href="#/funcs">함수·명령 전체 화면</a></div>`;
    const q = $('.dict-q', sideDict);
    const sched = () => { if (!dictRaf) dictRaf = requestAnimationFrame(() => { dictRaf = 0; dictRender(); }); };
    q.addEventListener('input', e => { if (!e.isComposing) sched(); });
    q.addEventListener('compositionend', sched);
    q.addEventListener('keydown', e => { if (e.key === 'Escape') { q.value = ''; sched(); } });
    $$('.dict-chips', sideDict).forEach(g => g.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      $$('button', g).forEach(x => x.classList.toggle('on', x === b));
      if (g.dataset.g === 'kind') dictKind = b.dataset.v; else dictSubj = b.dataset.v;
      sched();
    }));
  }
  function dictItem(e, words) {
    // 낱말을 한 번에 찾아 강조 — 하나씩 바꾸면 뒤 낱말('/' 등)이 앞서 넣은 <mark> 태그 안에 걸려 깨진다
    const re = words.length ? new RegExp([...words].sort((a, b) => b.length - a.length).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'gi') : null;
    const hl = t => {
      if (!re) return esc(t);
      const s = String(t); let h = '', p = 0;
      s.replace(re, (m, at) => { h += esc(s.slice(p, at)) + `<mark>${esc(m)}</mark>`; p = at + m.length; return m; });
      return h + esc(s.slice(p));
    };
    const srcs = e.src.map(x => `<a href="${href(x.s, x.d, x.n, x.a)}">${loc(x.s, x.d, x.n)}</a>`).join('');
    return `<details class="dent" data-i="${e.i}"><summary><span class="dk ${e.kind}">${e.kind === 'term' ? '용어' : '코드'}</span><span class="dn${e.kind === 'code' ? ' mono' : ''}">${hl(e.name)}</span>${e.fo ? originTag(e.fo) : ''}${e.fk ? `<span class="dp-k ${KIND_CLS[e.fk] || ''}">${esc(e.fk)}</span>` : ''}</summary>
      <div class="dbody">${e.detail && e.detail.role ? `<div class="drole">${esc(e.detail.role)}</div>` : `<div class="ddef">${mdInline(e.def || '')}</div>`}${detailHtml(e.detail, true, e.sig)}${exHtml(e.exS, e.ex)}<div class="dsrc"><span class="apid-k">나온 곳</span>${srcs}</div></div></details>`;
  }
  function dictRender() {
    if (!DICT) dictBuild();
    if (!$('.dict-q', sideDict)) dictSetup();
    const v = $('.dict-q', sideDict).value.trim().toLowerCase();
    const words = v.split(/\s+/).filter(Boolean);
    const ok = e => (dictKind === 'all' || e.kind === dictKind) && (dictSubj === 'all' || e.subj.includes(dictSubj));
    const box = $('.dict-list', sideDict);
    let h = '';
    if (!words.length && SIDE_CUR && SIDE_CUR.n) {                      // 교시 페이지: 이 교시 것 먼저
      const here = DICT.filter(e => ok(e) && e.src.some(x => x.s === SIDE_CUR.s && x.d === SIDE_CUR.d && x.n === SIDE_CUR.n));
      h += `<div class="dict-h">이 교시 (${loc(SIDE_CUR.s, SIDE_CUR.d, SIDE_CUR.n)}) · ${here.length}</div>` + (here.map(e => dictItem(e, [])).join('') || '<div class="dict-empty">이 교시에 정리된 용어·코드가 없습니다.</div>');
      h += '<div class="dict-h">검색하면 전 과목에서 찾습니다</div>';
    } else {
      const hits = DICT.filter(e => ok(e) && words.every(w => e.key.includes(w)));
      // 이름이 입력어로 시작 → 이름에 포함 → 설명에만, 같은 순위면 지금 과목 먼저, 그다음 처음 나온 순
      const rank = e => !words.length ? 0 : e.nameLo.startsWith(words[0]) ? 0 : words.every(w => e.nameLo.includes(w)) ? 1 : 2;
      const subjFirst = e => (SIDE_CUR && e.subj.includes(SIDE_CUR.s)) ? 0 : 1;
      hits.sort((a, b) => rank(a) - rank(b) || subjFirst(a) - subjFirst(b) || a.o - b.o);
      const LIM = 120;
      h += `<div class="dict-h">${words.length ? `“${esc(v)}” ` : ''}${hits.length}개</div>` + hits.slice(0, LIM).map(e => dictItem(e, words)).join('');
      if (hits.length > LIM) h += `<div class="dict-empty">… ${hits.length - LIM}개 더 — 검색어를 더 입력해 좁혀 보세요</div>`;
      if (!hits.length) h += `<div class="dict-empty">없습니다. <a href="#/search?q=${encodeURIComponent(v)}">전체 검색 →</a></div>`;
    }
    box.innerHTML = h;
    const ds = box.querySelectorAll('.dent');                                  // 하나뿐이거나 이름이 그대로 맞으면 바로 펼침
    const exact = [...ds].find(x => DICT[+x.dataset.i].nameLo === v);
    if (exact) exact.open = true; else if (words.length === 1 && ds.length === 1) ds[0].open = true;
  }
  /* ---------- 오른쪽 패널: 📖 사전 | 💻 코드 (열림·탭 상태 기억) ---------- */
  const dictPanel = $('#dictPanel'), sideCode = $('#sideCode');
  const dictIsOpen = () => !dictPanel.hidden;
  let rTab = store.get('rTab', 'dict');
  function rpSet(open, tab, focus) {
    if (tab) rTab = tab;
    dictPanel.hidden = !open;
    sideDict.hidden = rTab !== 'dict'; sideCode.hidden = rTab !== 'code';
    $$('.rtabs button', dictPanel).forEach(b => b.classList.toggle('on', b.dataset.rt === rTab));
    document.body.classList.toggle('dict-on', open);
    [['dictBtn', 'dict'], ['codeBtn', 'code']].forEach(([id, t]) => { const on = open && rTab === t; $('#' + id).classList.toggle('on', on); $('#' + id).setAttribute('aria-expanded', String(on)); });
    store.set('dictOn', open); store.set('rTab', rTab);
    if (!open) {                                  // 접으면 처음 상태로 — 다음에 열 때 검색어 · 걸러 보기 · 넓게 보기 없이
      rpWide(false); CODE.q = ''; CODE.view = 'list'; dictKind = dictSubj = 'all'; sideDict.innerHTML = '';
      return;
    }
    if (rTab === 'dict') { dictRender(); if (focus) setTimeout(() => $('.dict-q', sideDict).focus(), 0); }
    else codeRender();
  }
  const rpWide = on => { document.body.classList.toggle('rp-wide', on); const b = $('#rpWide'); b.setAttribute('aria-pressed', String(on)); b.textContent = on ? '↔ 원래대로' : '↔ 넓게'; };
  $('#rpWide').addEventListener('click', () => rpWide(!document.body.classList.contains('rp-wide')));
  const rpRefresh = () => { if (dictIsOpen()) (rTab === 'dict' ? dictRender() : codeRender()); };
  $('#dictClose').addEventListener('click', () => rpSet(false));
  $('.rtabs', dictPanel).addEventListener('click', e => { const b = e.target.closest('[data-rt]'); if (b) rpSet(true, b.dataset.rt, true); });

  /* 💻 코드 탭: 과목 → Day → 교시 → 예제 목차, 누르면 그 자리에서 코드 (패널이 넓어짐)
   *   목록 데이터 = data/index.js 의 code [과목, day, 교시, 토픽 id, 파일명, 하는 일, 강의 번호, 제목] */
  let CODE = { view: 'list', s: null, d: 0, n: 0, tid: 0, q: '' };
  const CODE_BY = {};
  (IDX.code || []).forEach(r => { const k = r[0] + '|' + r[1] + '|' + r[2]; (CODE_BY[k] = CODE_BY[k] || []).push(r); });
  const ctxCache = {};
  async function lessonCtx(s, d, n) {
    const k = s + '|' + d + '|' + n;
    if (CX && CX.s === s && CX.d === d && CX.n === n) return CX;
    if (ctxCache[k]) return ctxCache[k];
    const data = await loadSubject(s); const D = data.days.find(x => x.n === d); const L = D && D.lessons.find(x => x.n === n);
    if (!L) return null;
    return (ctxCache[k] = { s, d, n, L, D, LK: window.WikiLink.build(L, n) });
  }
  function openCode(s, d, n, tid) { CODE = Object.assign(CODE, { view: 'detail', s, d, n, tid: +tid }); rpSet(true, 'code'); sideCode.scrollTop = 0; }
  // 예제 코드 본문 (검색 색인의 code 행: [과목, day, 교시, 'code', 'X토픽', 제목, 코드]) → [[코드 목록 행, 코드], …]
  let CODE_TEXT = null;
  function codeTextRows() {
    if (CODE_TEXT) return CODE_TEXT;
    // 'X토픽' 행만 — .ipynb 교시의 'K블록' 번호가 토픽 번호와 겹쳐 다른 예제 코드가 붙던 문제. 그런 교시는 목록 행 r[10] 에 코드가 있다
    const by = {}; (IDX.search || []).forEach(x => { if (x[3] === 'code' && x[4][0] === 'X') by[x[0] + '|' + x[1] + '|' + x[2] + '|' + x[4].slice(1)] = x[6] || ''; });
    return (CODE_TEXT = (IDX.code || []).map(r => [r, r[10] != null ? r[10] : by[r[0] + '|' + r[1] + '|' + r[2] + '|' + r[3]] || '']).filter(x => x[1]));
  }
  function codeItem(r, cur, find) {
    const name = (r[4] ? `📄 ${esc(r[4])}` : esc(r[7])) + (r[8] ? ' <span class="cfig" title="배선·보드 그림 있음">🔌</span>' : '') + (r[9] ? ' <span class="cfig" title="코드 읽기 가이드 있음">🧭</span>' : '');
    return `<button type="button" class="citem${cur ? ' cur' : ''}" data-code-open="${r[0]}|${r[1]}|${r[2]}|${r[3]}"${find ? ` data-code-find="${esc(find)}"` : ''}><span class="cn${r[4] ? ' mono' : ''}">${name}</span>${r[6] ? `<span class="cnum">${esc(r[6])}</span>` : ''}${r[5] && r[5] !== r[7] || r[4] ? `<span class="cw">${esc(r[5])}</span>` : ''}</button>`;
  }
  function codeRender() {
    if (CODE.view === 'detail') return codeDetail();
    const cur = SIDE_CUR && SIDE_CUR.n ? SIDE_CUR : null;
    const q = CODE.q.trim().toLowerCase(), words = q.split(/\s+/).filter(Boolean);
    let h = `<div class="dict-top"><input class="dict-q code-q" type="search" placeholder="파일명·하는 일 걸러 보기" autocomplete="off" spellcheck="false" value="${esc(CODE.q)}"></div>`;
    if (words.length) {
      // 교시 머리 — 어느 과목 · 몇 교시 · 무슨 교시인지 (같은 교시 결과는 한 묶음)
      const lhead = r => { const L = lessonMeta(r[0], r[1], r[2]); return `<div class="cloc"><span class="hit-where sc-${r[0]}">${loc(r[0], r[1], r[2])}</span>${L ? `<span class="cloc-t">${esc(L.title)}</span>` : ''}</div>`; };
      const grouped = (list, item) => { let prev = '', out = ''; list.forEach(x => { const r = x.r || x, k = r[0] + r[1] + '-' + r[2]; if (k !== prev) out += lhead(r); prev = k; out += item(x); }); return out; };
      const hits = (IDX.code || []).filter(r => words.every(w => (r[4] + ' ' + r[5] + ' ' + r[7]).toLowerCase().includes(w)));
      if (hits.length || q.length < 2) h += `<div class="dict-h">파일명·설명 ${hits.length}개</div>`;
      h += grouped(hits.slice(0, 80), r => codeItem(r));
      // 코드 본문에서 찾기 — 띄어쓰기는 무시('reshape(-1,784)' = 'reshape(-1, 784)'), 낱말이 여럿이면 한 예제 안에 모두
      if (q.length >= 2) {
        const ws = s => s.replace(/\s+/g, ''), cw = words.map(ws), wre = new RegExp(cw.map(w => [...w].map(c => c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\s*')).join('|'), 'gi');
        const lineHit = l => { const c = ws(l.toLowerCase()); return cw.some(w => c.includes(w)); };
        const found = codeTextRows().map(([r, text]) => {
          const flat = ws(text.toLowerCase()); if (!cw.every(w => flat.includes(w))) return null;
          const lines = text.split('\n'), at = [];
          lines.forEach((l, i) => { if (lineHit(l)) at.push(i); });
          return { r, lines, at };
        }).filter(Boolean);
        const total = found.reduce((a, f) => a + f.at.length, 0);
        h += `<div class="dict-h">코드 안에서 · ${found.length}개 예제 · ${total}곳</div>`;
        const hl = t => { let o = '', i = 0; wre.lastIndex = 0; for (const m of t.matchAll(wre)) { if (!m[0]) continue; o += esc(t.slice(i, m.index)) + `<mark>${esc(m[0])}</mark>`; i = m.index + m[0].length; } return o + esc(t.slice(i)); };
        h += grouped(found.slice(0, 60), ({ r, lines, at }) =>
          codeItem(r, false, CODE.q.trim()).replace('</button>', `<span class="cfind">${at.slice(0, 3).map(i => `<code>${hl(lines[i].trim().slice(0, 90))}</code>`).join('')}${at.length > 3 ? `<small>… ${at.length - 3}곳 더</small>` : ''}</span></button>`));
        if (!found.length) h += '<div class="dict-empty">코드 안에 없습니다.</div>';
      }
    } else {
      if (cur) {
        const here = CODE_BY[cur.s + '|' + cur.d + '|' + cur.n] || [];
        h += `<div class="dict-h">이 교시 (${loc(cur.s, cur.d, cur.n)}) · 코드 ${here.length}개</div>` + (here.length ? '<div class="clsn-all"><div class="dict-empty">불러오는 중…</div></div>' : '<div class="dict-empty">이 교시에는 예제 코드가 없습니다.</div>');
      }
      if (!cur) SUBJ.forEach(S => {
        const sOpen = cur && cur.s === S.id;
        h += `<details class="ctree s" data-k="${S.id}" ${sOpen ? 'open' : ''}><summary>${esc(S.name)}</summary>`;
        S.days.forEach(D => {
          const dOpen = cur && cur.s === S.id && cur.d === D.n;
          h += `<details class="ctree d" data-k="${S.id}${D.n}" ${dOpen ? 'open' : ''}><summary><span class="tw">└</span>Day ${D.n} <small>${esc(D.title)}</small></summary>`;
          D.lessons.forEach(L => {
            const rows = CODE_BY[S.id + '|' + D.n + '|' + L.n] || []; if (!rows.length) return;
            const isCur = cur && cur.s === S.id && cur.d === D.n && cur.n === L.n;
            h += `<details class="ctree l" data-k="${S.id}${D.n}-${L.n}" ${isCur ? 'open' : ''}><summary><span class="tw">└</span>${L.n}. ${esc(L.title)} <small>${rows.length}</small></summary>${rows.map(r => codeItem(r, false)).join('')}</details>`;
          });
          h += '</details>';
        });
        h += '</details>';
      });
    }
    sideCode.innerHTML = h;
    if (cur && !words.length) codeLessonAll(cur);
    const qi = $('.code-q', sideCode);
    let raf = 0;
    const sched = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; CODE.q = qi.value; const pos = qi.selectionStart; codeRender(); const n = $('.code-q', sideCode); n.focus(); n.setSelectionRange(pos, pos); }); };
    qi.addEventListener('input', e => { if (!e.isComposing) sched(); });
    qi.addEventListener('compositionend', sched);
  }
  // 예제의 배선·보드 그림 (빌드 때 정한 figRefs: 자기 그림 / 같은 교시 앞 토픽 / Day 공통)
  const figsIn = h => (String(h).match(/<figure>[\s\S]*?<\/figure>/g) || []);
  function figsHtml(t, ctx) {
    const items = [];
    (t.figRefs || []).forEach(ref => {
      if (ref.t === 'self') figsIn(t.html).forEach(f => items.push({ f, from: '' }));
      else if (ref.t === 'topic') { const p = ctx.L.topics[ref.id]; if (p) figsIn(p.html).forEach(f => items.push({ f, from: p.title })); }
      else if (ref.t === 'other') { const ol = ctx.D && ctx.D.lessons.find(x => x.n === ref.n); const p = ol && ol.topics[ref.id]; if (p) figsIn(p.html).forEach(f => items.push({ f, from: `${ref.n}교시 · ${p.title}` })); }
      else if (ref.t === 'intro') { const g = ctx.D && ctx.D.figs && ctx.D.figs[ref.k]; if (g) items.push({ f: `<figure>${g.html}</figure>`, from: `Day ${ctx.d} 공통` }); }
    });
    if (!items.length) return '';
    const label = f => ((f.match(/aria-label="([^"]+)"/) || [])[1] || '');
    return `<details class="figbox" open><summary>🔌 배선 · 보드 <small>${items.length > 1 ? items.length + '장 · ' : ''}그림을 누르면 크게</small></summary>${items.map(it =>
      `<div class="figitem">${(label(it.f) || it.from) ? `<div class="figcap">${esc(label(it.f) || it.from)}${it.from && label(it.f) ? ` <small>· ${esc(it.from)}</small>` : ''}</div>` : ''}<button type="button" class="figzoom" aria-label="그림 크게 보기">${it.f}</button></div>`).join('')}</details>`;
  }
  document.addEventListener('click', e => {                                   // 그림 크게 보기 / 닫기
    const z = e.target.closest('.figzoom');
    if (z) { const ov = document.createElement('div'); ov.className = 'figov'; ov.innerHTML = `<div class="figov-in">${z.innerHTML}</div><span class="figov-x">✕ 닫기 (Esc)</span>`; document.body.appendChild(ov); return; }
    const ov = e.target.closest('.figov'); if (ov) ov.remove();
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') { const ov = $('.figov'); if (ov) ov.remove(); } });
  /* 코드 강조: 핵심 개념 칩 → 아래 코드(.cb)에서 그 용어가 쓰인 곳에 배경색, 같은 칩을 다시 누르면 다음 위치 */
  let CODECTX = null, CODEHL = { key: '', marks: [], i: -1 };
  function codeHlClear() {
    $$('mark.chl', sideCode).forEach(m => m.replaceWith(document.createTextNode(m.textContent)));
    $$('.cb code', sideCode).forEach(c => c.normalize());
    $$('[data-hlc].on, [data-hl-word].on', sideCode).forEach(b => { b.classList.remove('on'); const n = b.querySelector('.hln'); if (n) n.remove(); });
    const x = $('.hlbar', sideCode); if (x) x.remove();
    CODEHL = { key: '', marks: [], i: -1 };
  }
  function codeHlGo(i) {
    const ms = CODEHL.marks; if (!ms.length) return;
    CODEHL.i = (i + ms.length) % ms.length;
    ms.forEach(m => m.classList.remove('cur'));
    const m = ms[CODEHL.i]; m.classList.add('cur');
    const box = sideCode.getBoundingClientRect(), r = m.getBoundingClientRect();
    sideCode.scrollTop += r.top - box.top - box.height / 2;                    // 창이 아니라 코드 패널 안에서만 스크롤
    const pos = $('.hlbar .hlpos', sideCode); if (pos) pos.textContent = `${CODEHL.i + 1}/${ms.length}`;
  }
  function markLine(m) {                                                    // 강조 표시가 들어 있는 코드 줄 (앞뒤 공백 뺌)
    const code = m.closest('code'); if (!code) return '';
    const r = document.createRange(); r.setStart(code, 0); r.setEndBefore(m);
    const before = r.toString(), all = code.textContent;
    return (before.slice(before.lastIndexOf('\n') + 1) + all.slice(before.length).split('\n')[0]).trim();
  }
  function scrollToLine(line) {                                             // 코드 패널 안에서 그 줄을 가운데로
    for (const code of $$('.cb pre code', sideCode)) {
      const rows = code.textContent.split('\n'), k = rows.findIndex(r => r.trim() === line);
      if (k < 0) continue;
      let at = rows.slice(0, k).reduce((n, r) => n + r.length + 1, 0) + (rows[k].length - rows[k].trimStart().length);
      const tw = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
      while (tw.nextNode()) {
        const len = tw.currentNode.nodeValue.length;
        if (at < len) {
          const r = document.createRange(); r.setStart(tw.currentNode, at); r.setEnd(tw.currentNode, at);
          const box = sideCode.getBoundingClientRect();
          sideCode.scrollTop += r.getBoundingClientRect().top - box.top - box.height / 2;
          return;
        }
        at -= len;
      }
    }
  }
  function codeHl(btn) {
    const key = btn.dataset.hlc || ('w:' + btn.dataset.hlWord);
    if (CODEHL.key === key && CODEHL.marks.length) return codeHlGo(CODEHL.i + 1);
    codeHlClear();
    let keys = [];
    if (btn.dataset.hlc && CODECTX) { const c = CODECTX.LK.byId[btn.dataset.hlc]; keys = c ? c.keys.slice() : []; }
    else if (btn.dataset.hlWord) keys = btn.dataset.hlWord.split(/\s+/);          // 코드 검색어가 여러 낱말이면 낱말마다
    keys = [...new Set(keys.filter(Boolean))].sort((a, b) => b.length - a.length);       // 긴 키 먼저 (sched_getaffinity > sched)
    if (!keys.length) return;
    const pats = keys.map(k => { const e = k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      return /^[\x20-\x7e]+$/.test(k) ? (/^\w/.test(k) ? '(?<![A-Za-z0-9_])' : '') + e + (/\w$/.test(k) ? '(?![A-Za-z0-9_])' : '') : e; });
    const re = new RegExp(pats.join('|'), 'gi');
    const marks = [];
    $$('.cb pre code', sideCode).forEach(code => {
      const tw = document.createTreeWalker(code, NodeFilter.SHOW_TEXT); const nodes = [];
      while (tw.nextNode()) nodes.push(tw.currentNode);
      nodes.forEach(nd => {
        const t = nd.nodeValue; re.lastIndex = 0; let m, p = 0; const frag = document.createDocumentFragment(); let hit = false;
        while ((m = re.exec(t))) {
          if (!m[0]) { re.lastIndex++; continue; }
          hit = true; frag.appendChild(document.createTextNode(t.slice(p, m.index)));
          const mk = document.createElement('mark'); mk.className = 'chl'; mk.textContent = m[0]; frag.appendChild(mk); marks.push(mk);
          p = m.index + m[0].length;
        }
        if (hit) { frag.appendChild(document.createTextNode(t.slice(p))); nd.parentNode.replaceChild(frag, nd); }
      });
    });
    CODEHL = { key, marks, i: -1 };
    btn.classList.add('on'); btn.insertAdjacentHTML('beforeend', `<span class="hln"> · ${marks.length}곳</span>`);
    const firstCb = $('.cb', sideCode);
    if (firstCb) firstCb.insertAdjacentHTML('beforebegin', `<div class="hlbar">${marks.length ? `<b>${esc(btn.firstChild.textContent)}</b> 코드에서 <span class="hlpos">0/${marks.length}</span>
      <button type="button" class="icon-btn sm" data-hlnav="-1" aria-label="이전 위치">‹</button><button type="button" class="icon-btn sm" data-hlnav="1" aria-label="다음 위치">›</button>` : `<b>${esc(btn.firstChild.textContent)}</b> 은(는) 이 코드에 직접 나오지 않습니다`}<button type="button" class="icon-btn sm" data-hlnav="0" aria-label="강조 지우기">✕</button></div>`);
    const nav = $('.code-nav', sideCode), bar = $('.hlbar', sideCode);       // 강조 막대는 고정 헤더 바로 아래
    if (nav && bar) bar.style.top = nav.offsetHeight + 'px';
    if (marks.length) codeHlGo(0);
  }
  document.addEventListener('click', e => {
    const b = e.target.closest('#sideCode [data-hlc], #sideCode [data-hl-word]'); if (b) { codeHl(b); return; }
    const n = e.target.closest('#sideCode [data-hlnav]'); if (!n) return;
    const v = +n.dataset.hlnav; if (v === 0) codeHlClear(); else codeHlGo(CODEHL.i + v);
  });

  /* 🧭 코드 읽기 가이드 (summary/.src/code_guide*.json → 빌드 때 줄 범위로)
   * 단계마다 그 줄들을 미리 색칠해 두고, 칠해진 곳을 누르면 블록 바로 아래에 작은 설명 팝업 — 코드와 설명을 한 화면에 */
  let CODEGUIDE = [], GPOP = -1;
  function guideHtml(t) {
    const g = t.guide || []; if (!g.length) return '';
    const multi = new Set(g.map(x => x.b)).size > 1;
    return `<details class="guide"><summary>🧭 코드 읽기 가이드 <small>${g.length}단계 · 코드에서 색칠된 줄을 누르면 설명</small></summary><ol>${g.map((x, i) =>
      `<li><button type="button" class="gstep" data-gi="${i}"><span class="gt">${esc(x.t)}</span><span class="gl">${multi && t.blocks[x.b].file ? esc(t.blocks[x.b].file) + ' ' : ''}${x.from + 1}${x.to > x.from ? '–' + (x.to + 1) : ''}줄</span></button></li>`).join('')}</ol></details>`;
  }
  const guideLines = (t, x) => `${t.blocks[x.b] && t.blocks[x.b].file && new Set(CODEGUIDE.map(y => y.b)).size > 1 ? esc(t.blocks[x.b].file) + ' ' : ''}${x.from + 1}${x.to > x.from ? '–' + (x.to + 1) : ''}줄`;
  // 그려진 코드 높이 ÷ 줄 수 = 줄 높이 (글꼴 계산과 화면이 어긋나지 않게)
  function preMetrics(pre) {
    const code = $('code', pre);
    const n = code.textContent.replace(/\n$/, '').split('\n').length;
    const cr = code.getBoundingClientRect(), pr = pre.getBoundingClientRect();
    return { lh: cr.height / n, top0: cr.top - pr.top + pre.scrollTop, n };
  }
  function guideDraw() {
    $$('.gband', sideCode).forEach(x => x.remove());
    CODEGUIDE.forEach((g, i) => {
      const pre = $(`.cb[data-bi="${g.b}"] pre`, sideCode); if (!pre) return;
      pre.classList.add('has-guide');
      const { lh, top0 } = preMetrics(pre);
      const band = document.createElement('div');
      band.className = `gband g${i % 2}${i === GPOP ? ' on' : ''}`; band.dataset.gi = i;
      band.style.top = (top0 + g.from * lh) + 'px';
      band.style.height = ((g.to - g.from + 1) * lh) + 'px';
      band.style.width = pre.scrollWidth + 'px';
      band.innerHTML = `<span class="gnum">${i + 1}</span>`;
      pre.appendChild(band);
    });
  }
  // 줄 설명 끝의 '→ 개념 N …' 은 상세 학습의 어느 식인지 — 아랫줄에 따로
  const gDesc = d => { const m = String(d || '').match(/^(.*?)\s*→\s*(개념 \d.*)$/); return `<div class="gpop-d">${mdInline(m ? m[1] : d)}${m ? `<div class="gcon">🔗 ${mdInline(m[2])}</div>` : ''}</div>`; };
  function guidePopClose() {
    GPOP = -1;
    $$('.gpop', sideCode).forEach(x => x.remove());
    $$('.gband.on, .gstep.on', sideCode).forEach(x => x.classList.remove('on'));
    $$('.cb.pop-on', sideCode).forEach(x => x.classList.remove('pop-on'));
  }
  function guidePop(i, scroll) {
    const g = CODEGUIDE[i]; if (!g) return guidePopClose();
    guidePopClose(); GPOP = i;
    const cb = $(`.cb[data-bi="${g.b}"]`, sideCode), pre = cb && $('pre', cb), band = pre && $(`.gband[data-gi="${i}"]`, pre);
    if (!band) return;
    band.classList.add('on');
    const st = $(`.gstep[data-gi="${i}"]`, sideCode); if (st) st.classList.add('on');
    const pop = document.createElement('div'); pop.className = 'gpop'; pop.setAttribute('role', 'dialog');
    pop.innerHTML = `<div class="gpop-h"><b>${i + 1}. ${esc(g.t)}</b><span class="gl">${guideLines(CODECTX && CODECTX.L.topics[CODE.tid] || { blocks: [] }, g)}</span><span class="sp"></span>
      <button type="button" class="icon-btn sm" data-gpop="-1" aria-label="이전 단계" ${i ? '' : 'disabled'}>‹</button><span class="gpos">${i + 1}/${CODEGUIDE.length}</span><button type="button" class="icon-btn sm" data-gpop="1" aria-label="다음 단계" ${i < CODEGUIDE.length - 1 ? '' : 'disabled'}>›</button><button type="button" class="icon-btn sm" data-gpop="0" aria-label="닫기">✕</button></div>${g.d ? gDesc(g.d) : ''}`;
    cb.classList.add('pop-on');
    pop.style.top = (pre.offsetTop + band.offsetTop + band.offsetHeight + 6) + 'px';   // 그 단계 마지막 줄 바로 아래
    cb.appendChild(pop);
    if (scroll) {                                                            // 띠와 팝업이 패널 안에 함께 보이게
      const box = sideCode.getBoundingClientRect(), b = band.getBoundingClientRect(), p = pop.getBoundingClientRect();
      if (b.top < box.top + 60 || p.bottom > box.bottom) sideCode.scrollTop += Math.min(b.top - box.top - 70, p.bottom - box.bottom + 16 > 0 ? p.bottom - box.bottom + 16 : b.top - box.top - 70);
    }
  }
  document.addEventListener('click', e => {
    if (!sideCode.contains(e.target)) return;
    const nav = e.target.closest('[data-gpop]');
    if (nav) { const v = +nav.dataset.gpop; return v === 0 ? guidePopClose() : guidePop(GPOP + v, true); }
    const st = e.target.closest('.gstep'); if (st) return guidePop(+st.dataset.gi, true);
    if (e.target.closest('.gpop')) return;
    const pre = e.target.closest('.cb[data-bi] pre.has-guide');
    if (pre && !String(window.getSelection() || '')) {                    // 드래그로 코드를 고를 때는 열지 않음
      const bi = +pre.parentElement.dataset.bi, { lh, top0 } = preMetrics(pre);
      const line = Math.floor((e.clientY - pre.getBoundingClientRect().top + pre.scrollTop - top0) / lh);
      const i = CODEGUIDE.findIndex(g => g.b === bi && line >= g.from && line <= g.to);
      if (i >= 0) return i === GPOP ? guidePopClose() : guidePop(i, false);
    }
    if (GPOP >= 0 && !e.target.closest('[data-hlc], [data-hl-word], [data-hlnav]')) guidePopClose();
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && GPOP >= 0) guidePopClose(); });
  window.addEventListener('resize', () => { if (CODEGUIDE.length && !sideCode.hidden) { const k = GPOP; guideDraw(); if (k >= 0) guidePop(k); } });

  let codeSeq = 0;                                                             // 늦게 끝난 이전 요청이 화면을 덮어쓰지 않게
  // 이 교시의 코드를 위에서 아래로 모두 — 제목(굵게) · 하는 일 · 코드 · 실행 결과. 줄 묶음 설명 · 개념 칩은 '자세히 ›'
  async function codeLessonAll(cur) {
    const my = ++codeSeq, ctx = await lessonCtx(cur.s, cur.d, cur.n), box = $('.clsn-all', sideCode);
    if (my !== codeSeq || !box || !ctx) return;
    if ((ctx.L.codes || []).length) {          // 노트북 과목: 노트에 단 '하는 일' 제목 그대로, 교안 코드 빠짐없이
      box.innerHTML = ctx.L.codes.map((c, j) => codeBox(c, j).replace(`<details class="cx" id="K${j}"`, `<details class="cx" id="R${j}"`)).join('');
      const h = box.previousElementSibling; if (h) h.textContent = h.textContent.replace(/코드 \d+개/, `코드 ${ctx.L.codes.length}개`);
      highlightIn(box); return;
    }
    box.innerHTML = (CODE_BY[cur.s + '|' + cur.d + '|' + cur.n] || []).map(r => {
      const t = ctx.L.topics[r[3]]; if (!t) return '';
      const sum = codeItem(r).replace(/^<button[^>]*>/, '').replace(/<\/button>$/, '');
      return `<details class="clsn"><summary class="citem">${sum}</summary><div class="clsn-b">${figsHtml(t, ctx)}${exampleBody(t)}<button type="button" class="btn sm clsn-more" data-code-open="${r[0]}|${r[1]}|${r[2]}|${r[3]}">자세히 · 줄 설명 ›</button></div></details>`;
    }).join('');
    highlightIn(box);
  }
  async function codeDetail() {
    const my = ++codeSeq, want = { s: CODE.s, d: CODE.d, n: CODE.n, tid: CODE.tid };
    sideCode.innerHTML = '<div class="dict-empty">불러오는 중…</div>';
    const ctx = await lessonCtx(want.s, want.d, want.n);
    if (my !== codeSeq) return;
    CODEHL = { key: '', marks: [], i: -1 };
    const t = ctx && ctx.L.topics[CODE.tid];
    if (!t) { sideCode.innerHTML = '<div class="dict-empty">코드를 찾지 못했습니다.</div>'; return; }
    const rows = CODE_BY[CODE.s + '|' + CODE.d + '|' + CODE.n] || [];
    const k = rows.findIndex(r => r[3] === CODE.tid);
    const pv = rows[k - 1], nx = rows[k + 1];
    const x = exInfo(t, ctx);
    const same = CX && CX.s === CODE.s && CX.d === CODE.d && CX.n === CODE.n;
    // 칩: 누르면 (같은 교시면) 용어 설명 패널 + 아래 코드에서 쓰인 곳 강조
    const cs = x.concepts.length ? x.concepts.map(c => { const cc = ctx.LK.byId[c];
        return `<button type="button" class="cchip ${cc.kind}" ${same ? `data-peek-c="${c}"` : ''} data-hlc="${c}" title="코드에서 쓰인 곳 강조${same ? ' · 용어 설명' : ''}">${esc(shortName(cc))}</button>`; }).join('')
      : x.calls.map(f => `<button type="button" class="callchip" data-hl-word="${esc(f)}" title="코드에서 쓰인 곳 강조">${esc(f)}()</button>`).join('');
    CODECTX = ctx;
    sideCode.innerHTML = `<div class="code-nav"><button type="button" class="btn sm" data-code-back>← 목록</button><a href="${href(CODE.s, CODE.d, CODE.n)}">${loc(CODE.s, CODE.d, CODE.n)}</a><span class="sp"></span>
        <button type="button" class="icon-btn sm" ${pv ? `data-code-open="${pv[0]}|${pv[1]}|${pv[2]}|${pv[3]}"` : 'disabled'} aria-label="이전 예제">‹</button><span class="cpos">${k + 1}/${rows.length}</span><button type="button" class="icon-btn sm" ${nx ? `data-code-open="${nx[0]}|${nx[1]}|${nx[2]}|${nx[3]}"` : 'disabled'} aria-label="다음 예제">›</button></div>
      <div class="code-head"><span class="xname">${x.name ? '📄 ' + esc(x.name) : esc(x.bare)}${x.files.length > 1 ? `<small> 외 ${x.files.length - 1}개</small>` : ''}</span>${x.num ? `<span class="tag">강의 ${esc(x.num)}</span>` : ''}</div>
      <dl class="xinfo">
        ${x.files.length > 1 ? `<div><dt>파일</dt><dd>${x.files.map(f => `<code>${esc(f)}</code>`).join(' ')}</dd></div>` : ''}
        <div><dt>무엇을 보나</dt><dd>${mdInline(x.purpose)}</dd></div>
        ${cs ? `<div><dt>${x.concepts.length ? '핵심 개념' : '주요 호출'}</dt><dd class="rel">${cs}</dd></div>` : ''}
        <div><dt>강의</dt><dd>${esc(t.title)}</dd></div></dl>
      ${figsHtml(t, ctx)}
      ${guideHtml(t)}
      ${exampleBody(t)}`;
    CODEGUIDE = t.guide || []; GPOP = -1;
    highlightIn(sideCode);
    if (CODEGUIDE.length) requestAnimationFrame(guideDraw);              // 글꼴·강조가 그려진 뒤 줄 높이를 잰다
    if (CODE.find) {                                                     // 코드 검색에서 왔으면 찾은 문자열을 강조하고 첫 위치로
      const dl = $('.xinfo', sideCode);
      if (dl) {
        dl.insertAdjacentHTML('afterbegin', `<div><dt>찾은 코드</dt><dd class="rel"><button type="button" class="callchip find" data-hl-word="${esc(CODE.find)}" title="다시 누르면 다음 위치">🔎 ${esc(CODE.find)}</button></dd></div>`);
        const line = CODE.line;
        requestAnimationFrame(() => {
          codeHl($('.callchip.find', sideCode));
          const i = line ? CODEHL.marks.findIndex(m => markLine(m) === line) : -1;   // 사전의 '강의 예제' 에서 왔으면 그 줄로
          if (i > 0) codeHlGo(i);
          else if (i < 0 && line) scrollToLine(line);                    // 낱말이 색칠 조각으로 나뉘어 못 찾으면 줄 내용으로
        });
      }
      CODE.find = ''; CODE.line = '';
    }
  }

  /* ---------- 홈 ---------- */
  function renderHome() {
    let h = `<div class="hero"><h1>노트 정리</h1><p>${SUBJ.map(S => esc(S.short)).join(' → ')}. 교시마다 <b>핵심 정리 · 강의 개념 · 예제 코드 · 연관 문제</b>를 한 곳에 모으고, 모르는 개념은 검색으로 처음 나온 곳까지 따라간다.</p></div><div class="cards">`;
    SUBJ.forEach((S, i) => {
      const ls = S.days.flatMap(d => d.lessons);
      const done = ls.filter(l => l.status === 'done').length;
      const nq = ls.reduce((a, l) => a + l.nq, 0), nex = ls.reduce((a, l) => a + l.nex, 0);
      h += `<a class="card sc-${S.id}" href="#/${S.id}"><div class="step">STEP ${i + 1} · ${esc(S.flow || '')}</div><h3>${esc(S.name)}</h3>
        <div class="bar"><i style="width:${ls.length ? (done / ls.length * 100).toFixed(0) : 0}%"></i></div>
        <div class="meta">정리 ${done}/${ls.length}교시 · ${S.days.length}일<br>예제 ${nex} · 문항 ${nq}</div></a>`;
    });
    h += `</div><div class="howto"><h3>이렇게 쓰면 된다</h3><ul>
      <li><b>검색</b>(<kbd>/</kbd>): 생소한 단어를 치면 <b>정의(용어 사전)</b>와 <b>처음 나온 교시</b>가 맨 위에 뜬다. 결과를 누르면 그 자리로 이동해 강조된다.</li>
      <li><b>교시 페이지</b> = ① 정리 노트(개념별 묶어 보기 가능) ② 강의 원문(읽은 것 체크) ③ 연관 문제. 오른쪽 <b>📖 사전</b> · <b>💻 코드</b> 패널을 본문과 나란히 띄워 둘 수 있다.</li>
      <li>아직 정리 전인 교시(<span class="dot"></span>)도 강의 개념·예제·문항은 미리 볼 수 있고 검색에도 걸린다. 정리를 마친 교시는 <span class="dot done"></span>.</li>
      <li><a href="#/terms">용어 사전</a> · <a href="#/funcs">함수·명령 사전</a>은 교시 노트에서 자동으로 모인다. <a href="#/quiz">퀴즈</a>는 오답을 이 브라우저에 기억한다.</li></ul></div>`;
    main.innerHTML = h;
  }

  /* ---------- 과목 개요 ---------- */
  function renderSubject(s) {
    const S = sById(s); if (!S) return notFound();
    let h = `<div class="page sc-${s}"><div class="crumb"><a href="#/">홈</a></div><h1>${esc(S.name)}</h1><p class="sub">${S.days.length}일 · ${S.days.reduce((a, d) => a + d.lessons.length, 0)}교시</p>`;
    S.days.forEach(D => {
      h += `<div class="group-h">Day ${D.n} — ${esc(D.title)}</div><div class="hits">`;
      D.lessons.forEach(L => {
        h += `<a class="hit" href="${href(s, D.n, L.n)}"><span class="dot ${L.status}"></span> <span class="hit-t">${L.n}교시 · ${esc(L.title)}</span>
          <span class="hit-loc">예제 ${L.nex} · 문항 ${L.nq}</span> <span class="tag ${L.status}">${L.status === 'done' ? '정리됨' : '정리 전'}</span></a>`;
      });
      h += '</div>';
    });
    main.innerHTML = h + '</div>';
  }

  /* ---------- 코드 블록 ---------- */
  const BLK_LABEL = { code: '코드', cmd: '빌드·실행', out: '출력·결과' };
  function codeBlock(b, bi) {
    const lang = b.kind === 'cmd' ? 'bash' : b.lang;
    if (b.run) return `<div class="cb out run"${bi !== undefined ? ` data-bi="${bi}"` : ''}><div class="cb-h"><span class="k out">▶ 실행하면</span>${b.run === 'assert' ? '<span class="cb-tag" title="실행하지 못해 교안 검증 코드의 기대값을 옮겼습니다">교안 기대값</span>' : '<span class="cb-tag run" title="정답 코드를 직접 실행한 출력 — 시간 · 속도 숫자는 컴퓨터마다 다릅니다">직접 실행</span>'}<button type="button" data-copy>복사</button></div><pre><code data-lang="text">${esc(b.text)}</code></pre></div>`;
    return `<div class="cb ${b.kind}"${bi !== undefined ? ` data-bi="${bi}"` : ''}><div class="cb-h"><span class="k ${b.kind}">${BLK_LABEL[b.kind]}</span>${b.file ? `<span class="cb-file">${esc(b.file)}</span>` : `<span>${esc(b.lang === 'text' ? '' : b.lang)}</span>`}<button type="button" data-copy>복사</button></div><pre><code data-lang="${esc(lang)}">${esc(b.text)}</code></pre></div>`;
  }
  function exampleBody(t) {
    // 블록 순서는 강의 원문의 [[BLOCK n]] 순서 (실행 결과 블록은 번호를 지키려고 목록 끝에 붙어 있다)
    const seq = [...(t.html || '').matchAll(/\[\[BLOCK (\d+)\]\]/g)].map(m => +m[1]);
    const order = [...new Set(seq.filter(i => t.blocks[i]))];
    t.blocks.forEach((_, i) => { if (!order.includes(i)) order.push(i); });
    const ix = order.map(i => [t.blocks[i], i]);
    const codes = ix.filter(([b]) => b.kind === 'code' || b.run);       // 정답 코드의 "▶ 실행하면" 은 코드 바로 아래
    const run = ix.filter(([b]) => b.kind !== 'code' && !b.run);
    let h = codes.map(([b, i]) => codeBlock(b, i)).join('');
    if (run.length) h += `<div class="runbox"><div class="rh">빌드·실행 / 결과</div>${run.map(([b, i]) => codeBlock(b, i)).join('')}</div>`;
    return h;
  }
  function lectureBody(t) {
    return t.html.replace(/\[\[BLOCK (\d+)\]\]/g, (_, i) => codeBlock(t.blocks[+i]));
  }

  /* ---------- 교시 페이지: 같은 개념끼리 연결 ----------
   * CX = 지금 보고 있는 교시 { s, d, n, L, LK }.  LK = WikiLink.build(L) (assets/concepts.js)
   * 칩(data-peek-c / data-peek-x)을 누르면 옆 패널에 그 개념/예제의 정의·핵심 내용·코드·문항을 모아 보여 준다. */
  let CX = null;
  const shortName = c => c.name.replace(/`/g, '').replace(/\s*[(（][^)）]*[)）]\s*/g, ' ').trim() || c.name;
  const cid = id => (CX.LK.alias[id] || id);
  function cChip(id, cls = '') {
    const c = CX.LK.byId[cid(id)]; if (!c) return '';
    return `<button type="button" class="cchip ${c.kind} ${cls}" data-peek-c="${c.id}" title="${esc(c.name)} — 관련 내용 모아 보기">${esc(shortName(c))}</button>`;
  }
  /* 예제 하나의 이름표: 원본 파일명 · 무엇을 보는 코드인지 · 핵심 개념
   *   이름   강의 코드 첫 줄 주석/앞 본문/빌드 명령 (lecture_parse) → 노트 "예제 코드가 하는 일" 표의 파일명
   *   목적   노트 표의 "하는 일" → 강의 코드 첫 줄 주석의 설명 → 강의 제목
   *   개념   노트의 용어·함수 중 이 예제에 나오는 것 / 노트가 없으면 코드에서 부르는 주요 함수 */
  const CALL_SKIP = new Set(['if', 'for', 'while', 'switch', 'return', 'sizeof', 'main', 'printf', 'defined', 'setup', 'loop']);
  function codeCalls(t) {
    const code = t.blocks.filter(b => b.kind === 'code').map(b => b.text).join('\n');
    const defs = new Set([...code.matchAll(/^[\w \t*]*?\b([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{/gm)].map(m => m[1]));
    const cnt = {};
    for (const m of code.matchAll(/\b([A-Za-z_]\w{2,})\s*\(/g)) { const f = m[1]; if (!CALL_SKIP.has(f) && !defs.has(f)) cnt[f] = (cnt[f] || 0) + 1; }
    return Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a]).slice(0, 6);
  }
  function exInfo(t, ctx = CX) {
    const r = ctx && ctx.LK ? rowOf(t.id, ctx.LK) : null;
    const rowFile = r ? (window.WikiLink.stripMd(r.cells[0] || '').match(/[\w./-]+\.(?:c|h|py|sh|ino|cpp)\b/) || [])[0] : null;
    const files = t.files && t.files.length ? t.files : (rowFile ? [rowFile.split('/').pop()] : []);
    const num = (t.title.match(/^(\d+-\d+)\./) || t.title.match(/예제\s*(\d+-\d+)/) || [])[1] || '';
    const bare = t.title.replace(/^\d+-\d+\.\s*/, '').replace(/^예제\s*[\d-]+\s*[·—-]\s*/, '').trim();
    const purpose = r && r.cells[1] ? r.cells[1] : (t.desc || bare);
    const LKx = ctx && ctx.LK;
    let cs = LKx ? (LKx.topicConcepts[t.id] || []).filter(x => LKx.byId[x]) : [];
    cs = cs.sort((a, b) => (LKx.byId[b].examples.includes(t.id) ? 1 : 0) - (LKx.byId[a].examples.includes(t.id) ? 1 : 0)).slice(0, 6);
    return { files, name: files[0] || '', num, bare, purpose, concepts: cs, calls: cs.length ? [] : codeCalls(t) };
  }
  function exHead(t) {
    const x = exInfo(t);
    const name = x.name ? `<span class="xname">📄 ${esc(x.name)}${x.files.length > 1 ? `<small> 외 ${x.files.length - 1}개</small>` : ''}</span>` : `<span class="xname nofile">${esc(x.bare)}</span>`;
    return `${name}<span class="xmeta">${x.num ? `<span class="tag">강의 ${esc(x.num)}</span>` : ''}</span><span class="xpurpose">${mdInline(x.purpose)}</span>`;
  }
  function exInfoBox(t) {
    const x = exInfo(t);
    const cs = x.concepts.length ? x.concepts.map(c => cChip(c)).join('') : x.calls.map(f => `<a class="callchip" href="#/search?q=${encodeURIComponent(f)}">${esc(f)}()</a>`).join('');
    return `<dl class="xinfo">
      ${x.files.length > 1 ? `<div><dt>파일</dt><dd>${x.files.map(f => `<code>${esc(f)}</code>`).join(' ')}</dd></div>` : ''}
      <div><dt>무엇을 보나</dt><dd>${mdInline(x.purpose)}</dd></div>
      ${cs ? `<div><dt>${x.concepts.length ? '핵심 개념' : '주요 호출'}</dt><dd class="rel">${cs}</dd></div>` : ''}
      <div><dt>강의</dt><dd>${esc(t.title)}</dd></div></dl>`;
  }
  function exLabel(t) { const x = exInfo(t); if (x.name) return x.name; const m = t.title.match(/예제\s*([\d-]+)/); return m ? '예제 ' + m[1] : t.title.replace(/^\d+-\d+\.\s*/, '').slice(0, 16); }
  function exChip(tid) { const t = CX.L.topics[tid]; return t ? `<button type="button" class="xchip" data-peek-x="${tid}" title="${esc(t.title)}">▶ ${esc(exLabel(t))}</button>` : ''; }
  // 개념 블록 오른쪽 위의 "코드) 04_affinity.c" 버튼 → 오른쪽 💻 코드 패널에 그 예제
  function codeBtns(tids) {
    const ts = [...new Set(tids)].map(id => CX.L.topics[id]).filter(Boolean);
    return ts.length ? `<span class="cbtns">${ts.map(t => `<button type="button" class="cbtn" data-peek-x="${t.id}" title="${esc(t.title)} — 오른쪽 코드 패널에서 보기"><b>코드)</b> ${esc(exLabel(t))}</button>`).join('')}</span>` : '';
  }
  /* 함수·명령 상세 (summary/.src/api_detail.json): 역할 · 인자별 뜻 · 동작 · 반환 · 준비 */
  // 출처: 직접 만든 함수 ↔ 라이브러리 (모듈을 import 해도 '직접 만든' 함수는 없다는 것을 바로 보이게)
  const originTag = o => o === '직접 만듦' ? `<span class="dp-o own" title="강의 노트북에서 def · class 로 직접 만든 것 — 라이브러리를 import 해도 없다">✍️ 직접 만듦</span>`
    : `<span class="dp-o lib" title="${esc(o)} 가 제공 — import 하면 바로 쓸 수 있다">📦 ${esc(o)}</span>`;
  const KIND_CLS = { '클래스': 'cls', '메서드': 'mth', '속성': 'att', '인자 · 옵션': 'arg', '상수': 'con', '상수 · 매크로': 'con', '명령': 'cmd' };
  const sigCode = sig => sig ? `<code class="fsig">${esc(String(sig).replace(/`\s*·\s*`/g, '\n').replace(/`|\*\*/g, ''))}</code>` : '';
  // 'A → B — 설명' 이면 설명은 다음 줄 일반 글씨로
  const ioHtml = f => { const i = f.indexOf(' — '); const h = i < 0 ? f : f.slice(0, i); return `<div class="${/→/.test(h) ? 'apid-io' : 'apid-iot'}">${mdInline(h)}</div>` + (i < 0 ? '' : `<div class="apid-ion">${mdInline(f.slice(i + 3))}</div>`); };
  function detailHtml(det, noRole, sig) {
    det = det || {};
    const args = (det.args || []).length ? `<ul class="apid-args">${det.args.map(a => `<li><code>${esc(a[0])}</code><span>${mdInline(a[1])}</span></li>`).join('')}</ul>` : '';
    const sec = (k, v) => v ? `<div class="apid-k">${k}</div>${v}` : '';
    const box = s => s ? `<div class="apid-box">${s}</div>` : '';   // 같은 성격끼리 한 상자: 쓰는 법 · 입출력 · 핵심
    const desc = (det.desc || []).length ? `<ul class="apid-desc">${det.desc.map(x => `<li>${mdInline(x)}</li>`).join('')}</ul>` : '';
    const body = (noRole || !det.role ? '' : `<div class="drole">${esc(det.role)}</div>`)
      + box(sec('기본형', sigCode(sig) + args) + sec('준비', det.hdr && `<div class="apid-hdr">${mdInline(det.hdr)}</div>`))
      + box(sec('입력 → 출력', det.flow && ioHtml(det.flow)) + sec('반환', det.ret && `<div>${mdInline(det.ret)}</div>`))
      + box(sec('핵심', desc));
    return body ? `<div class="apid">${body}</div>` : '';
  }
  /* 강의 교안에서 이 함수가 실제로 쓰인 한 줄 (빌드가 고름: [day, 교시, 토픽 id, 줄, 토픽 제목, 강조할 낱말])
   * 버튼을 누르면 오른쪽 💻 코드 패널에 그 예제를 열고, 그 줄의 함수 이름으로 이동한다 */
  function exHtml(s, ex) {
    if (!s || !ex) return '';
    return `<div class="apid-k">강의 예제</div><div class="apid-ex"><code>${esc(ex[3].replace(/\s{3,}#/, '  #'))}</code><button type="button" class="exlink" data-code-open="${s}|${ex[0]}|${ex[1]}|${ex[2]}" data-code-find="${esc(ex[5] || '')}" data-code-line="${esc(ex[3])}" title="${esc(ex[4])} — 오른쪽 코드 패널에서 보기">${loc(s, ex[0], ex[1])} ▶</button></div>`;
  }
  /* 함수·명령 한 줄: 이름 + 역할만 (기본형 · 인자 · 동작은 이름을 누르면 옆 패널에) */
  function fnRole(use, det) { return det && det.role ? `<span class="frole">${esc(det.role)}</span>` : `<span class="frole">${mdInline(use || '')}</span>`; }

  function countBtn(c) {
    const parts = [c.bullets.length && `핵심 ${c.bullets.length}`, c.usage.length && `사용형태 ${c.usage.length}`, c.examples.length && `예제 ${c.examples.length}`, c.quiz.length && `문항 ${c.quiz.length}`].filter(Boolean);
    return parts.length ? `<button type="button" class="cnt" data-peek-c="${c.id}">${parts.join(' · ')} ›</button>` : '';
  }
  /* 핵심 내용 글머리 한 개를 읽기 좋게: 머리말 강조 · ①② 줄바꿈 · " — " 뒤 설명은 ↳ 다음 줄
   *   "**핸들러 작성 규칙 3가지**: ① A ② B ③ C — 이유"  →  [머리말] / ① A / ② B / ③ C / ↳ 이유
   * 코드(`…`) 안의 ①·—·: 는 건드리지 않는다. 둘째 줄부터(하위 글머리 등)는 그대로 markdown. */
  const CIRC_RE = /[①②③④⑤⑥⑦⑧⑨⑩]/;
  function bulletBody(src) {
    const nl = src.indexOf('\n');
    let first = nl < 0 ? src : src.slice(0, nl); const tail = nl < 0 ? '' : src.slice(nl + 1);
    const codes = [];
    first = first.replace(/`[^`]*`/g, m => `\u0001${codes.push(m) - 1}\u0001`);
    const back = t => t.replace(/\u0001(\d+)\u0001/g, (_, i) => codes[+i]);
    let lead = '';
    // 굵은 머리말: "**제목**: …" 은 항상, "**제목** …" 은 뒤가 조사(를·이·은…)로 이어지는 문장이 아닐 때만
    const kv = first.match(/^\*\*([^*]+?)\*\*\s*→\s*([\s\S]*)$/);     // "**실패하면** → NULL …" : 키워드 → 결과 (한 줄)
    if (kv) {
      const rest = kv[2].split(/\s+—\s+/);
      return `<div class="b-body kv"><div class="b-line"><span class="b-key">${mdInline(back(kv[1]))}</span><span class="b-arr">→</span>${mdInline(back(rest[0]))}</div>` +
        rest.slice(1).map(x => `<div class="b-line sub"><span class="arr">↳</span> ${mdInline(back(x))}</div>`).join('') + '</div>' + (tail.trim() ? md(tail) : '');
    }
    let m = first.match(/^\*\*([^*]+?)\*\*\s*[:：]\s*/) || first.match(/^\*\*([^*]+?)\*\*\s+(?!(?:을|를|이|가|은|는|의|에|에서|로|으로|와|과|도|만|이다|다|라|하면|하고|해서)(?=[\s.,)]|$))/);
    if (m && !first.slice(m[0].length).trim()) m = null;              // 굵은 글씨만 있는 줄은 그대로
    if (m) { lead = m[1]; first = first.slice(m[0].length); }
    else if ((m = first.match(/^([^\s:*\u0001][^:\u0001]{0,22}?)\s*:\s+/)) && !/[.。]/.test(m[1])) { lead = m[1]; first = first.slice(m[0].length); }
    // ①② 가 두 개 이상이면 번호마다 줄 바꿈, " — " 뒤는 ↳ 줄
    let parts = [first];
    // 괄호 밖, 줄 처음이나 띄어쓰기 뒤의 ①② 만 항목 번호로 본다 ("(…①이 유지되도록)" 같은 참조는 그대로)
    const cuts = []; let depth = 0;
    for (let i = 0; i < first.length; i++) {
      const ch = first[i];
      if (ch === '(' || ch === '（') depth++; else if ((ch === ')' || ch === '）') && depth) depth--;
      else if (!depth && CIRC_RE.test(ch) && (i === 0 || /\s/.test(first[i - 1]))) cuts.push(i);
    }
    if (cuts.length >= 2) parts = [first.slice(0, cuts[0]), ...cuts.map((c, k) => first.slice(c, cuts[k + 1]))].filter(x => x.trim());
    const lines = [];
    parts.forEach(pt => {
      const seg = pt.split(/\s+—\s+/);
      lines.push({ t: seg[0], cls: CIRC_RE.test(pt.trim()[0]) ? 'num' : '' });
      seg.slice(1).forEach(x => lines.push({ t: x, cls: 'sub' }));
    });
    let h = lead ? `<div class="b-lead">${mdInline(back(lead))}</div>` : '';
    h += lines.filter(l => l.t.trim()).map(l => `<div class="b-line ${l.cls}">${l.cls === 'sub' ? '<span class="arr">↳</span> ' : ''}${mdInline(back(l.t.trim()))}</div>`).join('');
    return `<div class="b-body${lead ? ' has-lead' : ''}">${h}</div>` + (tail.trim() ? md(tail) : '');
  }
  function bulletLi(b, skip, bare, noEx) {
    if (bare) return `<li id="${b.id}">${bulletBody(b.md)}</li>`;            // 레퍼런스 카드: 칩 없이 내용만
    const cs = b.concepts.slice().sort((x, y) => (x === b.primary ? -1 : y === b.primary ? 1 : 0)).filter(x => x !== skip).slice(0, 4);
    const rel = cs.map(x => cChip(x)).join('') + (noEx ? '' : b.examples.map(exChip).join(''));   // 카드 안에선 코드 버튼이 머리에 있으니 생략
    return `<li id="${b.id}">${bulletBody(b.md)}${rel ? `<div class="rel">${rel}</div>` : ''}</li>`;
  }
  const moreBox = mdText => `<details class="cg-more"><summary>자세히 · 왜 그런지</summary><div class="in">${md(mdText)}</div></details>`;
  function coreHtml(sec) {
    let h = '', open = false;
    sec.blocks.forEach(b => {
      if (b.bullet) { if (!open) { h += '<ul class="core-list">'; open = true; } h += bulletLi(b); return; }
      if (open) { h += '</ul>'; open = false; }
      if (b.head !== undefined) h += `<h4 class="cg-h" id="g${sec.si}-${b.g}">${mdInline(b.head)}</h4>`;
      else if (b.sum !== undefined) h += `<p class="cg-sum">${mdInline(b.sum)}</p>`;
      else if (b.more !== undefined) h += moreBox(b.more);
      else h += md(b.md);
    });
    return h + (open ? '</ul>' : '');
  }
  function examplesTable(sec) {
    if (!sec.rows.length) return md(sec.rest);
    const head = sec.head ? sec.head.cells : ['예제', '하는 일'];
    return `<table class="ex-tab"><thead><tr>${head.map(c => `<th>${mdInline(c)}</th>`).join('')}</tr></thead><tbody>` +
      sec.rows.map(r => `<tr>${r.cells.map((c, i) => `<td>${i === 0 && r.topic !== null ? `<button type="button" class="xrow" data-peek-x="${r.topic}" title="예제 코드 옆에 펼치기">${mdInline(c)} <span>▶</span></button>` : mdInline(c)}</td>`).join('')}</tr>`).join('') +
      '</tbody></table>' + md(sec.rest);
  }
  function noteSection(s, si, L) {
    const LS = CX.LK.sections[si] || {};
    const cls = s.key === 'overview' ? 'nsec overview' : 'nsec';
    let body = '';
    if (s.key === 'kw') {
      body = '<div class="kw">' + L.keywords.map(k => `<a href="#/search?q=${encodeURIComponent(k)}">${esc(k)}</a>`).join('') + '</div>';
    } else if (s.key === 'terms' && s.tn) {
      body = '<dl class="terms">' + L.terms.slice(s.t0, s.t0 + s.tn).map((t, i) => {
        const c = CX.LK.byId['t' + (s.t0 + i)];
        return `<div id="t${s.t0 + i}"><dt>${mdInline(t.name)}</dt><dd>${mdInline(t.def)}${c && c.sig ? `<div class="sig">${mdInline(c.sig)}</div>` : ''}${c ? countBtn(c) : ''}</dd></div>`;
      }).join('') + '</dl>' + md(s.rest);
    } else if (s.key === 'funcs' && s.fn) {
      body = '<table class="ftab"><thead><tr><th>이름</th><th>역할</th></tr></thead><tbody>' +
        L.funcs.slice(s.f0, s.f0 + s.fn).map((f, i) => {
          const id = 'f' + (s.f0 + i);
          return `<tr id="${id}"><td class="fcell"><button type="button" class="fname" data-peek-c="${cid(id)}">${esc(f.name)}</button></td><td>${fnRole(f.use, f.detail)}</td></tr>`;
        }).join('') + '</tbody></table>' + md(s.rest);
    } else if (s.key === 'core' && LS.blocks) body = coreHtml(LS);
    else if (s.key === 'examples' && LS.rows) body = examplesTable(LS);
    else body = md(s.md);
    const id = s.key === 'kw' ? 's-kw' : 's' + si;
    return `<section class="${cls}" id="${id}">${s.label ? `<h3>${mdInline(s.label)}</h3>` : ''}${body}</section>`;
  }

  // 개념별 묶어 보기: 핵심 용어·새 함수·핵심 내용을 개념 카드로 재배치 (카드 = 정의 + 그 개념의 글머리 + 사용형태 + 예제 코드)
  // 큰 개념 카드 (노트에 "#### 큰 개념" 이 있는 교시)
  // 모양 고정: 제목 → 한 줄 정의 → 핵심 → 관련 함수·용어 → 사용형태 → ⚠ 함정 → 예제 칩 → 자세히(접힘)
  function groupCards(groups) {
    const { L, LK } = CX;
    // 용어·함수는 처음 언급된 큰 개념 한 곳에만 붙인다 (카드마다 중복되지 않게)
    // 가장 많이 언급된 큰 개념 한 곳 (같으면 먼저 나온 쪽)
    const cnt = {};
    groups.forEach((g, gi) => g.bullets.forEach(b => b.concepts.forEach(c => { (cnt[c] = cnt[c] || {})[gi] = (cnt[c][gi] || 0) + 1; })));
    const home = {};
    Object.entries(cnt).forEach(([c, m]) => {
      const keys = (LK.byId[c] ? LK.byId[c].keys : []).map(k => k.toLowerCase());
      // 제목에 이름이 있는 카드가 우선, 그중(없으면 전체 중) 가장 많이 언급된 카드
      const titled = groups.map((g, gi) => gi).filter(gi => keys.some(k => groups[gi].title.replace(/`/g, '').toLowerCase().includes(k)));
      const pool = titled.length ? titled : Object.keys(m).map(Number);
      home[c] = pool.sort((a, b) => (m[b] || 0) - (m[a] || 0) || a - b)[0];
    });
    // 글머리에 언급이 없으면 카드의 제목 · 정의 · 표 · 자세히에서 이름을 찾아 배정
    // 노트가 줄여 쓴 이름도 찾는다: pthread_cond_wait → cond_wait, sudo systemctl enable --now x → systemctl enable
    const gtext = groups.map(g => [g.title, g.sum, ...(g.plain || []), g.more, ...g.bullets.map(b => b.md)].join('\n').replace(/`|\*\*/g, '').toLowerCase());
    const shortKeys = c => {
      const out = new Set((c.keys || []).map(k => k.toLowerCase()).filter(k => k.length >= 2));
      String(c.name || '').toLowerCase().split(/\s*\/\s*|\s*·\s*/).forEach(part => {
        const w = part.replace(/^sudo\s+/, '').trim(); if (!w) return;
        const id = (w.match(/^[a-z_][\w.]*/) || [''])[0];
        if (id.length >= 3) out.add(id);
        const seg = id.split('_'); if (seg.length >= 3) out.add(seg.slice(1).join('_'));   // 접두어(pthread_·gpiod_ …) 뺀 것
        const words = w.split(/\s+/).filter(x => !/^-/.test(x)); if (words.length >= 2) out.add(words.slice(0, 2).join(' '));
      });
      return [...out].filter(k => k.length >= 3);
    };
    LK.concepts.forEach(c => {
      if (home[c.id] !== undefined || !(c.kind === 'func' || c.kind === 'term' || c.sig)) return;
      const keys = shortKeys(c);
      const scores = gtext.map(t => keys.reduce((n, k) => n + (t.includes(k) ? k.length : 0), 0));
      const best = Math.max(...scores);
      if (best > 0) home[c.id] = scores.indexOf(best);
    });
    const fnList = fs => fs.length ? `<div class="gsec"><div class="gsec-h">함수·명령</div>${fs.map(c => `<div class="gfn"><button type="button" class="fname" data-peek-c="${c.id}">${esc(c.name)}</button><div>${fnRole(c.def, c.detail)}</div></div>`).join('')}</div>` : '';
    const termList = ts => ts.length ? `<div class="gsec"><div class="gsec-h">용어</div><dl class="gterms">${ts.map(c => `<div><dt><button type="button" class="cchip" data-peek-c="${c.id}">${esc(shortName(c))}</button></dt><dd>${mdInline(c.def)}</dd></div>`).join('')}</dl></div>` : '';
    const isFn = c => c.sig || c.kind === 'func';
    let h = groups.map((g, gi) => {
      const cs = LK.concepts.filter(c => home[c.id] === gi);
      const normal = g.bullets.filter(b => !/^⚠/.test(b.md.trim())), traps = g.bullets.filter(b => /^⚠/.test(b.md.trim()));
      const funcs = cs.filter(isFn), terms = cs.filter(c => !isFn(c) && c.kind === 'term');
      const usage = [...new Set(cs.flatMap(c => c.usage.map(u => u.line)))];
      const exs = [...new Set([...g.bullets.flatMap(b => b.examples), ...cs.flatMap(c => c.examples)])];
      return `<section class="ccard gcard" id="gc${gi}"><div class="ccard-h"><h3>${mdInline(g.title)}</h3>${codeBtns(exs)}</div>
        ${g.sum ? `<p class="cg-sum">${mdInline(g.sum)}</p>` : ''}
        ${(g.plain || []).map(m => `<div class="gplain">${md(m)}</div>`).join('')}
        ${normal.length ? `<ul class="core-list">${normal.map(b => bulletLi(b, null, true)).join('')}</ul>` : ''}
        ${fnList(funcs)}
        ${termList(terms)}
        ${usage.length ? `<div class="gsec"><div class="gsec-h">사용형태</div><pre><code data-lang="${esc((cs.find(c => c.usage.length) || { usage: [{ lang: 'c' }] }).usage[0].lang)}">${esc(usage.join('\n'))}</code></pre></div>` : ''}
        ${traps.length ? `<div class="gsec trap"><div class="gsec-h">⚠ 함정</div><ul class="core-list">${traps.map(b => bulletLi(Object.assign({}, b, { md: b.md.replace(/^\s*⚠\s*/, '') }), null, true)).join('')}</ul></div>` : ''}
        ${g.more ? moreBox(g.more) : ''}</section>`;
    }).join('');
    const rest = LK.concepts.filter(c => home[c.id] === undefined && (c.kind === 'term' || isFn(c)));
    if (rest.length) h += `<section class="ccard gcard loose"><div class="ccard-h"><h3>그 밖의 함수·명령 · 용어</h3></div>${fnList(rest.filter(isFn))}${termList(rest.filter(c => !isFn(c)))}</section>`;
    return h;
  }
  function conceptCards() {
    const { L, LK } = CX;
    const gs = LK.sections.filter(x => x.groups && x.groups.length).flatMap(x => x.groups);
    if (gs.length) return groupCards(gs);
    const bullets = LK.sections.filter(x => x.blocks).flatMap(x => x.blocks.filter(b => b.bullet));
    const own = {}; const loose = [];
    bullets.forEach((b, i) => { if (b.primary) (own[b.primary] = own[b.primary] || []).push(Object.assign({ i }, b)); else loose.push(b); });
    const first = c => (own[c.id] ? own[c.id][0].i : 1e3 + LK.concepts.indexOf(c));
    const list = LK.concepts.filter(c => c.kind === 'term' || own[c.id] || c.examples.length).sort((a, b) => first(a) - first(b));
    let h = list.map(c => {
      const bs = own[c.id] || [];
      const usage = c.usage.length ? `<pre><code data-lang="${esc(c.usage[0].lang)}">${esc(c.usage.map(u => u.line).join('\n'))}</code></pre>` : '';
      const more = [...c.bullets.filter(id => !bs.some(b => b.id === id)).map(id => `<button type="button" class="cnt" data-go="${id}">다른 글머리에서도 언급 ↗</button>`).slice(0, 1),
        c.quiz.length ? `<button type="button" class="cnt" data-peek-c="${c.id}">문항 ${c.quiz.length} ›</button>` : ''].join('');
      return `<section class="ccard" id="${c.id}"><div class="ccard-h"><h3>${esc(c.name)} <span class="tag">${c.kind === 'term' ? '용어' : '함수·명령'}</span></h3>${codeBtns(c.examples)}</div>
        <div class="cdef">${mdInline(c.def || '')}${c.sig ? `<div class="sig">${mdInline(c.sig)}</div>` : ''}</div>
        ${bs.length ? `<ul class="core-list">${bs.map(b => bulletLi(b, c.id, false, true)).join('')}</ul>` : ''}${usage}${more ? `<div class="rel">${more}</div>` : ''}</section>`;
    }).join('');
    if (loose.length) h += `<section class="ccard loose"><h3>그 밖의 핵심 내용</h3><ul class="core-list">${loose.map(b => bulletLi(b)).join('')}</ul></section>`;
    return h;
  }
  /* ---------- 상세 학습의 코드 블록 (.ipynb 과목) ----------
   * 노트 상세 학습의 <<CODE 키 | 제목>> 자리에 교안 코드(정답을 채운 코드 · 실행 결과 · 💡 해설)를 접힌 블록으로.
   * 마커가 없는 코드는 교시 끝 "이 교시의 다른 강의 코드" 에 모두 모은다 — 교안 코드가 빠지지 않게.
   * 블록 안: 함수 이름(점선 밑줄)을 누르면 함수 설명, 색칠된 줄(🧭)을 누르면 그 부분 설명 — 둘 다 그 줄 바로 아래 작은 상자. */
  const cxTitle = s => { const i = String(s).indexOf(' — '); return i < 0 ? `<b>${esc(s)}</b>` : `<b>${esc(s.slice(0, i))}</b><small>${esc(s.slice(i + 3))}</small>`; };
  // 앞에서 만든 것: 같은 Day 의 앞 코드에서 만든 이름 (빌드가 계산: [이름, 교시, 코드 번호, 만든 줄])
  function depsHtml(c) {
    if (!(c.deps || []).length || !CX) return '';
    const by = {}; c.deps.forEach(x => (by[x[1]] = by[x[1]] || []).push(x));
    const rows = Object.keys(by).sort((a, b) => a - b).map(n => `<div class="dep-r"><span class="dep-w">${+n === CX.n ? '이 교시 앞 코드' : n + '교시'}</span><span>${by[n].map(x =>
      `<a class="dep" href="${href(CX.s, CX.d, x[1], 'K' + x[2])}" title="${esc(x[3])}">${esc(x[0])}</a>`).join('')}</span></div>`).join('');
    return `<div class="deps"><div class="dep-h">🔗 앞에서 만든 것 <small>이 코드가 새로 만들지 않고 가져다 쓰는 이름 · 마우스를 올리면 만든 줄, 누르면 그 코드로</small></div>${rows}</div>`;
  }
  function codeBox(c, j) {
    const n = c.code.replace(/\n+$/, '').split('\n').length;
    const g = c.guide || [];
    const outs = (c.outs || []).map(o => codeBlock({ kind: 'out', lang: 'text', text: o.text, run: o.run || undefined })).join('');
    return `<details class="cx" id="K${j}" data-ci="${j}"><summary><span class="cx-ic" aria-hidden="true">💻</span><span class="cx-t">${cxTitle(c.t)}</span>`
      + `<span class="cx-meta">${g.length ? `<span class="cx-g" title="색칠된 줄을 누르면 설명">🧭 ${g.length}</span>` : ''}${n}줄 · ${c.from === 'md' ? '강의 글' : '강의 ' + esc(c.k)}</span></summary>`
      + `<div class="cx-in">${depsHtml(c)}${c.q ? `<p class="cx-q"><b>문제</b> ${mdInline(c.q)}</p>` : ''}`
      + (c.qp === 'solved' ? `<p class="cx-own" title="QP 교안의 정답은 강사 잠금 코드로 잠겨 있어, 직접 작성한 풀이를 교안의 확인 셀(assert)로 실행해 확인했습니다">✍️ 직접 작성한 풀이 · 교안 확인 셀 통과 (공식 정답 아님)</p>` : c.qp === 'todo' ? `<p class="cx-own">✍️ 아직 풀이가 없어 빈칸(TODO) 그대로</p>` : '')
      + `<div class="cb code cx-cb"><div class="cb-h"><span class="k code">코드</span><span class="cx-hint">${g.length ? '색칠된 줄 · ' : ''}점선 함수 이름을 누르면 설명</span><button type="button" data-copy>복사</button></div><pre${g.length ? ' class="has-guide"' : ''}><code data-lang="${esc(c.lang)}"${(c.deps || []).length ? ` data-deps="${esc(JSON.stringify(c.deps.map(x => [x[0], x[1], x[3]])))}"` : ''}>${esc(c.code.replace(/\n+$/, ''))}</code></pre></div>`
      + outs + (c.expl ? `<div class="cx-expl"><b>💡 ${c.qp ? '강사님 힌트' : '해설'}</b>${md(c.expl)}</div>` : '') + `</div></details>`;
  }
  function studyWithCode(text, L) {
    const used = new Set(), slots = [];
    const src = text.replace(/^<<CODE\s+([\w-]+(?: \d+)?)\s*(?:\|[^>\n]*)?>>\s*$/gm, (m, k) => {
      const j = L.codes.findIndex(c => c.k === k); if (j < 0) return '';
      used.add(j); slots.push(j); return `\n\nCODESLOT${slots.length - 1}\n\n`;
    });
    let h = md(src).replace(/<p>CODESLOT(\d+)<\/p>/g, (_, i) => codeBox(L.codes[slots[+i]], slots[+i]));
    const rest = L.codes.map((c, j) => used.has(j) ? '' : codeBox(c, j)).join('');
    if (rest) h += `<h4 class="cx-rest">이 교시의 다른 강의 코드 <small>본문에 붙지 않은 교안 코드도 빠짐없이</small></h4>${rest}`;
    return h;
  }
  // 함수 이름 → 함수 사전 상세 (지금 과목 먼저, 그다음 노트북 과목들). 'nn.Conv2d()' → 'nn.Conv2d'
  let FNMAP = null;
  const fnKey = name => name.replace(/`/g, '').replace(/\(.*$/, '').trim();
  function fnMap(s) {
    if (FNMAP && FNMAP.s === s) return FNMAP;
    const order = [s, 'vb', 'nn', 'ot', 'qp', 'ye', 'ys', 'ms'].filter((x, i, a) => a.indexOf(x) === i);
    const full = new Map(), last = new Map();
    order.forEach(sid => IDX.funcs.forEach(r => {
      if (r[0] !== sid) return;
      const key = fnKey(r[3]); if (!/^[A-Za-z_][\w.]*$/.test(key)) return;
      const e = { s: r[0], d: r[1], n: r[2], name: r[3], sig: r[4], use: r[5], det: r[7] };
      if (!full.has(key)) full.set(key, e);
      const lk = key.split('.').pop(); if (key.includes('.') && !last.has(lk)) last.set(lk, e);
    }));
    return (FNMAP = { s, full, last });
  }
  function fnFind(tok, M) {
    const parts = tok.split('.');
    for (let i = 0; i < parts.length; i++) { const k = parts.slice(i).join('.'); if (M.full.has(k) && (i === 0 || k.includes('.'))) return M.full.get(k); }
    return parts.length > 1 ? M.last.get(parts[parts.length - 1]) : null;    // x.mean( → Tensor.mean()
  }
  function cxDecorate(root) {
    if (!CX || !(CX.L.codes || []).length) return;
    const M = fnMap(CX.s);
    $$('.cx pre code', root).forEach(code => {
      if (code.dataset.fn) return; code.dataset.fn = 1;
      const tw = document.createTreeWalker(code, NodeFilter.SHOW_TEXT), nodes = [];
      while (tw.nextNode()) nodes.push(tw.currentNode);
      nodes.forEach(nd => {
        if (nd.parentElement.closest('.hljs-comment, .hljs-string')) return;
        const tx = nd.nodeValue, re = /[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?=\s*\()/g; let m, i = 0, frag = null;
        while ((m = re.exec(tx))) {
          const e = fnFind(m[0], M); if (!e) continue;
          frag = frag || document.createDocumentFragment();
          frag.appendChild(document.createTextNode(tx.slice(i, m.index)));
          const sp = document.createElement('span'); sp.className = 'fnk'; sp.dataset.fk = e.name; sp.textContent = m[0];
          frag.appendChild(sp); i = m.index + m[0].length;
        }
        if (frag) { frag.appendChild(document.createTextNode(tx.slice(i))); nd.parentNode.replaceChild(frag, nd); }
      });
    });
  }
  function cxBands(box) {
    const pre = $('pre.has-guide', box); if (!pre || !box.open) return;
    $$('.gband', pre).forEach(x => x.remove());
    const c = CX.L.codes[+box.dataset.ci], { lh, top0 } = preMetrics(pre);
    (c.guide || []).forEach((g, i) => {
      const band = document.createElement('div');
      band.className = `gband g${i % 2}`; band.dataset.gi = i;
      band.style.top = (top0 + g.from * lh) + 'px'; band.style.height = ((g.to - g.from + 1) * lh) + 'px'; band.style.width = pre.scrollWidth + 'px';
      band.innerHTML = `<span class="gnum">${i + 1}</span>`; pre.appendChild(band);
    });
  }
  function cxPopClose(root) { $$('.cxpop', root || main).forEach(x => x.remove()); $$('.cx .gband.on', root || main).forEach(x => x.classList.remove('on')); }
  function cxPop(box, line, html) {
    cxPopClose(box);
    const pre = $('pre', box), { lh, top0 } = preMetrics(pre), inn = $('.cx-in', box);
    const pop = document.createElement('div'); pop.className = 'gpop cxpop'; pop.setAttribute('role', 'dialog');
    pop.innerHTML = html;
    pop.style.top = (pre.getBoundingClientRect().top - inn.getBoundingClientRect().top + top0 + (line + 1) * lh + 6) + 'px';
    inn.appendChild(pop);
  }
  function cxGuide(box, i) {
    const c = CX.L.codes[+box.dataset.ci], g = (c.guide || [])[i]; if (!g) return cxPopClose(box);
    cxPop(box, g.to, `<div class="gpop-h"><b>🧭 ${i + 1}. ${esc(g.t)}</b><span class="gl">${g.from + 1}${g.to > g.from ? '–' + (g.to + 1) : ''}줄</span><span class="sp"></span>`
      + `<button type="button" class="icon-btn sm" data-cxg="${i - 1}" aria-label="이전" ${i ? '' : 'disabled'}>‹</button><span class="gpos">${i + 1}/${c.guide.length}</span>`
      + `<button type="button" class="icon-btn sm" data-cxg="${i + 1}" aria-label="다음" ${i < c.guide.length - 1 ? '' : 'disabled'}>›</button><button type="button" class="icon-btn sm" data-cxg="x" aria-label="닫기">✕</button></div>`
      + gDesc(g.d));
    const band = $(`.gband[data-gi="${i}"]`, box); if (band) band.classList.add('on');
  }
  function cxFn(box, sp) {
    const M = fnMap(CX.s), e = M.full.get(fnKey(sp.dataset.fk)) || fnFind(sp.textContent, M); if (!e) return;
    const pre = $('pre', box), { lh, top0 } = preMetrics(pre);
    const line = Math.round((sp.getBoundingClientRect().top - pre.getBoundingClientRect().top - top0) / lh);
    const det = e.det || {};
    const args = (det.args || []).length ? `<table class="fpop-args">${det.args.map(a => `<tr><td><code>${esc(a[0])}</code></td><td>${mdInline(a[1])}</td></tr>`).join('')}</table>` : '';
    cxPop(box, line, `<div class="gpop-h"><b><code>${esc(e.name)}</code></b><span class="gl">${esc(loc(e.s, e.d, e.n))}</span><span class="sp"></span><button type="button" class="icon-btn sm" data-cxg="x" aria-label="닫기">✕</button></div>`
      + `<div class="gpop-d"><b>${mdInline(det.role || e.use)}</b>${e.sig ? `<div class="fpop-sig">${mdInline(e.sig)}</div>` : ''}${(det.desc || []).length ? `<ul>${det.desc.map(x => `<li>${mdInline(x)}</li>`).join('')}</ul>` : ''}${args}${det.flow ? `<div class="fpop-flow">${mdInline(det.flow)}</div>` : ''}</div>`);
  }
  document.addEventListener('toggle', e => {
    const box = e.target; if (!(box instanceof HTMLElement) || !box.classList.contains('cx') || !box.open) return;
    cxBands(box);
  }, true);
  document.addEventListener('click', e => {
    const box = e.target.closest && e.target.closest('details.cx'); if (!box || !main.contains(box)) return;
    const nav = e.target.closest('[data-cxg]');
    if (nav) { e.preventDefault(); return nav.dataset.cxg === 'x' ? cxPopClose(box) : cxGuide(box, +nav.dataset.cxg); }
    if (e.target.closest('.cxpop')) return;
    if (String(window.getSelection() || '')) return;                     // 드래그로 코드를 고를 때는 열지 않음
    const sp = e.target.closest('.fnk'); if (sp) return cxFn(box, sp);
    const pre = e.target.closest('pre.has-guide');
    if (pre) {
      const { lh, top0 } = preMetrics(pre), c = CX.L.codes[+box.dataset.ci];
      const line = Math.floor((e.clientY - pre.getBoundingClientRect().top + pre.scrollTop - top0) / lh);
      const i = (c.guide || []).findIndex(g => line >= g.from && line <= g.to);
      if (i >= 0) return cxGuide(box, i);
    }
    if (e.target.closest('pre')) cxPopClose(box);
  });
  window.addEventListener('resize', () => $$('details.cx[open]', main).forEach(cxBands));

  // 상세 학습: "#### 제목" 하나부터 다음 "####" 앞까지를 큰 상자 하나로 (개념별 묶어 보기 카드처럼)
  function studyBoxes(html) {
    const t = document.createElement('template'); t.innerHTML = html;
    const out = document.createElement('div'); let box = null, fold = null;
    [...t.content.childNodes].forEach(n => {
      if (n.nodeType === 1 && (n.tagName === 'H4' || n.tagName === 'H5' || (n.tagName === 'DETAILS' && n.classList.contains('cx')))) fold = null;
      if (n.nodeType === 1 && n.tagName === 'H5' && box) {   // '##### 🔎 왜 이렇게 되나' — 평소엔 접어 두는 원리 설명
        fold = document.createElement('details'); fold.className = 'why';
        fold.innerHTML = `<summary>${n.innerHTML}</summary>`; box.appendChild(fold); return;
      }
      if (fold) { fold.appendChild(n); return; }
      if (n.nodeType === 1 && n.tagName === 'H4') {
        const s = n.textContent.trim();
        const kind = /^개념\s*\d/.test(s) ? 'con' : /한 번에 정리|정리$/.test(s) ? 'sum' : n.classList.contains('cx-rest') ? 'rest' : 'intro';
        box = document.createElement('section'); box.className = 'scard sc-' + kind; out.appendChild(box);
      }
      (box || out).appendChild(n);
    });
    $$(':scope > section.scard > p, :scope > section.scard > ul > li, :scope > section.scard > ol > li', out).forEach(proseLines);
    $$('table', out).forEach(tb => { const w = document.createElement('div'); w.className = 'stbl'; tb.replaceWith(w); w.appendChild(tb); });
    return out.innerHTML;
  }
  /* 상세 학습 줄글 → 문장마다 한 줄, ' — ' 뒤 덧붙임은 들여 쓴 다음 줄(↳).
   * 바로 아래 글자 조각만 나눈다 — <code> · <b> · 수식 안은 그대로 (숫자 0.9 같은 마침표도 그대로) */
  function proseLines(p) {
    const lines = [{ dash: false, nodes: [] }];
    const SEP = /([가-힣)\]%])\.\s+(?=\S)| — /g;
    [...p.childNodes].forEach(nd => {
      if (nd.nodeType !== 3) { lines[lines.length - 1].nodes.push(nd); return; }
      let s = nd.data, at = 0, m; SEP.lastIndex = 0;
      while ((m = SEP.exec(s))) {
        const dash = m[0] === ' — ', cut = dash ? m.index : m.index + m[1].length + 1;
        lines[lines.length - 1].nodes.push(document.createTextNode(s.slice(at, cut)));
        lines.push({ dash, nodes: [] }); at = m.index + m[0].length;
      }
      lines[lines.length - 1].nodes.push(document.createTextNode(s.slice(at)));
    });
    const real = lines.filter(l => l.nodes.some(x => (x.textContent || '').trim()));
    if (real.length < 2) return;
    p.textContent = '';
    real.forEach(l => { const sp = document.createElement('span'); sp.className = 'pl' + (l.dash ? ' pd' : ''); l.nodes.forEach(x => sp.appendChild(x)); p.appendChild(sp); });
  }

  function notesHtml(view) {
    const { L } = CX;
    if (!L.sections.length) return '';
    if (view !== 'concept') {
      // 상세 학습: 노트의 "상세 학습" 섹션(공부용 풀어 쓴 설명)을 먼저, 표까지 있는 전체 노트는 접어서 아래에.
      // 상세 학습 섹션이 없는 교시는 예전 "노트 순서" 그대로.
      const flow = L.sections.map((x, i) => x.key === 'kw' || x.key === 'study' ? '' : noteSection(x, i, L)).join('');
      const study = L.sections.map((x, i) => x.key === 'study' ? `<section class="nsec study" id="s${i}">${studyBoxes((L.codes || []).length ? studyWithCode(x.md, L) : md(x.md))}</section>` : '').join('');
      return study ? study + `<details class="fullnote"><summary>전체 노트 — 용어 · 함수 표 · 예제 표 · 핵심 내용을 노트 순서대로</summary>${flow}</details>` : flow;
    }
    let h = '', placed = false;
    const gl = L.sections.find(x => x.key === 'glance');
    if (gl) {                                                              // 한눈에 보기가 있으면 그것만 — 카드 · 개요는 상세 학습(전체 노트)에
      h = glanceCard(gl, L);
      const lk = L.sections.find(x => x.key === 'links');
      const cs = L.codes || [];
      if (cs.length) h += `<section class="gl-codes"><h3>💻 이 교시의 코드 <small>${cs.length}개 · 눌러서 열기</small></h3>`
        + cs.map((c, j) => codeBox(c, j).replace(' id="K' + j + '"', ' id="G' + j + '"')).join('') + `</section>`;
      if (lk) h += `<div class="gl-links"><span class="gl-ref-l">연결</span>${md(lk.md)}</div>`;
      h += `<p class="gl-more">정의 · 사용형태 · 예제 코드 · 함정까지 자세히는 <button type="button" class="linklike" data-view="study">상세 학습</button> 에서</p>`;
      return h;
    }
    L.sections.forEach((x, i) => {
      if (x.key === 'study') return;                                       // 공부용 설명은 상세 학습 탭에만
      if (['terms', 'funcs', 'core'].includes(x.key)) { if (!placed) { const grouped = CX.LK.sections.some(y => y.groups && y.groups.length); h += `<div class="cards-h">개념별 정리 <small>${grouped ? '큰 개념마다 정의 · 핵심 · 함수 · 사용형태 · 함정을 한 카드에' : '정의 · 그 개념의 핵심 내용 · 사용형태 · 예제 코드를 한 카드에'}</small></div>` + (grouped ? `<nav class="gtoc">${CX.LK.sections.filter(y => y.groups).flatMap(y => y.groups).map((g, gi) => `<button type="button" data-go="gc${gi}">${mdInline(g.title)}</button>`).join('')}</nav>` : '') + conceptCards(); placed = true; } return; }
      if (x.key !== 'kw') h += noteSection(x, i, L);
    });
    return h;
  }

  // 한눈에 보기: 노트의 "**한눈에 보기**" 섹션
  //   첫 줄 = 메인 개념 이름 · "> " = 그 개념이 무엇을 · 왜 하는지 한 줄 · "- **소제목**: 설명" = 중요한 점 (⚠ 로 시작하면 함정)
  //   (예전 표 형식 | 항목 | 내용 | 도 읽는다)
  function glanceCard(x, L) {
    const lines = x.md.split('\n');
    let title = '', lead = '';
    const items = [];
    lines.forEach(l => {
      const s = l.trim(); if (!s) return;
      let m;
      if ((m = s.match(/^-\s*\*\*(.+?)\*\*\s*[:：]?\s*(.*)$/))) items.push({ t: m[1], d: m[2] });
      else if (/^\|/.test(s)) {
        if (/^\|\s*:?-{2,}/.test(s)) return;
        const c = s.replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(v => v.trim());
        if (c.length >= 2 && !/^(항목|구분)$/.test(c[0])) items.push({ t: c[0], d: c.slice(1).join(' | ') });
      }
      else if (s.startsWith('>')) lead += (lead ? ' ' : '') + s.replace(/^>\s?/, '');
      else if (/^\s{2,}\S/.test(l) && items.length) items[items.length - 1].d += ' ' + s;      // 설명 이어 쓰기
      else if (!title) title = s;
    });
    const li = items.map(it => `<li class="${/^⚠/.test(it.t) ? 'warn' : ''}"><div class="gl-t">${mdInline(it.t)}</div>${it.d ? `<div class="gl-d">${mdInline(it.d)}</div>` : ''}</li>`).join('');
    return `<section class="glance"><div class="gl-tag">🎯 ${L.n}교시 한눈에 보기</div>`
      + (title ? `<h3 class="gl-main">${mdInline(title)}</h3>` : '') + (lead ? `<p class="gl-lead">${mdInline(lead)}</p>` : '')
      + (li ? `<ul class="gl-list">${li}</ul>` : '') + `</section>`;
  }

  // 맨 위 네비게이션의 함수 · 용어 버튼 (예전 키워드 줄 자리) — 누르면 바로 아래 말풍선에 설명
  function dictBar(L) {
    const fs = (L.funcs || []).map((f, i) => `<button type="button" class="dchip func" data-dk="f${i}">${esc(f.name)}</button>`).join('');
    const ts = (L.terms || []).map((x, i) => `<button type="button" class="dchip term" data-dk="t${i}">${esc(x.name.replace(/\*\*/g, ''))}</button>`).join('');
    if (!fs && !ts) return '';
    const row = (l, c) => `<div class="dict-row"><span class="kwbar-l">${l}</span><div class="kwbar-chips">${c}</div></div>`;
    return `<div class="kwbar dictbar" id="s-kw">${fs ? row('함수', fs) : ''}${ts ? row('용어', ts) : ''}</div>`;
  }
  function dictPopHtml(L, k) {
    const i = +k.slice(1);
    if (k[0] === 't') { const x = L.terms[i]; return x ? `<div class="dp-h"><b>${mdInline(x.name)}</b><span class="dp-k">용어</span></div><div class="dp-b">${mdInline(x.def)}</div>` : ''; }
    const f = L.funcs[i]; if (!f) return '';
    const d = f.detail || {};
    const kind = f.kind || '함수';
    const kc = KIND_CLS[kind] || '';
    return `<div class="dp-h"><code>${esc(f.name)}</code>${f.origin ? originTag(f.origin) : ''}<span class="dp-k ${kc}">${esc(kind)}</span></div>`
      + (d.role ? `<div class="dp-role">${mdInline(d.role)}</div>` : '')
      + (f.sig ? `<div class="dp-sig">${mdInline(f.sig)}</div>` : '')
      + (f.use ? `<div class="dp-b">${mdInline(f.use)}</div>` : '')
      + ((d.desc || []).length ? `<ul class="dp-ul">${d.desc.slice(0, 3).map(s => `<li>${mdInline(s)}</li>`).join('')}</ul>` : '')
      + `<button type="button" class="dp-more" data-peek-c="${cid(k)}">자세히 ›</button>`;
  }
  function dictPopClose() {
    const o = document.getElementById('dictpop'); if (o) o.parentNode.removeChild(o);
    $$('.dchip.on', main).forEach(b => b.classList.remove('on'));
  }
  main.addEventListener('click', e => {
    const b = e.target.closest('.dchip');
    if (!b) { if (!e.target.closest('#dictpop')) dictPopClose(); return; }
    const was = b.classList.contains('on'); dictPopClose(); if (was || !CX) return;
    b.classList.add('on');
    const pop = document.createElement('div'); pop.id = 'dictpop'; pop.className = 'dictpop'; pop.innerHTML = dictPopHtml(CX.L, b.dataset.dk);
    main.appendChild(pop);                                               // main 안 — "자세히" 가 기존 옆 패널 처리로 열리게
    const r = b.getBoundingClientRect(), w = Math.min(380, innerWidth - 24);
    pop.style.width = w + 'px';
    pop.style.left = Math.max(12, Math.min(r.left, innerWidth - w - 12)) + 'px';
    pop.style.top = (r.bottom + 6) + 'px';
    highlightIn(pop);
  });
  document.addEventListener('click', e => { if (e.target.closest('#dictpop .dp-more')) setTimeout(dictPopClose, 0); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') dictPopClose(); });
  addEventListener('scroll', () => dictPopClose(), { passive: true });
  addEventListener('hashchange', () => dictPopClose());

  /* 옆 패널 */
  const peekEl = $('#peek'); let peekStack = [];
  function openPeek(kind, id) { peekStack.push([kind, id]); renderPeek(); }
  function closePeek() { peekStack = []; peekEl.hidden = true; document.body.classList.remove('peek-on'); }
  function findBullet(id) { for (const s of CX.LK.sections) if (s.blocks) { const b = s.blocks.find(x => x.id === id); if (b) return b; } return null; }
  function rowOf(tid, LK = CX.LK) { for (const s of LK.sections) if (s.rows) { const r = s.rows.find(x => x.topic === tid); if (r) return r; } return null; }
  const pkSec = (t, body) => `<section class="pk-sec"><h4>${t}</h4>${body}</section>`;
  function renderPeek() {
    if (!peekStack.length || !CX) return closePeek();
    const [kind, id] = peekStack[peekStack.length - 1]; const { L, LK } = CX;
    let title = '', h = '';
    if (kind === 'c') {
      const c = LK.byId[id]; if (!c) return closePeek();
      title = `<span class="tag">${c.kind === 'term' ? '용어' : '함수·명령'}</span> ${esc(c.name)}`;
      h += (c.detail && c.detail.role ? '' : `<div class="pk-def">${mdInline(c.def || '')}</div>`) + detailHtml(c.detail, false, c.sig) + exHtml(CX.s, c.ex);
      if (c.bullets.length) h += pkSec(`핵심 내용 ${c.bullets.length}`, c.bullets.map(bid => { const b = findBullet(bid); return b ? `<div class="pk-item">${bulletBody(b.md)}<button type="button" class="go" data-go="${bid}">본문 ↗</button></div>` : ''; }).join(''));
      if (c.usage.length) h += pkSec('기본 사용형태', `<pre><code data-lang="${esc(c.usage[0].lang)}">${esc(c.usage.map(u => u.line).join('\n'))}</code></pre>`);
      if (c.examples.length) h += pkSec(`예제 코드 ${c.examples.length}`, `<div class="cbtn-col">${codeBtns(c.examples)}</div>`);
      const co = {}; c.bullets.forEach(bid => { const b = findBullet(bid); b && b.concepts.forEach(x => { if (x !== id) co[x] = (co[x] || 0) + 1; }); });
      const coIds = Object.keys(co).sort((a, b) => co[b] - co[a]).slice(0, 8);
      if (coIds.length) h += pkSec('함께 나오는 개념', `<div class="rel">${coIds.map(x => cChip(x)).join('')}</div>`);
      if (c.lecture.length) h += pkSec('강의에서 언급', `<div class="rel">${c.lecture.map(t => `<button type="button" class="cnt" data-go="L${t}">${esc(L.topics[t].title)} ↗</button>`).join('')}</div>`);
      if (c.quiz.length) h += pkSec(`연관 문제 ${c.quiz.length}`, `<div class="rel">${c.quiz.map(q => `<button type="button" class="cnt" data-go="q${q}">Q${q + 1} ↗</button>`).join('')}</div>`);
      h += `<p class="pk-foot"><a href="#/search?q=${encodeURIComponent(shortName(c))}">다른 교시에서 찾기 →</a></p>`;
    } else {
      const t = L.topics[id]; if (!t) return closePeek();
      const xi = exInfo(t);
      title = xi.name ? `📄 ${esc(xi.name)}` : esc(xi.bare);
      h += exInfoBox(t);
      const bs = LK.sections.filter(x => x.blocks).flatMap(x => x.blocks.filter(b => b.bullet && b.examples.includes(+id)));
      if (bs.length) h += pkSec('이어지는 핵심 내용', bs.map(b => `<div class="pk-item">${bulletBody(b.md)}<button type="button" class="go" data-go="${b.id}">본문 ↗</button></div>`).join(''));
      h += pkSec('코드', exampleBody(t) + `<button type="button" class="go" data-go="L${t.id}">강의 원문 ↗</button>`);
    }
    peekEl.innerHTML = `<div class="pk-h">${peekStack.length > 1 ? '<button type="button" class="icon-btn" data-pk-back aria-label="뒤로">←</button>' : ''}<div class="pk-t">${title}</div><button type="button" class="icon-btn" data-pk-close aria-label="닫기">✕</button></div><div class="pk-b">${h}</div>`;
    peekEl.hidden = false; document.body.classList.add('peek-on');
    highlightIn(peekEl); $('.pk-b', peekEl).scrollTop = 0;
  }
  function revealInMain(id) {
    const el = document.getElementById(id); if (!el || !main.contains(el)) return;
    if (matchMedia('(max-width: 1199px)').matches) closePeek();
    let p = el; while (p) { if (p.tagName === 'DETAILS') p.open = true; p = p.parentElement; }
    el.scrollIntoView({ block: 'center', behavior: 'smooth' });
    el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
  }
  document.addEventListener('click', e => {
    const cb = e.target.closest('[data-code-open],[data-code-back]');
    if (cb) {
      if (cb.dataset.codeBack !== undefined) { CODE.view = 'list'; rpSet(true, 'code'); return; }
      const [cs_, cd, cn, ct] = cb.dataset.codeOpen.split('|'); CODE.find = cb.dataset.codeFind || ''; CODE.line = cb.dataset.codeLine || ''; openCode(cs_, +cd, +cn, +ct); return;
    }
    const b = e.target.closest('[data-peek-c],[data-peek-x],[data-go],[data-pk-back],[data-pk-close],[data-view]'); if (!b || !CX) return;
    if (b.dataset.peekC) { e.preventDefault(); openPeek('c', b.dataset.peekC); }
    else if (b.dataset.peekX !== undefined) { e.preventDefault(); if (narrowDict()) closePeek(); openCode(CX.s, CX.d, CX.n, +b.dataset.peekX); }
    else if (b.dataset.go) revealInMain(b.dataset.go);
    else if (b.dataset.pkBack !== undefined) { peekStack.pop(); renderPeek(); }
    else if (b.dataset.pkClose !== undefined) closePeek();
    else if (b.dataset.view) renderNotesBody(b.dataset.view);                      // 이 페이지에서만 바꾼다 (기억하지 않음)
  });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    if (!peekEl.hidden) closePeek();
    else if (!dictPanel.hidden && narrowDict()) rpSet(false);
  });
  const narrowDict = () => matchMedia('(max-width: 900px)').matches;
  /* 키워드 → 이 페이지 안에서 언급된 곳 (노트 · 강의 원문 · 문항) */
  let KW = { hits: [], i: -1, k: -1 };
  const KW_STOP = new Set(['검사', '사용', '함정', '관용구', '규칙', '방법', '차이', '구분', '초기화', '반환', '주소', '파일', '함수', '변수', '값', '두', '배', '수', '읽기', '쓰기']);
  function kwClear() {
    $$('mark.kwm', main).forEach(m => m.replaceWith(document.createTextNode(m.textContent)));
    main.normalize();
    KW = { hits: [], i: -1, k: -1 };
    $$('.kwc.on', main).forEach(b => b.classList.remove('on'));
    const nav = $('.kwnav', main); if (nav) nav.hidden = true;
  }
  function kwRoots() {
    return [...$$('#notes-body > section, #notes-body > .ccard', main), ...$$('#lecture details, #quiz .q', main)];
  }
  function kwMark(term) {
    const lo = term.toLowerCase(); const out = [];
    const ascii = /^[\x20-\x7e]+$/.test(term) && /^\w/.test(term) && /\w$/.test(term);
    const re = ascii ? new RegExp('(^|[^A-Za-z0-9_])(' + term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')(?![A-Za-z0-9_])', 'gi') : null;
    kwRoots().forEach(root => {
      const tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, { acceptNode: n => n.parentElement.closest('summary .chk, button.cnt, .rel, script, style') ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT });
      const nodes = []; while (tw.nextNode()) nodes.push(tw.currentNode);
      nodes.forEach(nd => {
        const t = nd.nodeValue; const spans = [];
        if (re) { re.lastIndex = 0; let m; while ((m = re.exec(t))) spans.push([m.index + m[1].length, m[2].length]); }
        else { let j = 0, low = t.toLowerCase(); while ((j = low.indexOf(lo, j)) >= 0) { spans.push([j, lo.length]); j += lo.length; } }
        if (!spans.length) return;
        const frag = document.createDocumentFragment(); let p = 0;
        spans.forEach(([a, l]) => {
          frag.appendChild(document.createTextNode(t.slice(p, a)));
          const mk = document.createElement('mark'); mk.className = 'kwm'; mk.textContent = t.slice(a, a + l); frag.appendChild(mk); out.push(mk);
          p = a + l;
        });
        frag.appendChild(document.createTextNode(t.slice(p)));
        nd.parentNode.replaceChild(frag, nd);
      });
    });
    return out;
  }
  function kwCandidates(k) {
    const c = [k.trim()];
    // "죽은 스택 주소 반환", "모드 r w a r+", "int main(void)" 처럼 문장에 그대로 없을 때 쓸 조각들 (긴 것부터)
    const toks = k.split(/[\s,/·()（）=]+/).map(x => x.trim()).filter(x => x.length >= 2 && !KW_STOP.has(x));
    toks.sort((a, b) => b.length - a.length).forEach(x => { if (!c.includes(x)) c.push(x); });
    return c;
  }
  function kwGo(i) {
    const hits = KW.hits; if (!hits.length) return;
    KW.i = (i + hits.length) % hits.length;
    hits.forEach(h => h.classList.remove('cur'));
    const m = hits[KW.i]; m.classList.add('cur');
    let p = m; while (p) { if (p.tagName === 'DETAILS') p.open = true; p = p.parentElement; }
    m.scrollIntoView({ block: 'center', behavior: 'smooth' });
    $('.kwpos', main).textContent = `${KW.i + 1}/${hits.length}`;
  }
  function kwFind(ki) {
    const k = CX.L.keywords[ki];
    if (KW.k === ki && KW.hits.length) return kwGo(KW.i + 1);     // 같은 칩을 다시 누르면 다음 위치
    kwClear(); KW.k = ki;
    $(`.kwc[data-kw="${ki}"]`, main).classList.add('on');
    let used = '';
    for (const c of kwCandidates(k)) { const h = kwMark(c); if (h.length) { KW.hits = h; used = c; break; } }
    const nav = $('.kwnav', main); nav.hidden = false;
    if (!KW.hits.length) { $('.kwpos', main).innerHTML = `이 페이지엔 없음 · <a href="#/search?q=${encodeURIComponent(k)}">전체 검색</a>`; return; }
    nav.title = used !== k ? `“${k}” 그대로는 없어서 “${used}” 로 찾음` : '';
    kwGo(0);
  }
  document.addEventListener('click', e => {
    if (!CX) return;
    const c = e.target.closest('.kwc'); if (c) return kwFind(+c.dataset.kw);
    const n = e.target.closest('[data-kwnav]'); if (!n) return;
    const v = +n.dataset.kwnav; if (v === 0) kwClear(); else kwGo(KW.i + v);
  });

  const viewLabel = v => v === 'concept' ? '개념별 묶어 보기' : (CX && CX.L.sections.some(x => x.key === 'study') ? '상세 학습' : '노트 순서');
  function renderNotesBody(view) {
    const box = $('#notes-body', main); if (!box) return;
    kwClear();
    box.innerHTML = notesHtml(view);
    $$('[data-view]', main).forEach(x => x.classList.toggle('on', x.dataset.view === view));
    const vn = $('#viewName', main); if (vn) vn.textContent = viewLabel(view);
    const nt = $('#notes', main); if (nt && nt.getBoundingClientRect().top < 0) nt.scrollIntoView();
    highlightIn(box); cxDecorate(box);
  }

  function quizCard(q, i, key) {
    const ty = q.ty || 'mc';
    const tag = { ox: '[O/X] ', multi: '[복수선택] ', match: '[짝짓기] ', order: '[순서] ', hot: '[그림 클릭] ', drop: '[빈칸] ', code: '[코드 빈칸] ', short: q.ro ? '[빈칸] ' : '[단답] ' }[ty] || '';
    const src = q.src === 'review' ? '<span class="qsrc">복습</span>' : q.src === 'review-final' ? '<span class="qsrc" title="강사님 최종 필기 퀴즈 (Day 1~5, 30문항)">최종 퀴즈</span>' : q.src === 'review-wiki' ? '<span class="qsrc" title="정답이 없는 복습 퀴즈 — 노트를 근거로 직접 푼 정답·해설 (공식 아님)">복습 · 직접 풀이</span>' : '';
    // 문장 빈칸(drop): 빈칸 자리마다 보기 버튼 묶음 / 코드 빈칸(code): 코드 안 빈칸 자리마다 입력칸
    const body = ty === 'drop' ? q.parts.map((x, k) => x + (k < q.opts.length ? `<span class="dp" data-b="${k}">${q.opts[k].map((o, j) => `<button type="button" class="dp-o" data-b="${k}" data-j="${j}">${esc(o)}</button>`).join('')}</span>` : '')).join('') : q.p;
    let h = `<div class="q" id="q${i}" data-key="${esc(key)}"><div class="q-p"><span class="n">Q${i + 1}</span>${src}${tag}${body}</div>`;
    if (ty === 'code') {
      const w = k => Math.max(4, ...q.a[k].map(x => [...x].length)) + 2;
      h += `<div class="q-body"><pre class="cf">${q.parts.map((x, k) => esc(x) + (k < q.a.length ? `<input class="cf-in" data-b="${k}" size="${w(k)}" spellcheck="false" autocomplete="off" autocapitalize="off" aria-label="빈칸 ${k + 1}">` : '')).join('')}</pre></div>`;
    } else if (q.c) h += `<div class="q-body"><pre><code data-lang="${/^\$ /.test(q.c) ? 'bash' : 'c'}">${esc(q.c)}</code></pre></div>`;
    if (ty === 'mc' || ty === 'multi') h += '<div class="opts">' + q.o.map((o, k) => `<button type="button" class="opt" data-k="${k}">${'①②③④⑤⑥⑦⑧'[k]} ${esc(o)}</button>`).join('') + '</div>' + (ty === 'multi' ? '<button class="btn" data-check>채점</button>' : '');
    else if (ty === 'ox') h += '<div class="opts" style="grid-template-columns:1fr 1fr"><button class="opt" data-k="1">O (참)</button><button class="opt" data-k="0">X (거짓)</button></div>';
    else if (ty === 'match') h += `<div class="mt">${q.left.map((l, k) => `<div class="mt-row" data-k="${k}"><span class="mt-l">${esc(l)}</span><span class="mt-ar">→</span><select class="mt-s" aria-label="${esc(l)} 의 짝"><option value="">— 고르기 —</option>${q.right.map((r, j) => `<option value="${j}">${esc(r)}</option>`).join('')}</select></div>`).join('')}</div>` +
      '<div class="q-ctl"><button type="button" class="btn" data-check>채점</button><button type="button" class="btn" data-reset>다시</button><button type="button" class="btn ghost" data-show>정답 보기</button><span class="q-hint"></span></div>';
    else if (ty === 'drop' || ty === 'code') h += '<div class="q-ctl"><button type="button" class="btn" data-check>채점</button><button type="button" class="btn" data-reset>다시</button><button type="button" class="btn ghost" data-show>정답 보기</button><span class="q-hint"></span></div>';
    else if (ty === 'short') h += (q.ro ? '' : '<input class="sh-in" type="text" placeholder="답을 입력" aria-label="답">') +
      `<div class="q-ctl">${q.ro ? '' : '<button type="button" class="btn" data-check>채점</button>'}<button type="button" class="btn ghost" data-show>정답 보기</button><span class="q-hint"></span></div>`;
    else if (ty === 'order') h += `<div class="od-tip">순서대로 누르세요 (다시 누르면 취소)</div><div class="od">${q.steps.map((s, k) => `<button type="button" class="od-i" data-k="${k}"><span class="od-n"></span><span>${esc(s)}</span></button>`).join('')}</div>` +
      '<div class="q-ctl"><button type="button" class="btn" data-check>채점</button><button type="button" class="btn" data-reset>다시</button><button type="button" class="btn ghost" data-show>정답 보기</button><span class="q-hint"></span></div>';
    else if (ty === 'hot') {                                             // 워크시트 그림 위에 투명한 클릭 영역 (사각형 · 원)
      const regs = q.regions.map((r, k) => (r.shape === 'circle' ? `<circle cx="${+r.x}" cy="${+r.y}" r="${+r.r}"` : `<rect x="${+r.x}" y="${+r.y}" width="${+r.w}" height="${+r.h}" rx="6"`) +
        ` class="rg" data-k="${k}" tabindex="0" role="button" aria-label="${esc(r.label)}"><title>${esc(r.label)}</title>${r.shape === 'circle' ? '</circle>' : '</rect>'}`).join('');
      h += `<div class="od-tip">그림에서 정답 칸을 클릭하세요</div><div class="hot"><svg viewBox="${esc(q.vb)}"${q.sw ? ` width="${+q.sw}"` : ''} xmlns="http://www.w3.org/2000/svg">${q.svg}${regs}</svg></div>` +
        '<div class="q-ctl"><button type="button" class="btn" data-reset>다시</button><button type="button" class="btn ghost" data-show>정답 보기</button></div>';
    }
    return h + '<div class="q-ans" hidden></div></div>';
  }
  function answerText(q) {
    const ty = q.ty || 'mc', C = '①②③④⑤⑥⑦⑧';
    if (ty === 'ox') return q.a ? 'O (참)' : 'X (거짓)';
    if (ty === 'multi') return q.a.map(i => `${C[i]} ${q.o[i]}`).join(', ');
    if (ty === 'match') return q.a.map((v, k) => `${q.left[k]} → ${q.right[v]}`).join(' / ');
    if (ty === 'order') return q.a.map(i => q.steps[i]).join(' → ');
    if (ty === 'short') return q.a[0];
    if (ty === 'drop') return q.a.map((j, k) => q.opts[k][j]).join(' · ');
    if (ty === 'code') return q.a.map(x => x[0]).join(' · ');
    if (ty === 'hot') return q.regions[q.a].label;
    return `${C[q.a]} ${q.o[q.a]}`;
  }
  function bindQuiz(root, qs, onResult) {
    $$('.q', root).forEach(card => {
      const i = +card.id.replace(/^q/, ''); const q = qs[i]; if (!q) return;
      const ty = q.ty || 'mc'; const ans = $('.q-ans', card);
      const show = ok => {
        ans.hidden = false; ans.className = 'q-ans' + (ok === true ? ' ok' : ok === false ? ' no' : '');
        const body = ty === 'match' ? `<ul class="ans-l">${q.a.map((v, k) => `<li>${esc(q.left[k])} → <b>${esc(q.right[v])}</b></li>`).join('')}</ul>`
          : ty === 'order' ? `<ol class="ans-l">${q.a.map(k => `<li><b>${esc(q.steps[k])}</b></li>`).join('')}</ol>`
          : ty === 'short' && q.c ? `<pre><code>${esc(q.a[0])}</code></pre>`
          : ty === 'code' ? ` — <b>${esc(answerText(q))}</b><pre><code>${esc(q.full)}</code></pre>` : ` — <b>${esc(answerText(q))}</b><br>`;
        ans.innerHTML = `${ok === true ? '✅ 정답' : ok === false ? '❌ 오답' : '정답'}${body}${mdInline(q.w || '')}`;
        if (ok !== null && onResult) onResult(card.dataset.key, ok);
      };
      let seq = [];                                                         // 순서 문항: 누른 순서
      const hint = t => { const x = $('.q-hint', card); if (x) x.textContent = t; };
      const resetQ = () => {
        seq = []; delete card.dataset.done; ans.hidden = true; hint('');
        $$('.od-i', card).forEach(x => { x.classList.remove('on', 'right', 'wrong'); $('.od-n', x).textContent = ''; });
        $$('.mt-row', card).forEach(r => { r.classList.remove('right', 'wrong'); $('.mt-s', r).value = ''; $('.mt-s', r).disabled = false; });
        const fix = $('.mt-fix, .od-fix', card); if (fix) fix.remove();
        $$('.rg', card).forEach(x => x.classList.remove('ok', 'bad'));
        $$('.dp-o', card).forEach(x => x.classList.remove('sel', 'right', 'wrong'));
        $$('.cf-in', card).forEach(x => { x.value = ''; x.disabled = false; x.classList.remove('right', 'wrong'); });
      };
      // 코드 빈칸 비교: 공백 차이 무시, ' 와 " 는 같게, 대소문자는 구분 (코드라서)
      const sameCode = (a, b) => { const n = x => String(x).trim().replace(/\s+/g, '').replace(/"/g, "'"); return n(a) === n(b); };
      const checkCode = () => {
        const ins = $$('.cf-in', card), empty = ins.filter(x => !x.value.trim()).length;
        if (empty) return hint(`${empty}칸을 더 채우세요`);
        card.dataset.done = 1; hint('');
        let all = true;
        ins.forEach(x => { const ok = q.a[+x.dataset.b].some(v => sameCode(v, x.value)); all = all && ok; x.classList.add(ok ? 'right' : 'wrong'); x.disabled = true; });
        show(all);
      };
      if (ty === 'code') card.addEventListener('keydown', e => {          // 입력칸에서 Enter = 채점
        if (e.key === 'Enter' && e.target.classList.contains('cf-in') && !card.dataset.done) { e.preventDefault(); checkCode(); }
      });
      if (ty === 'hot') card.addEventListener('keydown', e => {           // Tab 으로 칸을 고르고 Enter · Space
        const rg = e.target.closest('.rg'); if (!rg || (e.key !== 'Enter' && e.key !== ' ')) return;
        e.preventDefault(); rg.dispatchEvent(new MouseEvent('click', { bubbles: true }));
      });
      card.addEventListener('click', e => {
        const rg = ty === 'hot' && e.target.closest('.rg');
        if (rg) {
          if (card.dataset.done) return;
          card.dataset.done = 1;
          const k = +rg.dataset.k;
          $$('.rg', card).forEach(x => { if (+x.dataset.k === q.a) x.classList.add('ok'); });
          if (k !== q.a) rg.classList.add('bad');
          return show(k === q.a);
        }
        const b = e.target.closest('button'); if (!b) return;
        if (b.dataset.reset !== undefined) return resetQ();
        if (b.dataset.show !== undefined) { if (ty === 'hot') $$('.rg', card).forEach(x => x.classList.toggle('ok', +x.dataset.k === q.a)); return show(null); }
        if (ty === 'order') {
          if (b.classList.contains('od-i')) {
            if (card.dataset.done) return;
            const k = +b.dataset.k, at = seq.indexOf(k);
            if (at >= 0) seq.splice(at, 1); else seq.push(k);
            $$('.od-i', card).forEach(x => { const p = seq.indexOf(+x.dataset.k); x.classList.toggle('on', p >= 0); $('.od-n', x).textContent = p >= 0 ? p + 1 : ''; });
            hint(''); return;
          }
          if (b.dataset.check !== undefined) {
            if (seq.length < q.steps.length) return hint(`${q.steps.length - seq.length}개를 더 고르세요`);
            card.dataset.done = 1;
            $$('.od-i', card).forEach(x => { const p = seq.indexOf(+x.dataset.k); x.classList.add(q.a[p] === +x.dataset.k ? 'right' : 'wrong'); });
            return show(seq.every((k, p) => q.a[p] === k));
          }
          return;
        }
        if (ty === 'drop') {
          if (b.classList.contains('dp-o')) {                          // 칸마다 하나만 선택 (다시 누르면 해제)
            if (card.dataset.done) return;
            $$(`.dp-o[data-b="${b.dataset.b}"]`, card).forEach(x => x.classList.toggle('sel', x === b && !x.classList.contains('sel')));
            hint(''); return;
          }
          if (b.dataset.check !== undefined) {
            if (card.dataset.done) return;
            const left = q.opts.length - $$('.dp-o.sel', card).length;
            if (left) return hint(`${left}칸을 더 고르세요`);
            card.dataset.done = 1; hint('');
            let all = true;
            $$('.dp-o', card).forEach(x => {
              const k = +x.dataset.b, j = +x.dataset.j;
              if (q.a[k] === j) x.classList.add('right');
              else if (x.classList.contains('sel')) { x.classList.add('wrong'); all = false; }
            });
            return show(all);
          }
          return;
        }
        if (ty === 'code') {
          if (b.dataset.check !== undefined && !card.dataset.done) checkCode();
          return;
        }
        if (ty === 'short') {
          if (b.dataset.check !== undefined) {
            const inp = $('.sh-in', card), v = inp.value.trim().toLowerCase().replace(/\s+/g, '');
            if (!v) return hint('답을 입력하세요');
            return show(q.a.some(x => String(x).trim().toLowerCase().replace(/\s+/g, '') === v));
          }
          return;
        }
        if (ty === 'match') {
          if (b.dataset.check !== undefined) {
            const rows = $$('.mt-row', card);
            if (rows.some(r => $('.mt-s', r).value === '')) return hint('모든 줄을 고르세요');
            card.dataset.done = 1;
            let all = true;
            rows.forEach(r => { const k = +r.dataset.k, v = +$('.mt-s', r).value, ok = q.a[k] === v; all = all && ok; r.classList.add(ok ? 'right' : 'wrong'); $('.mt-s', r).disabled = true; });
            return show(all);
          }
          return;
        }
        if (ty === 'multi') {
          if (b.dataset.check !== undefined) {
            const sel = $$('.opt.sel', card).map(x => +x.dataset.k).sort().join(',');
            $$('.opt', card).forEach(x => { if (q.a.includes(+x.dataset.k)) x.classList.add('right'); else if (x.classList.contains('sel')) x.classList.add('wrong'); });
            return show(sel === q.a.slice().sort().join(','));
          }
          if (b.classList.contains('opt')) b.classList.toggle('sel');
          return;
        }
        if (!b.classList.contains('opt') || card.dataset.done) return;
        card.dataset.done = 1;
        const k = +b.dataset.k, right = ty === 'ox' ? (q.a ? 1 : 0) : q.a;
        $$('.opt', card).forEach(x => { if (+x.dataset.k === right) x.classList.add('right'); });
        if (k !== right) b.classList.add('wrong');
        show(k === right);
      });
    });
  }

  async function renderLesson(s, d, n, params) {
    const S = sById(s); if (!S) return notFound();
    main.innerHTML = '<div class="empty">불러오는 중…</div>';
    const my = ROUTE_N;
    let data;
    try { data = await loadSubject(s); } catch (e) { if (my === ROUTE_N) main.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
    if (my !== ROUTE_N) return;
    const D = data.days.find(x => x.n === d); const L = D && D.lessons.find(x => x.n === n);
    if (!L) return notFound();
    const exTopics = L.topics.filter(t => t.blocks.some(b => b.kind !== 'out'));
    const CM = (L.codes || []).length > 0;                                // 코드 블록 화면 (상세 학습에 교안 코드) — 강의 원문 · 빈칸 섹션 없음
    const readKey = `${s}|${d}|${n}`; const readSet = new Set(store.get('read', {})[readKey] || []);
    CX = { s, d, n, L, D, LK: window.WikiLink.build(L, n) }; peekStack = []; closePeek(); KW = { hits: [], i: -1, k: -1 };
    const anchor = params.get('a');
    // 기본은 개념별 묶어 보기. 검색에서 노트 섹션(s3 등)으로 오면 상세 학습(접힌 전체 노트 포함)으로
    let view = params.get('v') || (anchor && /^[sK]\d/.test(anchor) ? 'study' : 'concept');
    if (view === 'flow') view = 'study';                                    // 예전 링크(노트 순서)
    let h = `<article class="lesson sc-${s}"><div class="l-head"><div class="crumb"><a href="#/">홈</a> › <a href="#/${s}">${esc(S.name)}</a> › Day ${d} ${esc(D.title)}</div>
      <div class="l-title"><h1>${n}교시 · ${esc(L.title)}</h1>${L.anim ? `<a class="btn anim-btn" href="${esc(L.anim)}" target="_blank" rel="noopener" title="이 교시의 강의 애니메이션을 새 탭에서 엽니다">🎬 애니메이션 보기</a>` : ''}</div><div class="tags"><span class="tag s">${esc(S.short)} Day ${d}</span>
      <span class="tag ${L.status}">${L.status === 'done' ? '정리됨' : '정리 전'}</span>
      ${L.lectureTitle && L.lectureTitle !== L.title ? `<span class="tag">강의: ${esc(L.lectureTitle)}</span>` : ''}</div>
      ${L.goals.length ? `<ul class="goals"><b>학습 목표 (강의)</b>${L.goals.map(g => `<li>${esc(g)}</li>`).join('')}</ul>` : ''}</div>
      <nav class="jump"><a href="#notes" data-jump>정리 노트</a>${CM ? '' : `<button type="button" class="jbtn" data-code-list>💻 예제 코드 ${exTopics.length}</button><a href="#lecture" data-jump>강의 원문 ${L.topics.length}</a>`}${(L.fills || []).length ? `<a href="#fills" data-jump>빈칸·괄호 ${L.fills.length}</a>` : ''}<a href="#quiz" data-jump>연관 문제 ${L.quiz.length}</a>${L.sections.length ? `<span class="view-tg" role="group" aria-label="정리 노트 보기 방식"><button type="button" data-view="concept" class="${view === 'concept' ? 'on' : ''}">개념별 묶어 보기</button><button type="button" data-view="study" class="${view === 'study' ? 'on' : ''}">${L.sections.some(x => x.key === 'study') ? '상세 학습' : '노트 순서'}</button></span>` : ''}${dictBar(L)}</nav>`;

    h += `<section class="part" id="notes"><h2>정리 노트 <small id="viewName">${view === 'concept' ? '개념별 묶어 보기' : (L.sections.some(x => x.key === 'study') ? '상세 학습' : '노트 순서')}</small></h2>`;
    if (L.sections.length) h += `<p class="part-note">점선 칩(개념)·▶ 칩(예제)을 누르면 관련 정의·핵심 내용·코드·문항이 옆에 모입니다.</p><div id="notes-body">${notesHtml(view)}</div>`;
    else h += `<div class="empty">아직 정리 전인 교시입니다. 공부하면서 <code>notes/${s.toUpperCase()}_day${d}.md</code> 에 <b>키워드 · 개요 · 핵심 용어 · 새로 나온 함수 · 예제 코드가 하는 일 · 핵심 내용 · 기본 사용형태 · 연결</b> 순서로 채우면 여기에 나타납니다. 그 전까지는 아래 강의 개념 목록과 예제 코드로 먼저 훑어보세요.</div>`;
    h += '</section>';

    if (!CM) h += `<section class="part" id="lecture"><h2>강의 원문 <small>강의 자료를 주제별로. 읽고 정리했으면 체크 · 예제 코드는 오른쪽 💻 코드 패널</small></h2>
      <div class="tools-row"><button class="btn" data-all="lecture">모두 펼치기</button><span class="hit-loc" id="readCnt"></span></div>`;
    if (!CM) h += L.topics.map(t => `<details class="box lec${readSet.has(t.id) ? ' read' : ''}" id="L${t.id}"><summary><input type="checkbox" class="chk" data-t="${t.id}" ${readSet.has(t.id) ? 'checked' : ''} aria-label="읽음 표시"><span class="t">${esc(t.title)}</span>${t.example ? '<span class="sp"><span class="tag">예제</span></span>' : ''}</summary><div class="in lec-body">${lectureBody(t)}</div></details>`).join('') || '<div class="empty">강의 자료가 없습니다.</div>';
    if (!CM) h += '</section>';

    const fills = L.fills || [];
    if (fills.length) {
      h += `<section class="part" id="fills"><h2>빈칸 · 괄호 <small>강의 연습 ${fills.length}개 — 정답을 채워 둔 상태 (형광펜 = 빈칸이던 자리)</small></h2>
        <div class="tools-row"><button class="btn" data-all="fills">모두 펼치기</button></div>`;
      h += fills.map((f, i) => `<details class="box fillbox" id="F${i}"><summary><span class="fk ${f.k}">${{ blank: '빈칸', paren: '괄호', task: '과제' }[f.k] || '연습'}</span><span class="t">${esc(f.t)}</span></summary><div class="in fill-body">${f.q}${f.w ? `<div class="fill-w">${md(f.w)}</div>` : ''}</div></details>`).join('');
      h += '</section>';
    }
    h += `<section class="part" id="quiz"><h2>연관 문제 <small>${(() => { const r = L.quiz.filter(q => /^review/.test(q.src || '')).length, f = L.quiz.filter(q => q.src === 'review-final').length; return `worksheet ${L.quiz.length - r}문항${r - f ? ` · 복습 퀴즈 ${r - f}문항` : ''}${f ? ` · 최종 퀴즈 ${f}문항` : ''}`; })()} — 보기를 누르면 채점</small></h2>
      <div class="tools-row"><button class="btn" data-reveal>정답 모두 보기</button></div>`;
    h += L.quiz.map((q, i) => quizCard(q, i, `${s}|${d}|${n}|${i}`)).join('') || '<div class="empty">문항이 없습니다.</div>';
    h += '</section>';

    const all = flatLessons(); const k = all.findIndex(x => x.s === s && x.d === d && x.n === n);
    const pv = all[k - 1], nx = all[k + 1];
    h += `<div class="pager">${pv ? `<a href="${href(pv.s, pv.d, pv.n)}"><small>← 이전 · ${loc(pv.s, pv.d, pv.n)}</small>${esc(pv.L.title)}</a>` : '<span></span>'}${nx ? `<a class="nx" href="${href(nx.s, nx.d, nx.n)}"><small>다음 · ${loc(nx.s, nx.d, nx.n)} →</small>${esc(nx.L.title)}</a>` : '<span></span>'}</div></article>`;
    main.innerHTML = h;
    highlightIn(main); cxDecorate(main);

    const updRead = () => { if ($('#readCnt')) $('#readCnt').textContent = `읽음 ${readSet.size}/${L.topics.length}`; };
    updRead();
    $$('.chk', main).forEach(c => {
      c.addEventListener('click', e => e.stopPropagation());
      c.addEventListener('change', () => {
        const id = +c.dataset.t; c.checked ? readSet.add(id) : readSet.delete(id);
        c.closest('details').classList.toggle('read', c.checked);
        const all = store.get('read', {}); all[readKey] = [...readSet]; store.set('read', all); updRead();
      });
    });
    $$('[data-all]', main).forEach(b => b.addEventListener('click', () => {
      const ds = $$(`#${b.dataset.all} details`, main); const open = !ds.every(x => x.open);
      ds.forEach(x => (x.open = open)); b.textContent = open ? '모두 접기' : '모두 펼치기';
    }));
    $('[data-reveal]', main)?.addEventListener('click', () => $$('.q', main).forEach((c, i) => {
      const a = $('.q-ans', c); a.hidden = false; a.className = 'q-ans'; a.innerHTML = `정답 — <b>${esc(answerText(L.quiz[i]))}</b><br>${mdInline(L.quiz[i].w || '')}`;
    }));
    bindQuiz($('#quiz', main), L.quiz, recordResult);
    $$('[data-jump]', main).forEach(a => a.addEventListener('click', e => { e.preventDefault(); $(a.getAttribute('href'), main).scrollIntoView({ behavior: 'smooth' }); }));
    const pk = (params.get('p') || '').match(/^([cx]):(\w+)$/);   // #/c/4/1?p=c:t3 → 개념 패널, ?p=x:2 → 코드 패널
    if (pk) { if (pk[1] === 'x') openCode(s, d, n, +pk[2]); else openPeek('c', pk[2]); }
    const xa = (anchor || '').match(/^X(\d+)$/);                     // 검색의 코드 결과 → 코드 패널로
    if (xa) { openCode(s, d, n, +xa[1]); window.scrollTo(0, 0); return; }
    const kq = params.get('k');                                      // #/c/2/7?k=realloc → 그 키워드 위치로
    if (kq) { const ki = L.keywords.findIndex(x => x === kq); if (ki >= 0) { kwFind(ki); return; } }
    jumpTo(anchor && CX.LK.alias[anchor] && !document.getElementById(anchor) ? CX.LK.alias[anchor] : anchor, params.get('q'));
  }

  function jumpTo(anchor, q) {
    if (!anchor) { window.scrollTo(0, 0); return; }
    let el = document.getElementById(anchor);
    if (!el && /^[tf]\d+$/.test(anchor)) {
      // 개념별 보기에는 용어·함수 표가 따로 없다 → 그 용어·함수가 들어 있는 카드의 줄로, 카드에 없으면 노트 순서 보기로
      const id = (CX && CX.LK.alias[anchor]) || anchor;
      const chip = $(`#notes-body .gcard .gsec [data-peek-c="${id}"]`, main) || $(`#notes-body [data-peek-c="${id}"]`, main);
      el = chip ? (chip.closest('.gfn, .gterms > div, li, .gcard')) : null;
      if (el && CX.LK.byId[id]) openPeek('c', id);                        // 정의는 옆 패널에
      if (!el) { renderNotesBody('study'); el = document.getElementById(anchor); }
    }
    if (!el && /^K\d+$/.test(anchor)) { el = document.getElementById('G' + anchor.slice(1)); if (!el) { renderNotesBody('study'); el = document.getElementById(anchor); } }
    if (!el) { window.scrollTo(0, 0); return; }
    let p = el; while (p) { if (p.tagName === 'DETAILS') p.open = true; p = p.parentElement; }
    if (q) markText(el, q);
    requestAnimationFrame(() => {
      const target = $('mark', el) || el;
      target.scrollIntoView({ block: 'center' });
      el.classList.add('flash'); setTimeout(() => el.classList.remove('flash'), 2300);
    });
  }
  function markText(root, q) {
    const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean); if (!words.length) return;
    const re = looseRe(words);
    const tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT); const nodes = [];
    while (tw.nextNode()) nodes.push(tw.currentNode);
    nodes.forEach(nd => {
      const t = nd.nodeValue; let i = 0, out = null;
      const frag = document.createDocumentFragment();
      for (const mm of t.matchAll(re)) {
        if (!mm[0]) continue;
        out = true;
        frag.appendChild(document.createTextNode(t.slice(i, mm.index)));
        const m = document.createElement('mark'); m.textContent = mm[0]; frag.appendChild(m);
        i = mm.index + mm[0].length;
      }
      if (out) { frag.appendChild(document.createTextNode(t.slice(i))); nd.parentNode.replaceChild(frag, nd); }
    });
  }

  /* ---------- 검색 ---------- */
  // 색인 행: [과목, day, 교시, 종류, 앵커, 제목, 본문]
  // 느슨한 검색: 띄어쓰기 · '·' · '-' · '_' 를 지운 글자끼리도 비교 ("그대로넣을수" → "그대로 넣을 수")
  const SQZ = /[\s·\-_]+/g, sqz = s => s.replace(SQZ, '');
  const looseRe = words => new RegExp(words.map(w => [...sqz(w)].map(c => c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('[\\s·\\-_]*')).filter(Boolean).join('|'), 'gi');
  const ROWS = IDX.search.map((r, i) => ({ s: r[0], d: r[1], n: r[2], k: r[3], a: r[4], t: r[5], x: r[6], lt: (r[5] || '').toLowerCase(), lx: (r[6] || '').toLowerCase(), o: SORDER[r[0]] * 1e4 + r[1] * 100 + r[2], i }));
  ROWS.forEach(r => { r.ct = sqz(r.lt); r.cx = sqz(r.lx); });
  function search(q) {
    const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean); if (!words.length) return [];
    const ql = words.join(' ');
    const hits = [];
    for (const r of ROWS) {
      let ok = true, sc = KIND_W[r.k] || 0;
      for (const w of words) {
        const cw = sqz(w) || w;
        const inT = r.lt.includes(w) || r.ct.includes(cw), inX = r.lx.includes(w) || r.cx.includes(cw);
        if (!inT && !inX) { ok = false; break; }
        sc += inT ? 30 : 8;
      }
      if (!ok) continue;
      const base = r.lt.replace(/\s*\(.*\)\s*$/, '');
      if (r.lt === ql || base === ql || base.split(/[(（]/)[0].trim() === ql) sc += 80;
      else if (r.lt.startsWith(ql)) sc += 30;
      if (r.k === 'kw' && new RegExp('(^| · )' + ql.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '( · |$)').test(r.lx)) sc += 40;
      hits.push({ r, sc });
    }
    return hits;
  }
  function snippet(text, q, len = 150) {
    const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
    text = text.replace(/(^|\s)#{2,6}\s+|\*\*/g, '$1');                  // 마크다운 기호(####, **)는 보이지 않게
    const re = words.length ? looseRe(words) : null;
    const m0 = re ? re.exec(text) : null, p = m0 ? m0.index : -1;
    let st = Math.max(0, p - 50); let s = text.slice(st, st + len);
    s = (st > 0 ? '…' : '') + s + (st + len < text.length ? '…' : '');
    if (!re) return esc(s);
    // 원문에서 형광펜 칠할 자리를 찾은 뒤 esc — esc 된 글자(&amp; 등) 안을 칠하지 않게
    let h = '', i = 0; re.lastIndex = 0;
    for (const m of s.matchAll(re)) { if (!m[0]) continue; h += esc(s.slice(i, m.index)) + `<mark>${esc(m[0])}</mark>`; i = m.index + m[0].length; }
    return h + esc(s.slice(i));
  }
  const hitHref = (r, q) => href(r.s, r.d, r.n, r.a, q);
  // 어디서 나온 내용인지(과목 · Day · 교시)가 먼저, 크게 — 그다음 종류 · 제목 · 본문
  function hitHtml(r, q, cls = 'hit') {
    return `<a class="${cls}" href="${hitHref(r, q)}"><span class="hit-where sc-${r.s}">${loc(r.s, r.d, r.n)}</span><span class="hit-k">${KIND[r.k]}</span><span class="hit-t">${snippet(r.t || '', q, 80)}</span><span class="hit-x">${snippet(r.x || '', q)}</span></a>`;
  }
  function firstAppearance(hits) {
    const c = hits.filter(h => ['term', 'kw', 'note', 'topic', 'func'].includes(h.r.k));
    if (!c.length) return null;
    c.sort((a, b) => a.r.o - b.r.o || (KIND_W[b.r.k] - KIND_W[a.r.k]) || a.r.i - b.r.i);
    return c[0].r;
  }

  function renderSearch(q, kindFilter) {
    const hits = search(q);
    const defs = hits.filter(h => h.r.k === 'term' && h.sc >= 100).sort((a, b) => a.r.o - b.r.o);
    const first = firstAppearance(hits);
    let h = `<div class="page"><h1>검색: “${esc(q)}”</h1><p class="sub">${hits.length}건 · 같은 종류 안에서는 처음 나온 순서</p>`;
    if (defs.length) h += defs.slice(0, 3).map(d => `<div class="first"><div class="lbl">정의 · ${loc(d.r.s, d.r.d, d.r.n)}</div><div><b>${esc(d.r.t)}</b> — ${mdInline(d.r.x)}</div><a href="${hitHref(d.r, q)}">그 교시로 →</a></div>`).join('');
    if (first && !(defs[0] && defs[0].r === first)) h += `<div class="first"><div class="lbl">처음 나온 곳 · ${KIND[first.k]}</div>${hitHtml(first, q, 'hit')}</div>`;
    const kinds = Object.keys(KIND).filter(k => hits.some(x => x.r.k === k));
    h += '<div class="chips">' + ['all', ...kinds].map(k => `<button class="chip${(kindFilter || 'all') === k ? ' on' : ''}" data-k="${k}">${k === 'all' ? '전체' : KIND[k]} ${k === 'all' ? hits.length : hits.filter(x => x.r.k === k).length}</button>`).join('') + '</div>';
    kinds.filter(k => !kindFilter || kindFilter === 'all' || kindFilter === k).forEach(k => {
      const g = hits.filter(x => x.r.k === k).sort((a, b) => a.r.o - b.r.o || b.sc - a.sc);
      h += `<div class="group-h">${KIND[k]} ${g.length}</div><div class="hits">` + g.slice(0, 60).map(x => hitHtml(x.r, q)).join('') + (g.length > 60 ? `<div class="hit-loc">… ${g.length - 60}건 더 (검색어를 좁혀 보세요)</div>` : '') + '</div>';
    });
    if (!hits.length) h += '<div class="empty">찾지 못했습니다. 띄어쓰기를 줄이거나 함수 이름·영문 용어로 다시 검색해 보세요.</div>';
    main.innerHTML = h + '</div>';
    $$('.chip', main).forEach(c => c.addEventListener('click', () => { location.hash = `#/search?q=${encodeURIComponent(q)}${c.dataset.k === 'all' ? '' : '&k=' + c.dataset.k}`; }));
  }

  // 상단 입력창 실시간 결과
  const qIn = $('#q'), drop = $('#drop'); let dropSel = -1;
  function updateDrop() {
    const q = qIn.value.trim(); if (!q) { drop.hidden = true; return; }
    const hits = search(q).sort((a, b) => b.sc - a.sc || a.r.o - b.r.o);
    const top = hits.slice(0, 8);
    const html = top.map(x => hitHtml(x.r, q, '')).join('') + `<a class="more" href="#/search?q=${encodeURIComponent(q)}">전체 결과 ${hits.length}건 · 처음 나온 곳 보기 (Enter)</a>`;
    if (html !== lastDrop || drop.hidden) { drop.innerHTML = html; lastDrop = html; }      // 같은 결과면 다시 그리지 않음
    drop.hidden = false; dropSel = -1;
  }
  // 입력마다 바로 그리지 않고 프레임당 한 번만, 한글 조합 중(ㅍ→포→폰)에는 조합이 끝날 때까지 기다린다
  let dropRaf = 0, lastDrop = '';
  const scheduleDrop = () => { if (!dropRaf) dropRaf = requestAnimationFrame(() => { dropRaf = 0; updateDrop(); }); };
  qIn.addEventListener('input', e => { if (!e.isComposing) scheduleDrop(); });
  qIn.addEventListener('compositionend', scheduleDrop);
  qIn.addEventListener('focus', () => { lastDrop = ''; scheduleDrop(); });
  qIn.addEventListener('keydown', e => {
    const items = $$('a', drop);
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault(); dropSel = (dropSel + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
      items.forEach((a, i) => a.classList.toggle('sel', i === dropSel));
    } else if (e.key === 'Enter') {
      e.preventDefault(); const a = items[dropSel];
      location.hash = a ? a.getAttribute('href') : `#/search?q=${encodeURIComponent(qIn.value.trim())}`;
      drop.hidden = true; qIn.blur();
    } else if (e.key === 'Escape') { drop.hidden = true; qIn.blur(); }
  });
  document.addEventListener('click', e => { if (!e.target.closest('.search-wrap')) drop.hidden = true; else if (e.target.closest('#drop a')) drop.hidden = true; });
  document.addEventListener('keydown', e => {
    if (e.key === '/' && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) { e.preventDefault(); qIn.focus(); qIn.select(); }
  });

  /* ---------- 용어 / 함수 / 연결 사전 ---------- */
  const stripTags = t => String(t || '').replace(/[`*]/g, '').replace(/<[^>]+>/g, '');
  function dictPage(kind, params) {
    const isT = kind === 'terms';
    const rows = isT ? IDX.terms.map(r => ({ s: r[0], d: r[1], n: r[2], name: r[3], def: r[4], a: 't' + r[5] }))
                     : IDX.funcs.map(r => ({ s: r[0], d: r[1], n: r[2], name: r[3], def: (r[4] ? r[4] + ' — ' : '') + r[5], a: 'f' + r[6] }));
    // 같은 이름은 하나로 합치고 나온 곳을 모두 표시
    const map = new Map();
    rows.forEach(r => {
      const key = r.name.toLowerCase().replace(/\s+/g, ' ').trim();
      if (!map.has(key)) map.set(key, { name: r.name, def: r.def, src: [], o: SORDER[r.s] * 1e4 + r.d * 100 + r.n, s: r.s });
      map.get(key).src.push(r);
    });
    const list = [...map.values()].sort((a, b) => a.o - b.o);
    const subjOf = e => [...new Set(e.src.map(r => r.s))];
    main.innerHTML = `<div class="page"><h1>${isT ? '📖 용어 사전' : '🔧 함수·명령 사전'}</h1>
      <p class="sub">교시 노트의 <b>${isT ? '핵심 용어' : '새로 나온 함수/명령'}</b>에서 자동으로 모은 ${list.length}개 · 처음 나온 순서. 이름을 누르면 그 교시로 이동</p>
      <div class="filter-row"><input class="filter" type="search" placeholder="걸러 보기… (이름·설명)" autocomplete="off" spellcheck="false"><span class="fcount"></span></div>
      <div class="chips">${['all', ...SUBJ.map(s => s.id)].map(k => `<button class="chip${k === 'all' ? ' on' : ''}" data-s="${k}">${k === 'all' ? '전체' : sById(k).short}</button>`).join('')}</div>
      <div class="dict">${list.map((e, i) => `<div data-i="${i}"><span class="nm">${isT ? esc(e.name) : `<code>${esc(e.name)}</code>`}</span><span class="df">${mdInline(e.def)}</span><span class="src">${e.src.map(r => `<a href="${href(r.s, r.d, r.n, r.a)}">${loc(r.s, r.d, r.n)}</a>`).join('')}</span></div>`).join('') || '<div class="empty">아직 없습니다.</div>'}</div>
      <div class="empty fnone" hidden>맞는 항목이 없습니다. <a class="fsearch" href="#/search">전체 검색으로 찾기 →</a></div></div>`;
    highlightIn(main);
    // 행·검색 문자열·텍스트 노드는 한 번만 만들어 둔다. 입력마다 DOM 은 건드리지 않고(보이기 토글 + CSS 강조만)
    const HL = typeof CSS !== 'undefined' && CSS.highlights && typeof Highlight !== 'undefined';
    const textNodes = root => { const tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), a = []; while (tw.nextNode()) a.push(tw.currentNode); return a; };
    const rowsEl = $$('.dict > div[data-i]', main).map(el => {
      const e = list[+el.dataset.i];
      const r = { el, subj: subjOf(e), nmLen: e.name.length, key: (e.name + ' ' + stripTags(e.def)).toLowerCase(), nm: $('.nm', el), df: $('.df', el), nmH: null, dfH: null, vis: true, ord: '', tn: null };
      r.nmH = r.nm.innerHTML; r.dfH = r.df.innerHTML;
      if (HL) r.tn = textNodes(el).filter(n => !n.parentNode.closest('.src')).map(n => ({ n, lo: n.nodeValue.toLowerCase() }));
      return r;
    });
    const input = $('.filter', main), cnt = $('.fcount', main), none = $('.fnone', main), fsearch = $('.fsearch', main);
    let sf = 'all', marked = [], raf = 0, lastKey = null;
    const hlRanges = words => {
      const ranges = [];
      for (const r of rowsEl) {
        if (!r.vis) continue;
        for (const { n, lo } of r.tn) {
          let i = 0;
          while (true) {
            let best = -1, bw = 0;
            for (const w of words) { const j = lo.indexOf(w, i); if (j >= 0 && (best < 0 || j < best)) { best = j; bw = w.length; } }
            if (best < 0) break;
            const rg = new Range(); rg.setStart(n, best); rg.setEnd(n, best + bw); ranges.push(rg); i = best + bw;
          }
        }
      }
      return ranges;
    };
    const apply = () => {
      raf = 0;
      const v = input.value.trim().toLowerCase();
      const key = sf + '\n' + v;
      if (key === lastKey) return;                       // 같은 조건이면 아무것도 안 함
      lastKey = key;
      const words = v.split(/\s+/).filter(Boolean);
      if (!HL) { marked.forEach(r => { r.nm.innerHTML = r.nmH; r.df.innerHTML = r.dfH; }); marked = []; }
      let shown = 0;
      for (const r of rowsEl) {
        const ok = (sf === 'all' || r.subj.includes(sf)) && words.every(w => r.key.includes(w));
        if (ok !== r.vis) { r.vis = ok; r.el.hidden = !ok; }
        if (!ok) continue;
        // 이름이 입력어로 시작 → 이름에 포함 → 설명에만 있음 순서 (같은 순위 안에서는 처음 나온 순서)
        const nmLo = r.key.slice(0, r.nmLen);
        const ord = !words.length ? '' : nmLo.startsWith(words[0]) ? '0' : words.every(w => nmLo.includes(w)) ? '1' : '2';
        if (ord !== r.ord) { r.ord = ord; r.el.style.order = ord; }
        shown++;
        if (!HL && words.length && shown <= 80) { markText(r.nm, v); markText(r.df, v); marked.push(r); }
      }
      if (HL) { CSS.highlights.delete('dictmark'); if (words.length) CSS.highlights.set('dictmark', new Highlight(...hlRanges(words))); }
      cnt.textContent = words.length || sf !== 'all' ? `${shown} / ${rowsEl.length}` : '';
      none.hidden = shown > 0 || !rowsEl.length;
      fsearch.href = `#/search?q=${encodeURIComponent(input.value.trim())}`;
    };
    const schedule = () => { if (!raf) raf = requestAnimationFrame(apply); };
    input.addEventListener('input', e => { if (!e.isComposing) schedule(); });
    input.addEventListener('compositionend', schedule);                    // 한글 조합이 끝났을 때
    input.addEventListener('keydown', e => { if (e.key === 'Escape') { input.value = ''; schedule(); } });
    $$('.chip', main).forEach(c => c.addEventListener('click', () => { sf = c.dataset.s; $$('.chip', main).forEach(x => x.classList.toggle('on', x === c)); schedule(); }));
    if (params && params.get('f')) { input.value = params.get('f'); apply(); }
    input.focus();
  }
  function linksPage() {
    const rows = IDX.links;
    let h = `<div class="page"><h1>🔗 과목 연결 지도</h1><p class="sub">교시 노트의 <b>연결</b> 칸에 적은 링크를 모은 곳. 나중 과목을 공부하다 “이건 C 에서 뭐였지?” 를 따라가는 길.</p>`;
    if (!rows.length) h += `<div class="empty">아직 연결이 없습니다. 노트의 교시 끝에 <code>**연결**</code> 칸을 만들고 <code>- [C D3·5교시 volatile](#/c/3/5) — 레지스터 접근에 그대로 쓰임</code> 처럼 적으면 여기에 모입니다.</div>`;
    const by = {};
    rows.forEach(r => { const k = r.slice(0, 3).join('|'); (by[k] = by[k] || []).push(r); });
    Object.values(by).forEach(g => {
      const [s, d, n] = g[0];
      h += `<div class="group-h"><a href="${href(s, d, n)}">${loc(s, d, n)} · ${esc((lessonMeta(s, d, n) || {}).title || '')}</a></div><div class="hits">` +
        g.map(r => `<a class="hit" href="${esc(r[4])}">→ ${esc(r[3])}</a>`).join('') + '</div>';
    });
    main.innerHTML = h + '</div>';
  }

  /* ---------- 퀴즈 ---------- */
  function recordResult(key, ok) {
    const wrong = store.get('wrong', {});
    if (ok) delete wrong[key]; else wrong[key] = Date.now();
    store.set('wrong', wrong);
  }
  async function renderQuiz(params) {
    const s = sById(params.get('s')) ? params.get('s') : 'c', dsel = params.get('d') || 'all', mode = params.get('m') || 'rand';
    main.innerHTML = '<div class="empty">문항 불러오는 중…</div>';
    const my = ROUTE_N;
    let data; try { data = await loadSubject(s); } catch (e) { if (my === ROUTE_N) main.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
    if (my !== ROUTE_N) return;
    const wrong = store.get('wrong', {});
    let pool = [];
    data.days.forEach(D => D.lessons.forEach(L => {
      if (dsel !== 'all' && +dsel !== D.n) return;
      L.quiz.forEach((q, i) => pool.push({ q, key: `${s}|${D.n}|${L.n}|${i}`, d: D.n, n: L.n, i }));
    }));
    if (mode === 'wrong') pool = pool.filter(p => wrong[p.key]);
    else if (mode === 'rand') { for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; } pool = pool.slice(0, 10); }
    const nWrong = Object.keys(wrong).filter(k => k.startsWith(s + '|')).length;
    const S = sById(s);
    let h = `<div class="page"><h1>📝 퀴즈</h1><p class="sub">worksheet 문항으로 연습. 틀린 문항은 오답 노트에 남고, 맞히면 빠진다 (이 브라우저에 저장).</p>
      <div class="quiz-top"><select id="qs">${SUBJ.map(x => `<option value="${x.id}" ${x.id === s ? 'selected' : ''}>${esc(x.name)}</option>`).join('')}</select>
      <select id="qd"><option value="all">전체 Day</option>${S.days.map(D => `<option value="${D.n}" ${String(D.n) === dsel ? 'selected' : ''}>Day ${D.n} · ${esc(D.title)}</option>`).join('')}</select>
      <select id="qm"><option value="rand" ${mode === 'rand' ? 'selected' : ''}>랜덤 10문제</option><option value="all" ${mode === 'all' ? 'selected' : ''}>전부 순서대로</option><option value="wrong" ${mode === 'wrong' ? 'selected' : ''}>오답 노트 (${nWrong})</option></select>
      <button class="btn pri" id="qgo">새로 출제</button><span class="score" id="score"></span></div>`;
    if (!pool.length) h += `<div class="empty">${mode === 'wrong' ? '오답 노트가 비어 있습니다 👍' : '문항이 없습니다.'}</div>`;
    h += pool.map((p, k) => quizCard(p.q, k, p.key).replace('<div class="q-p">', `<div class="crumb"><a href="${href(s, p.d, p.n, 'q' + p.i)}">${loc(s, p.d, p.n)} · Q${p.i + 1}</a></div><div class="q-p">`)).join('');
    main.innerHTML = h + '</div>';
    highlightIn(main);
    let right = 0, tried = 0;
    bindQuiz(main, pool.map(p => p.q), (key, ok) => { recordResult(key, ok); tried++; if (ok) right++; $('#score').textContent = `${right} / ${tried} 정답`; });
    const go = () => { location.hash = `#/quiz?s=${$('#qs').value}&d=${$('#qd').value}&m=${$('#qm').value}&r=${Date.now() % 1e5}`; };
    $('#qgo').addEventListener('click', go);
    $('#qs').addEventListener('change', () => { $('#qd').value = 'all'; go(); });
    $('#qd').addEventListener('change', go); $('#qm').addEventListener('change', go);
  }

  function notFound() { main.innerHTML = '<div class="empty">페이지를 찾지 못했습니다. <a href="#/">홈으로</a></div>'; }

  /* ---------- 라우터 ---------- */
  let ROUTE_N = 0;                                                             // 늦게 끝난 이전 페이지가 화면을 덮어쓰지 않게
  function route() {
    ROUTE_N++;
    const raw = location.hash.replace(/^#/, '') || '/';
    const [path, qs] = raw.split('?'); const params = new URLSearchParams(qs || '');
    const seg = path.split('/').filter(Boolean);
    document.body.classList.remove('menu', 'side-peek'); $('#scrim').hidden = true;
    const fo = $('.figov'); if (fo) fo.remove();
    closePeek(); CX = null;
    if (typeof CSS !== 'undefined' && CSS.highlights) CSS.highlights.delete('dictmark');
    $$('.top-nav a').forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#/' + (seg[0] || '')));
    let cur = null;
    if (!seg.length) renderHome();
    else if (seg[0] === 'search') { qIn.value = params.get('q') || ''; renderSearch(params.get('q') || '', params.get('k')); }
    else if (seg[0] === 'terms' || seg[0] === 'funcs') dictPage(seg[0], params);
    else if (seg[0] === 'links') linksPage();
    else if (seg[0] === 'quiz') renderQuiz(params);
    else if (sById(seg[0]) && seg.length >= 3) { cur = { s: seg[0], d: +seg[1], n: +seg[2] }; renderLesson(cur.s, cur.d, cur.n, params); }
    else if (sById(seg[0])) { cur = { s: seg[0] }; renderSubject(seg[0]); }
    else notFound();
    renderSide(cur);
    if (!(cur && cur.n)) window.scrollTo(0, 0);
    const t = cur && cur.n ? lessonMeta(cur.s, cur.d, cur.n) : null;
    document.title = t ? `${loc(cur.s, cur.d, cur.n)} ${t.title} — 노트 정리` : '노트 정리';
  }
  window.addEventListener('hashchange', route);

  // 복사 버튼, 메뉴, 테마
  document.addEventListener('click', e => {
    const b = e.target.closest('[data-copy]'); if (!b) return;
    const code = b.closest('.cb').querySelector('code').textContent;
    (navigator.clipboard ? navigator.clipboard.writeText(code) : Promise.reject()).then(() => { b.textContent = '복사됨'; setTimeout(() => (b.textContent = '복사'), 1200); }, () => { b.textContent = '실패'; });
  });
  const narrow = () => matchMedia('(max-width: 900px)').matches;
  /* 좌측 목차: 데스크톱은 ☰ 또는 목차 위에 마우스가 있을 때만 펼침 (본문 위에 겹쳐 뜸)
   * ☰ → 목차로 옮겨 가는 사이 닫히지 않게 잠깐 기다린다. 터치는 ☰ 클릭으로 열고 닫기, 모바일은 서랍 */
  const menuBtn = $('#menuBtn'); let sideTimer = 0;
  const sideShow = () => { if (narrow()) return; clearTimeout(sideTimer); document.body.classList.add('side-peek'); menuBtn.setAttribute('aria-expanded', 'true'); };
  const sideHide = (delay = 250) => { if (narrow()) return; clearTimeout(sideTimer); sideTimer = setTimeout(() => { document.body.classList.remove('side-peek'); menuBtn.setAttribute('aria-expanded', 'false'); }, delay); };
  [menuBtn, side].forEach(el => { el.addEventListener('mouseenter', sideShow); el.addEventListener('mouseleave', () => sideHide()); });
  side.addEventListener('focusin', sideShow);
  side.addEventListener('focusout', e => { if (!side.contains(e.relatedTarget)) sideHide(0); });
  menuBtn.addEventListener('click', () => {
    if (narrow()) { const o = document.body.classList.toggle('menu'); $('#scrim').hidden = !o; return; }
    const touch = matchMedia('(hover: none)').matches;                   // 마우스가 없으면 클릭으로 열고 닫기
    if (touch && document.body.classList.contains('side-peek')) sideHide(0); else sideShow();
  });
  menuBtn.setAttribute('aria-expanded', 'false');
  try { localStorage.removeItem('wiki.sideOff'); localStorage.removeItem('wiki.noteView'); } catch (e) { /* 예전 상태 정리 */ }
  $('#dictBtn').addEventListener('click', () => (dictIsOpen() && rTab === 'dict') ? rpSet(false) : rpSet(true, 'dict', true));
  $('#codeBtn').addEventListener('click', () => (dictIsOpen() && rTab === 'code') ? rpSet(false) : rpSet(true, 'code'));
  document.addEventListener('click', e => { if (e.target.closest('[data-code-list]')) { CODE.view = 'list'; rpSet(true, 'code'); } });
  if (store.get('dictOn', false)) rpSet(true);
  $('#scrim').addEventListener('click', () => { document.body.classList.remove('menu'); $('#scrim').hidden = true; });
  $('#themeBtn').addEventListener('click', () => {
    const r = document.documentElement; const dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    r.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('wiki.theme', r.dataset.theme); } catch (e) { /* 무시 */ }
  });
  route();
})();
