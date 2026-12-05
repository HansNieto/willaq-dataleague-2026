/* Willaq · herramienta para la jefatura de campañas y los asesores de crédito de consumo.
   Vistas: Inicio (tablero), Lista de acción (en vivo + ficha del cliente), Segmentos y Planificador. Sin librerías.
   Datos: window.RADAR (datos.js, generado por analisis/plataforma_datos.py). Los eventos en vivo son simulados. */
(() => {
'use strict';
const R = window.RADAR;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const RM = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if (!R) { $('#loading').textContent = 'No se pudieron cargar los datos (datos.js).'; return; }

/* ---------------- formatos ---------------- */
const fmt = (n, d = 0) => {
  const s = Math.abs(n).toFixed(d), parts = s.split('.');
  const neg = n < 0 && Number(s) !== 0;
  return (neg ? '−' : '') + parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',') + (parts[1] ? '.' + parts[1] : '');
};
const pct = (x, d = 0) => fmt(x * 100, d) + '%';
const soles = (v, full) => {
  const a = Math.abs(v), sg = v < 0 && a >= 0.5 ? '−' : '';
  if (full || a < 1e4) return sg + 'S/ ' + fmt(a);
  if (a < 1e6) return sg + 'S/ ' + trim(fmt(a / 1e3, a < 1e5 ? 1 : 0)) + ' mil';
  return sg + 'S/ ' + trim(fmt(a / 1e6, a < 1e8 ? 1 : 0)) + ' M';
};
const trim = x => x.replace(/\.0+(?=\D|$)/, '').replace(/(\.\d*?)0+(?=\D|$)/, '$1');
const solesT = v => {
  const a = Math.abs(v), sg = v < 0 ? '−' : '';
  if (a === 0) return 'S/ 0';
  if (a < 1e3) return sg + 'S/ ' + fmt(a);
  if (a < 1e6) return sg + 'S/ ' + trim(fmt(a / 1e3, 1)) + ' mil';
  return sg + 'S/ ' + trim(fmt(a / 1e6, 2)) + ' M';
};
const two = x => String(x).padStart(2, '0');
const hhmmss = d => two(d.getHours()) + ':' + two(d.getMinutes()) + ':' + two(d.getSeconds());
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const median = a => { if (!a.length) return 0; const s = Float64Array.from(a).sort(), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

/* ---------------- pixel art ---------------- */
const SPR = {
  logo: ['############', '#..........#', '#.########.#', '#.#......#.#', '#.#.####.#.#', '#.#.#rr#.#.#',
         '#.#.#rr#.#.#', '#.#.####.#.#', '#.#......#.#', '#.########.#', '#..........#', '############'],
  bell: ['.....##.....', '....####....', '...######...', '..########..', '..########..', '..########..',
         '..########..', '.##########.', '############', '............', '.....##.....', '............'],
  bolt: ['.......###..', '......###...', '.....###....', '....###.....', '...########.', '..########..',
         '.......###..', '......###...', '.....###....', '....###.....', '...##.......', '..#.........'],
  cal: ['..#.....#...', '############', '#..........#', '############', '#..........#', '#.##.##.##.#',
        '#..........#', '#.##.##.##.#', '#..........#', '#.##.##....#', '#..........#', '############'],
  play: ['..#.........', '..##........', '..###.......', '..####......', '..#####.....', '..######....',
         '..######....', '..#####.....', '..####......', '..###.......', '..##........', '..#.........'],
  pause: ['............', '..###..###..', '..###..###..', '..###..###..', '..###..###..', '..###..###..',
          '..###..###..', '..###..###..', '..###..###..', '..###..###..', '..###..###..', '............'],
  chat: ['............', '############', '#..........#', '#.########.#', '#..........#', '#.######...#',
         '#..........#', '############', '..##........', '..#.........', '.#..........', '............']
};
function sprite(svg, name) {
  const m = SPR[name]; if (!m) return;
  let s = '';
  m.forEach((row, y) => Array.from(row).forEach((ch, x) => {
    if (ch === '.') return;
    s += `<rect x="${x}" y="${y}" width="1.02" height="1.02" fill="${ch === '#' ? 'currentColor' : ch === 'r' ? '#004ff5' : '#ffffff'}"/>`;
  }));
  svg.setAttribute('viewBox', `0 0 ${m[0].length} ${m.length}`);
  svg.setAttribute('shape-rendering', 'crispEdges');
  svg.innerHTML = s;
}
$$('svg[data-sprite]').forEach(s => sprite(s, s.dataset.sprite));

/* ---------------- grupos, ofertas y clientes ---------------- */
const GN = ['Acelerar aprobación', 'Defender ya', 'Ampliar', 'Vigilar', 'No contactar'];
const GS = ['Acelerar', 'Defender', 'Ampliar', 'Vigilar', 'No contactar'];
const GD = [
  'El banco actualizó su ingreso: ya pidieron una evaluación de crédito.',
  'Necesitan crédito y tienen deuda en otras entidades: si no los llamas, desembolsan allá.',
  'Necesitan crédito y ya concentran su deuda en el banco.',
  'Probabilidad media de sacar un crédito este mes.',
  'Probabilidad baja de sacar un crédito este mes.'
];
const GOF = ['Cerrar hoy la solicitud en curso', 'Compra de deuda o préstamo preaprobado', 'Ampliación o refinanciamiento', 'Llamar solo si aparece un disparador', 'Sin campaña este mes'];
const OFN = { cierre: 'Cerrar la solicitud en curso', compra: 'Compra de deuda', pre: 'Préstamo preaprobado', amp: 'Ampliación o refinanciamiento', esp: 'Esperar disparador', no: 'No contactar' };
const GUION = {
  cierre: 'Su solicitud ya está en evaluación: priorízala hoy y confirma monto y fecha de desembolso.',
  compra: 'Le ofrecemos traer su deuda de otras entidades al banco, en una sola cuota y con una tasa preferente.',
  pre: 'Tiene un préstamo preaprobado con desembolso inmediato en su cuenta.',
  amp: 'Puede ampliar su crédito actual o refinanciarlo con una mejor tasa.',
  esp: 'Aún no llamar: Willaq avisará cuando aparezca una señal de necesidad.',
  no: 'Sin campaña este mes: su necesidad de crédito es baja.'
};
const EST = ['Pendiente', 'Contactado', 'Agendado', 'No interesado'];
const EVN = ['', 'Ingreso actualizado', 'Uso de tarjeta cambió', 'Nueva entidad de consumo', 'Deuda subió más de 10%'];
const EVF = ['', '', 'cambió el uso de sus tarjetas', 'abrió deuda de consumo en una entidad más', 'su deuda en el sistema subió más de 10%'];

const C = R.clientes, N = C.id.length;
const IDS = C.id.map(v => 'DL' + v);
const evR = Object.fromEntries(R.eventos.map(e => [e.id, e]));
const BASE = R.meta.base_ago;
const odds = p => p / (1 - p);
// segmento de planificación: fila = rango de probabilidad al corte (los datos vienen ordenados de mayor a menor); columna = parte de la deuda en el banco
const ROWS = [['Muy alta', 'top 10%'], ['Alta', '10–30%'], ['Media', '30–60%'], ['Baja', '60–100%']];
const COLS = ['≤25%', '26–50%', '51–74%', '75–99%', '100%'];
const ROW = new Uint8Array(N), COL = new Uint8Array(N);
for (let i = 0; i < N; i++) {
  const u = i / N, s = C.sow[i];
  ROW[i] = u < 0.1 ? 0 : u < 0.3 ? 1 : u < 0.6 ? 2 : 3;
  COL[i] = s <= 25 ? 0 : s <= 50 ? 1 : s < 75 ? 2 : s < 100 ? 3 : 4;
}

const P0 = Int16Array.from(C.p), G0 = Uint8Array.from(C.g);
const S = {
  P: Int16Array.from(C.p), G: Uint8Array.from(C.g), EV: new Uint8Array(N), ING: new Int32Array(N), ST: new Uint8Array(N),
  SEQ: new Int32Array(N), FL: new Float64Array(N), pos: new Int32Array(N), order: [], EVI: new Map(),
  seq: 0, nEv: 0, nUp: 0, unread: 0, feed: [], auto: null,
  f: -1, q: '', off: '', al: false, pen: false, seg: null, camp: null, page: 0, open: -1
};
const P30 = P0[Math.floor(N * 0.3)], P60 = P0[Math.floor(N * 0.6)];
function resort() {
  const P = S.P, Q = S.SEQ;
  S.order.sort((a, b) => P[b] - P[a] || Q[b] - Q[a] || a - b);
  S.order.forEach((i, k) => { S.pos[i] = k; });
}
S.order = Array.from({ length: N }, (_, i) => i); resort();
const regroup = i => S.G[i] === 0 ? 0 : S.P[i] >= P30 ? (C.sow[i] < 75 ? 1 : 2) : S.P[i] >= P60 ? 3 : 4;
const counts = () => { const c = [0, 0, 0, 0, 0]; for (let i = 0; i < N; i++) c[S.G[i]]++; return c; };
const sumP = () => { let s = 0; for (let i = 0; i < N; i++) s += S.P[i]; return s / 1000; };

function offerKey(i) { const g = S.G[i]; return g === 0 ? 'cierre' : g === 1 ? (C.fu[i] > 200 ? 'compra' : 'pre') : g === 2 ? 'amp' : g === 3 ? 'esp' : 'no'; }
function trigK(i) { const e = S.EV[i], f = C.fl[i]; return e || (f & 3 ? 1 : f & 4 ? 2 : f & 8 ? 3 : f & 16 ? 4 : 0); }
function reasons(i, max = 3) {
  const r = [], f = C.fl[i], g = S.G[i], e = S.EV[i];
  if (f & 32) r.push('atraso de más de 30 días: validar con Riesgos');
  if (e === 1) r.push('el banco actualizó su ingreso a ' + soles(S.ING[i], true));
  else if (f & 3) r.push('el banco actualizó su ingreso: ya pidió una evaluación');
  if (e > 1) r.push(EVF[e] + ' (reporte RCC)');
  if (g === 4 && !e) {
    r.push('probabilidad baja: necesidad de crédito baja');
    if (C.sow[i] >= 100) r.push('toda su deuda ya está en el banco');
    return r.slice(0, max);
  }
  if (C.ne[i] >= 3 && C.sow[i] < 100) r.push(`deuda de consumo en ${C.ne[i]} entidades`);
  if (C.sow[i] < 50) r.push(`el banco tiene solo el ${C.sow[i]}% de su deuda`);
  if (C.fu[i] >= 200) r.push(`debe ${soles(C.fu[i] * 100)} en otras entidades`);
  if (C.tj[i] > 0) r.push(`usa ${soles(C.tj[i] * 100)} en tarjetas`);
  if (!e && (f & 4)) r.push('su uso de tarjetas cambió este mes');
  if (!e && (f & 8)) r.push('sumó una entidad este mes');
  if (!e && (f & 16)) r.push('su deuda en el sistema subió este mes');
  if (C.nd[i] >= 3) r.push(`ha tomado ${C.nd[i]} créditos con el banco en 5 años`);
  if (!r.length) r.push(g === 2 ? 'concentra su deuda en el banco' : 'alta probabilidad según Willaq');
  return r.slice(0, max);
}
function trigHtml(i) {
  const k = trigK(i);
  if (!k) return '<span class="muted">—</span>';
  return `<span class="ev ${k === 1 ? 'now' : ''}">${EVN[k]}</span><small class="evt">${k === 1 ? 'inmediato · banco' : 'mensual · RCC'}</small>`;
}

/* ---------------- utilidades de interfaz ---------------- */
let tt;
function toast(msg) {
  const t = $('#toast'); t.textContent = msg; t.classList.add('on');
  clearTimeout(tt); tt = setTimeout(() => t.classList.remove('on'), 3400);
}
const EMB = (() => { try { return window.self !== window.top; } catch (e) { return true; } })();
const csvCell = v => /[",\n;]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
function tableText(L, sep) {
  const head = ['prioridad', 'cliente', 'accion', 'probabilidad', 'disparador', 'oferta', 'motivo', 'estado'];
  const lines = [head.join(sep)];
  L.forEach(i => {
    const k = trigK(i);
    const row = [String(S.pos[i] + 1), IDS[i], GN[S.G[i]], (S.P[i] / 1000).toFixed(3), k ? EVN[k] : '', OFN[offerKey(i)], reasons(i).join(' · '), EST[S.ST[i]]];
    lines.push(sep === ',' ? row.map(csvCell).join(',') : row.map(v => v.replace(/\t/g, ' ')).join('\t'));
  });
  return lines.join('\n');
}
function download(L, name) {
  const blob = new Blob(['﻿' + tableText(L, ',')], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  toast(`Descargando ${fmt(L.length)} clientes en CSV.`);
}
async function copyRows(L) {
  const txt = tableText(L, '\t');
  let ok = false;
  try { await navigator.clipboard.writeText(txt); ok = true; } catch (e) {
    const ta = document.createElement('textarea'); ta.value = txt; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { ok = document.execCommand('copy'); } catch (e2) { ok = false; }
    ta.remove();
  }
  toast(ok ? `Copiados ${fmt(L.length)} clientes: pégalos en Excel.` : 'No se pudo copiar en este navegador.');
}
function rowHtml(i, now, full) {
  const g = S.G[i], p = S.P[i] / 1000, ok = offerKey(i);
  return `<tr class="rowb${S.FL[i] > now ? ' nuevo' : ''}${S.open === i ? ' rsel' : ''}${!full && g === 0 ? ' hot' : ''}" data-i="${i}" tabindex="0" aria-label="Abrir ficha de ${IDS[i]}">
    <td class="r" data-l="Prioridad"><span class="idc">#${fmt(S.pos[i] + 1)}</span></td>
    <td data-l="Cliente"><span class="idc">${IDS[i]}</span>${S.EV[i] ? '<span class="nv">nuevo</span>' : ''}</td>
    <td data-l="Acción"><span class="pchip g${g}">${GN[g]}</span></td>
    <td class="r" data-l="Prob."><div class="pb"><i style="width:${Math.round(p * 56)}px"></i><span>${pct(p)}</span></div></td>
    ${full ? `<td data-l="Disparador"${trigK(i) ? '' : ' class="nt"'}><span>${trigHtml(i)}</span></td>` : ''}
    <td data-l="Oferta"><div class="why"><b>${OFN[ok]}</b><span>${esc(reasons(i).join(' · '))}</span></div></td>
    ${full ? `<td data-l="Estado"><span class="est s${S.ST[i]}">${EST[S.ST[i]]}</span></td>` : ''}</tr>`;
}

/* =================================================================== INICIO */
// La estructura se arma una sola vez (así las animaciones no se reinician con cada alerta); después solo cambian las cifras.
const URG = ['Hoy', 'Esta semana', 'Este mes'];
const HF = { n: v => fmt(Math.round(v)), s: v => soles(v), p: v => pct(v) };
let homeBuilt = false;
function buildInicio() {
  $('#iTitle').innerHTML = '<span id="iSal"></span>. Este mes tienes <mark><span data-h="contact" data-fmt="n"></span></mark> clientes para contactar';
  $('#iFacts').innerHTML =
    `<div class="fact"><b class="num" data-h="n" data-fmt="n"></b><span>clientes con crédito vigente</span></div>
     <div class="fact acc"><b class="num" data-h="esp" data-fmt="n"></b><span>sacarán un crédito en octubre, en el banco o en otra entidad</span></div>
     <div class="fact"><b class="num" data-h="contact" data-fmt="n"></b><span>para contactar: Acelerar, Defender y Ampliar</span></div>
     <div class="fact blk"><b class="num" data-h="monto" data-fmt="s"></b><span>en créditos que pedirán tus clientes prioritarios</span></div>`;
  const hot = k => `<article class="gc u${k}">${k === 0 ? '<span class="shine" aria-hidden="true"></span>' : ''}
      <p class="hd"><i class="g${k}"></i>${GN[k]}<span class="urg"><i></i>${URG[k]}</span></p>
      <b class="num" data-h="c${k}" data-fmt="n"></b><p class="m">${GD[k]}</p><p class="of">→ ${GOF[k]}</p>
      <dl><div><dt>Prob. media</dt><dd data-h="pm${k}" data-fmt="p"></dd></div><div><dt>Sacarán crédito</dt><dd data-h="es${k}" data-fmt="n"></dd></div></dl>
      <button class="pfb" data-pf="${k}">Ver perfil del grupo</button>
      <button class="go" data-g="${k}">Abrir lista <span aria-hidden="true">→</span></button></article>`;
  const calm = k => `<article class="gcs u${k}"><p class="hd"><i class="g${k}"></i>${GN[k]}</p>
      <b class="num" data-h="c${k}" data-fmt="n"></b>
      <p class="m">Prob. media <b data-h="pm${k}" data-fmt="p"></b> · <b data-h="es${k}" data-fmt="n"></b> sacarán crédito · ${GOF[k]}. <button class="pfb" data-pf="${k}">Ver perfil</button></p>
      <button class="go" data-g="${k}">Ver clientes <span aria-hidden="true">→</span></button></article>`;
  $('#iPlan').innerHTML = `<p class="k pk">Contactar este mes · de mayor a menor urgencia</p><div class="plan3">${[0, 1, 2].map(hot).join('')}</div>
    <p class="k pk">Sin llamada por ahora</p><div class="plan2">${[3, 4].map(calm).join('')}</div>`;
  homeBuilt = true;
}
function setH(key, val) {
  $$(`#v-inicio [data-h="${key}"]`).forEach(el => {
    const f = HF[el.dataset.fmt], old = el.dataset.to;
    el.dataset.to = val;
    if (el._anim) return;
    el.textContent = f(val);
    if (old !== undefined && f(Number(old)) !== f(val) && el.classList.contains('num')) { el.classList.remove('bump'); void el.offsetWidth; el.classList.add('bump'); }
  });
}
// al entrar a Inicio las cifras suben desde cero y el número principal destella
function countUp() {
  const els = $$('#v-inicio [data-h]'), mk = $('#iTitle mark');
  if (RM || !els.length) return;
  const D = 1100; let t0 = null;
  els.forEach(el => { el._anim = true; });
  const step = now => {
    if (t0 === null) t0 = now;                    // el tiempo del primer cuadro puede ser anterior a la llamada
    const x = Math.max(0, Math.min(1, (now - t0) / D)), e = 1 - Math.pow(1 - x, 3);
    els.forEach(el => { el.textContent = HF[el.dataset.fmt](Number(el.dataset.to) * e); });
    if (x < 1) { requestAnimationFrame(step); return; }
    els.forEach(el => { el._anim = false; el.textContent = HF[el.dataset.fmt](Number(el.dataset.to)); });
    mk.classList.remove('flash1'); void mk.offsetWidth; mk.classList.add('flash1');
  };
  requestAnimationFrame(step);
}
function renderInicio() {
  if (!homeBuilt) buildInicio();
  const c = counts(), esp = sumP(), contact = c[0] + c[1] + c[2];
  let monto = 0; for (let i = 0; i < N; i++) if (S.G[i] <= 2) monto += S.P[i] * C.tk[i];
  monto = monto / 10;            // p ×1000 y ticket ÷100
  const h = new Date().getHours();
  $('#iSal').textContent = h < 12 ? 'Buenos días' : h < 19 ? 'Buenas tardes' : 'Buenas noches';
  $('#iSub').textContent = `De ${fmt(N)} clientes con crédito vigente, unos ${fmt(esp)} sacarán un crédito en octubre, en el banco o en otra entidad. Empieza por los ${fmt(c[0])} que ya están en evaluación.`;
  setH('contact', contact); setH('n', N); setH('esp', esp); setH('monto', monto);
  const pk = [0, 0, 0, 0, 0];
  for (let i = 0; i < N; i++) pk[S.G[i]] += S.P[i];
  for (let k = 0; k < 5; k++) { const e = pk[k] / 1000; setH('c' + k, c[k]); setH('pm' + k, c[k] ? e / c[k] : 0); setH('es' + k, e); }
  const top = []; for (const i of S.order) { if (!S.ST[i]) top.push(i); if (top.length === 5) break; }
  const now = performance.now();
  $('#iTop').innerHTML = top.map(i => rowHtml(i, now, false)).join('');
  renderFeedPanel();
}
function renderFeedPanel() {
  $('#aStats').innerHTML = `<div><b class="num">${fmt(S.feed.length)}</b><span>alertas hoy</span></div><div><b class="num">${fmt(S.nUp)}</b><span>clientes subieron de grupo</span></div>`;
  $('#aFeed').innerHTML = S.feed.length
    ? S.feed.slice(0, 6).map((e, k) => `<li class="${e.t === 'rcc' ? 'rcc' : ''}"><button data-fe="${k}"><time>${e.time}</time>${e.short}</button></li>`).join('')
    : '<li><span class="ie">Sin alertas todavía. Cuando el banco actualice el ingreso de un cliente o llegue el reporte RCC, aparecerán aquí.</span></li>';
}

/* =================================================================== LISTA DE ACCIÓN */
const PAGE = 25;
function filtered() {
  const q = S.q.replace(/\D/g, ''), out = [], seg = S.seg, camp = S.camp;
  for (const i of S.order) {
    if (S.f >= 0 && S.G[i] !== S.f) continue;
    if (S.off && offerKey(i) !== S.off) continue;
    if (S.al && !trigK(i)) continue;
    if (S.pen && S.ST[i]) continue;
    if (seg && (ROW[i] !== seg.r || COL[i] !== seg.c)) continue;
    if (camp && !camp.flag[i]) continue;
    if (q && String(C.id[i]).indexOf(q) < 0) continue;
    out.push(i);
  }
  return out;
}
function renderList() {
  const c = counts();
  const b = (f, lab, n, cls) => `<button data-f="${f}" aria-pressed="${S.f === f}">${cls ? `<i class="${cls}"></i>` : ''}${lab} <span class="num">${fmt(n)}</span></button>`;
  $('#vFil').innerHTML = b(-1, 'Todos', N) + GS.map((n, k) => b(k, n, c[k], 'g' + k)).join('');
  let chips = '';
  if (S.seg) chips += `<span class="fchip">Segmento: prob. ${ROWS[S.seg.r][0].toLowerCase()} · banco ${COLS[S.seg.c]}<button data-clr="seg" aria-label="Quitar filtro de segmento">✕</button></span> `;
  if (S.camp) chips += `<span class="fchip">${S.camp.label}<button data-clr="camp" aria-label="Quitar filtro de campaña">✕</button></span>`;
  $('#vChips').innerHTML = chips;
  const L = filtered(), pages = Math.max(1, Math.ceil(L.length / PAGE));
  if (S.page >= pages) S.page = pages - 1;
  $('#vCount').textContent = `${fmt(L.length)} clientes`;
  const now = performance.now();
  const rows = L.slice(S.page * PAGE, S.page * PAGE + PAGE).map(i => rowHtml(i, now, true)).join('');
  $('#vBody').innerHTML = rows || '<tr><td colspan="7" class="empty">Ningún cliente coincide con los filtros.</td></tr>';
  $('#vPag').innerHTML = `<span>Página ${fmt(S.page + 1)} de ${fmt(pages)}</span>
    <button data-pg="-1" ${S.page ? '' : 'disabled'}>← Anterior</button><button data-pg="1" ${S.page < pages - 1 ? '' : 'disabled'}>Siguiente →</button>`;
}
function renderLast() {
  const el = $('#vLast'), e = S.feed[0];
  if (!e) {
    el.className = 'last idle';
    el.innerHTML = '<time>--:--:--</time><b>Esperando eventos</b><p>Las alertas suben al cliente en la lista apenas llegan.</p>';
    return;
  }
  el.className = 'last'; void el.offsetWidth; el.classList.add('bump');
  el.innerHTML = `<time>${e.time}</time><b>${e.title}</b><p>${e.body}</p>${e.i >= 0 ? `<button class="ab" data-open="${e.i}">Abrir ficha →</button>` : ''}`;
}
function goList(opts) {
  Object.assign(S, { f: -1, off: '', al: false, pen: false, seg: null, camp: null, q: '', page: 0 }, opts || {});
  $('#vQ').value = ''; $('#vOf').value = S.off; $('#vAl').checked = S.al; $('#vPen').checked = S.pen;
  if (location.hash !== '#lista') location.hash = 'lista'; else renderList();
}

/* =================================================================== FICHA DEL CLIENTE */
let lastFocus = null;
function openFicha(i) {
  if (S.open < 0) lastFocus = document.activeElement;
  S.open = i;
  $('#drawer').hidden = false; $('#scrim').hidden = false; document.body.classList.add('lock');
  renderFicha();
  $('#dX').focus();
  markSel();
}
function closeFicha() {
  if (S.open < 0) return;
  S.open = -1;
  $('#drawer').hidden = true; $('#scrim').hidden = true; document.body.classList.remove('lock');
  markSel();
  if (lastFocus && document.contains(lastFocus)) lastFocus.focus();
}
function markSel() { $$('tr.rowb').forEach(t => t.classList.toggle('rsel', Number(t.dataset.i) === S.open)); }
function renderFicha() {
  const i = S.open; if (i < 0) return;
  const g = S.G[i], p = S.P[i] / 1000, ok = offerKey(i), f = C.fl[i], sh = !(f & 64), ev = S.EVI.get(i);
  const fu = C.fu[i] * 100, tj = C.tj[i] * 100, dtj = C.dtj[i] * 100, dsc = C.dsc[i] * 100, tk = C.tk[i] * 100;
  // el % viene redondeado: si queda algo afuera, no mostrar 100%
  const sc = (C.sc ? C.sc[i] : 0) * 100, sw = C.sow[i] >= 100 && fu > 0 ? 99 : C.sow[i];
  const delta = v => v === 0 ? 'igual que en agosto' : `${v > 0 ? '+' : '−'}${soles(Math.abs(v), true)} vs. agosto`;
  const monto = ok === 'compra' ? `<p class="mt">Deuda a trasladar: hasta<b>${soles(fu, true)}</b><small>lo que debe en otras entidades</small></p>`
    : ['cierre', 'pre', 'amp'].includes(ok) ? `<p class="mt">Monto de referencia<b>${soles(tk, true)}</b><small>su desembolso promedio con el banco</small></p>` : '';
  const ing = S.EV[i] === 1 ? `${soles(S.ING[i], true)}<small>antes ${soles(C.ing[i], true)}</small>` : soles(C.ing[i], true);
  $('#drawer').innerHTML = `
  <div class="dhead">
    <svg class="clip" viewBox="0 0 24 44" aria-hidden="true"><path d="M6 40V8a6 6 0 0 1 12 0v28a3 3 0 0 1-6 0V12" fill="none" stroke="#8c8c8c" stroke-width="2.5"/></svg>
    <button class="x" id="dX" aria-label="Cerrar ficha">✕</button>
    <p class="k">Expediente del cliente</p>
    <b class="idb" id="dId">${IDS[i]}</b>
    <div class="row"><span class="pchip g${g}">${GN[g]}</span><span>Prioridad <b>#${fmt(S.pos[i] + 1)}</b> de ${fmt(N)}</span>${S.ST[i] ? `<span class="stamp">${EST[S.ST[i]]}</span>` : ''}</div>
  </div>
  <div class="dbody">
    <div class="dprob"><b class="num">${pct(p)}</b><span>probabilidad de sacar un crédito en octubre, en el banco o en otra entidad</span><div class="bar1"><i style="width:${p * 100}%"></i></div></div>
    ${ev ? `<div class="dalert"><time>${ev.time} · alerta ${ev.src}</time>${esc(ev.text)}</div>` : ''}
    ${f & 32 ? '<div class="dwarn">Atraso de más de 30 días en el sistema: validar con Riesgos antes de ofrecer.</div>' : ''}
    <h4>Por qué ahora</h4>
    <ul class="dwhy">${reasons(i, 5).map(w => `<li>${esc(w)}</li>`).join('')}</ul>
    <h4>Oferta sugerida</h4>
    <div class="doffer"><b>${OFN[ok]}</b>${monto}<p class="guion">“${GUION[ok]}”</p></div>
    <h4>Su deuda</h4>
    <div class="sow" role="img" aria-label="El banco tiene el ${sw}% de su deuda">${sw > 0 ? `<i style="width:${sw}%"></i>` : ''}${sw < 100 ? '<em></em>' : ''}</div>
    <div class="sowl"><span>Banco ${sw}%</span><span>Otras entidades ${100 - sw}%</span></div>
    <dl class="dkv">
      <div class="full"><dt>Deuda total en el sistema</dt><dd>${soles(sc, true)}${sh ? `<small>${delta(dsc)}</small>` : ''}</dd></div>
      <div><dt>En otras entidades</dt><dd>${soles(fu, true)}<small>${fu > 0 ? 'lo que podría traer al banco' : 'toda su deuda está en el banco'}</small></dd></div>
      <div><dt>Uso de tarjetas</dt><dd>${soles(tj, true)}${sh ? `<small>${delta(dtj)}</small>` : ''}</dd></div>
      <div><dt>Entidades de consumo</dt><dd>${C.ne[i]}<small>en los últimos 3 meses</small></dd></div>
      <div><dt>Créditos con el banco</dt><dd>${C.nd[i]}<small>en los últimos 5 años</small></dd></div>
    </dl>
    <h4>Perfil</h4>
    <dl class="dkv">
      <div><dt>Edad</dt><dd>${C.ed[i]} años</dd></div>
      <div><dt>Ingreso declarado</dt><dd>${ing}</dd></div>
      <div><dt>Convenio por planilla</dt><dd>${f & 256 ? 'Sí' : 'No'}</dd></div>
      <div><dt>Estado</dt><dd>${EST[S.ST[i]]}</dd></div>
    </dl>
  </div>
  <div class="dfoot">
    <button class="btn acc" data-st="1">Registrar llamada</button>
    <button class="btn ol" data-st="2">Agendar</button>
    <button class="btn ol" data-st="3">No interesado</button>
    <button class="btn dk" id="dNext" style="grid-column:1/-1;justify-content:space-between">Siguiente cliente de la lista <span aria-hidden="true">→</span></button>
  </div>`;
}
function setEstado(st) {
  const i = S.open; if (i < 0) return;
  S.ST[i] = st;
  toast(`${IDS[i]}: ${EST[st].toLowerCase()}.`);
  renderFicha(); refresh();
}
function nextClient() {
  const L = filtered(), k = L.indexOf(S.open);
  let j = -1;
  for (let t = k + 1; t < L.length; t++) if (!S.ST[L[t]]) { j = L[t]; break; }
  if (j < 0) { toast('No hay más clientes pendientes con estos filtros.'); return; }
  openFicha(j);
}

/* =================================================================== EVENTOS EN VIVO (simulados) */
function renderBell() {
  const n = $('#bellN');
  n.hidden = !S.unread; n.textContent = S.unread > 99 ? '99+' : S.unread;
  n.classList.remove('bump'); void n.offsetWidth; n.classList.add('bump');
  const t = $('#tN'); t.hidden = !S.feed.length; t.textContent = S.feed.length > 99 ? '99+' : S.feed.length;
}
function renderPop() {
  $('#popList').innerHTML = S.feed.length
    ? S.feed.slice(0, 10).map((e, k) => `<li class="${e.t === 'rcc' ? 'rcc' : ''}"><button data-fe="${k}"><time>${e.time} · ${e.t === 'rcc' ? 'reporte mensual RCC' : 'aviso inmediato del banco'}</time>${e.title}</button></li>`).join('')
    : '<li><span class="ie">Sin alertas todavía.</span></li>';
}
function togglePop(open) {
  const p = $('#pop'), b = $('#bell');
  open = open === undefined ? p.hidden : open;
  p.hidden = !open; b.setAttribute('aria-expanded', String(open));
  if (open) { renderPop(); S.unread = 0; renderBell(); }
}
function openFeed(k) {
  const e = S.feed[k]; if (!e) return;
  togglePop(false);
  if (e.i >= 0) openFicha(e.i); else goList({ al: true });
}
function refresh() {
  if (cur === 'inicio') renderInicio();
  if (cur === 'lista') renderList();
}
function logEvent(e) {
  e.time = hhmmss(new Date());
  S.feed.unshift(e); S.feed.length = Math.min(S.feed.length, 50); S.unread++;
  renderBell(); renderLast(); renderFeedPanel(); refresh();
  if (!$('#pop').hidden) renderPop();
  if (S.open >= 0 && (e.i === S.open || (e.aff && e.aff.has(S.open)))) renderFicha();
}
function fireIngreso() {
  let i = -1;
  for (let t = 0; t < 400; t++) {
    const k = Math.floor(Math.random() * N);
    if (S.G[k] >= 3 && !S.EV[k] && !(C.fl[k] & 32)) { i = k; break; }
  }
  if (i < 0) return;
  const g0 = S.G[i], p0 = S.P[i], pos0 = S.pos[i], inc = C.ing[i] > 0 ? C.ing[i] : 2500;
  S.ING[i] = Math.round(inc * (1.1 + Math.random() * 0.25) / 10) * 10;
  S.P[i] = Math.round(evR.ingreso.tasa * 1000); S.G[i] = 0; S.EV[i] = 1; S.SEQ[i] = ++S.seq;
  S.FL[i] = performance.now() + 3200; S.nEv++; S.nUp++;
  resort();
  const time = hhmmss(new Date());
  S.EVI.set(i, { time, src: 'inmediata del banco', text: `El banco actualizó su ingreso: ${soles(inc, true)} → ${soles(S.ING[i], true)}. Suele pasar cuando el cliente pide un crédito.` });
  logEvent({
    t: 'ing', i,
    title: `${IDS[i]} pasó de ${GN[g0]} a ${GN[0]}`,
    body: `El banco actualizó su ingreso: ${soles(inc, true)} → ${soles(S.ING[i], true)} · probabilidad ${pct(p0 / 1000)} → ${pct(S.P[i] / 1000)} · prioridad #${fmt(pos0 + 1)} → #${fmt(S.pos[i] + 1)}`,
    short: `${IDS[i]} · ingreso actualizado → <b>Acelerar</b>`
  });
}
function fireRcc() {
  const W = [evR.tarjeta.n_sep, evR.entidad.n_sep, evR.deuda.n_sep], WT = W[0] + W[1] + W[2];
  const LR = { 2: odds(evR.tarjeta.tasa) / odds(BASE), 3: odds(evR.entidad.tasa) / odds(BASE), 4: odds(evR.deuda.tasa) / odds(BASE) };
  const now = performance.now(), time = hhmmss(new Date()), cnt = [0, 0, 0, 0, 0], aff = new Set();
  let n = 0, up = 0, dE = 0, tries = 0;
  while (n < 600 && tries < 40000) {
    tries++;
    const k = Math.floor(Math.random() * N);
    if (S.G[k] === 0 || S.EV[k]) continue;
    const r = Math.random() * WT, e = r < W[0] ? 2 : r < W[0] + W[1] ? 3 : 4;
    const p = Math.max(S.P[k], 5) / 1000, o = odds(p) * LR[e], np = Math.min(0.9, o / (1 + o)), g0 = S.G[k];
    dE += np - S.P[k] / 1000;
    S.P[k] = Math.round(np * 1000); S.EV[k] = e; S.SEQ[k] = ++S.seq; S.G[k] = regroup(k); S.FL[k] = now + 3200;
    S.EVI.set(k, { time, src: 'del reporte RCC', text: `Reporte de la central de riesgos: ${EVF[e]}. Probabilidad ${pct(p)} → ${pct(np)}.` });
    if (S.G[k] < g0) up++;
    cnt[e]++; n++; aff.add(k);
  }
  S.nEv += n; S.nUp += up; resort();
  logEvent({
    t: 'rcc', i: -1, aff,
    title: `Llegó el reporte RCC: ${fmt(n)} clientes con cambios`,
    body: `${fmt(up)} suben de grupo · tarjeta ${fmt(cnt[2])}, nueva entidad ${fmt(cnt[3])}, deuda +10% ${fmt(cnt[4])} · +${fmt(dE)} créditos esperados`,
    short: `Reporte RCC · ${fmt(n)} clientes · <b>${fmt(up)} suben</b>`
  });
  toast(`Reporte RCC procesado: ${fmt(n)} clientes con cambios, ${fmt(up)} suben de grupo.`);
}
function setAuto(on) {
  const b = $('#bAuto');
  if (on && !S.auto) { fireIngreso(); S.auto = setInterval(fireIngreso, 3500); }
  if (!on && S.auto) { clearInterval(S.auto); S.auto = null; }
  b.setAttribute('aria-pressed', String(!!S.auto));
  b.innerHTML = `<svg aria-hidden="true"></svg><span>${S.auto ? 'Pausar' : 'Automático'}</span>`;
  sprite($('svg', b), S.auto ? 'pause' : 'play');
}
function resetSim() {
  setAuto(false);
  S.P.set(P0); S.G.set(G0); S.EV.fill(0); S.ING.fill(0); S.SEQ.fill(0); S.FL.fill(0); S.ST.fill(0); S.EVI.clear();
  S.seq = 0; S.nEv = 0; S.nUp = 0; S.unread = 0; S.feed = []; S.page = 0;
  S.order = Array.from({ length: N }, (_, i) => i); resort();
  closeFicha(); renderBell(); renderLast(); renderFeedPanel(); refresh();
  toast('Simulación reiniciada: lista original del corte de septiembre.');
}

/* =================================================================== SEGMENTOS */
const SG = (() => {
  const n = [], sp = [];
  for (let r = 0; r < 4; r++) { n.push([0, 0, 0, 0, 0]); sp.push([0, 0, 0, 0, 0]); }
  for (let i = 0; i < N; i++) { n[ROW[i]][COL[i]]++; sp[ROW[i]][COL[i]] += P0[i] / 1000; }
  return { n, sp };
})();
const cellG = (r, c) => r < 2 ? (c < 3 ? 1 : 2) : r === 2 ? 3 : 4;
const CELL_OF = ['', 'Compra de deuda o préstamo preaprobado', 'Ampliación o refinanciamiento', 'Esperar un disparador', 'No contactar este mes'];
const CELL_WHY = ['',
  'Necesita crédito y tiene deuda en otras entidades: si no lo llamas, desembolsa allá.',
  'Necesita crédito y ya concentra su deuda en el banco: ampliar cuesta menos que captar.',
  'Probabilidad cercana al promedio: llamar solo cuando un disparador la suba.',
  'Probabilidad baja: el contacto cuesta más de lo que rinde.'];
const STOPS = [[0.06, [243, 246, 255]], [0.12, [219, 230, 255]], [0.2, [176, 200, 255]], [0.3, [127, 163, 255]], [0.42, [47, 107, 255]], [0.53, [0, 57, 179]]];
function heatCol(t) {
  if (t <= STOPS[0][0]) return `rgb(${STOPS[0][1]})`;
  for (let k = 1; k < STOPS.length; k++) {
    if (t <= STOPS[k][0]) {
      const [a, ca] = STOPS[k - 1], [b, cb] = STOPS[k], x = (t - a) / (b - a);
      return `rgb(${ca.map((v, j) => Math.round(v + (cb[j] - v) * x)).join(',')})`;
    }
  }
  return `rgb(${STOPS[STOPS.length - 1][1]})`;
}
let segSel = { r: 0, c: 0 };
function renderSegmentos() {
  let h = '<span></span>' + COLS.map(c => `<span class="ch">${c}</span>`).join('');
  ROWS.forEach(([nm, sb], r) => {
    h += `<span class="rh">${nm}<small class="small" style="font:400 11px var(--m)">${sb}</small></span>`;
    COLS.forEach((cl, c) => {
      const n = SG.n[r][c], t = n ? SG.sp[r][c] / n : 0, gi = cellG(r, c);
      h += `<button class="cell" data-r="${r}" data-c="${c}" style="background:${heatCol(t)};color:${t >= 0.4 ? '#fff' : 'var(--ink)'}" aria-pressed="false"
        aria-label="Probabilidad ${nm.toLowerCase()}, banco con ${cl} de su deuda: ${pct(t)} de probabilidad media, ${fmt(n)} clientes, ${GN[gi]}"
        title="${fmt(n)} clientes · probabilidad media ${pct(t, 1)} · ${GN[gi]}">
        <span class="tag">${GS[gi]}</span><b>${pct(t)}</b><small>${fmt(n)}</small></button>`;
    });
  });
  $('#heat').innerHTML = h;
  const grad = STOPS.map(([t, c]) => `rgb(${c}) ${((t - 0.06) / 0.47 * 100).toFixed(0)}%`).join(',');
  $('#sgLeg').innerHTML = `<span class="ramp">Probabilidad media <i style="background:linear-gradient(90deg,${grad})"></i></span><span class="small">baja → alta<span class="hide-m"> · número pequeño = clientes · etiqueta = acción sugerida</span></span>`;
  renderSegDet(segSel.r, segSel.c, true);
}
function renderSegDet(r, c, first) {
  segSel = { r, c };
  $$('#heat .cell').forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.r) === r && Number(b.dataset.c) === c)));
  const n = SG.n[r][c], sp = SG.sp[r][c], gi = cellG(r, c);
  const ed = [], ing = [], ne = [], fu = [];
  for (let i = 0; i < N; i++) if (ROW[i] === r && COL[i] === c) { ed.push(C.ed[i]); ing.push(C.ing[i]); ne.push(C.ne[i]); fu.push(C.fu[i] * 100); }
  const det = $('#sgDet');
  if (!first) { det.classList.remove('swap'); void det.offsetWidth; det.classList.add('swap'); }
  det.innerHTML = `<p class="k">Segmento seleccionado</p>
    <h3 style="margin-top:6px">Probabilidad ${ROWS[r][0].toLowerCase()} (${ROWS[r][1]}) · el banco tiene ${COLS[c]} de su deuda</h3>
    <div class="kv3"><div><b class="num">${fmt(n)}</b><span>clientes</span></div><div><b class="num">${n ? pct(sp / n) : '—'}</b><span>probabilidad media</span></div><div><b class="num">${fmt(sp)}</b><span>sacarán un crédito</span></div></div>
    <p class="k" style="margin-top:16px">Perfil típico (mediana)</p>
    <dl class="prof"><div><dt>Edad</dt><dd>${fmt(median(ed))} años</dd></div><div><dt>Ingreso</dt><dd>${soles(median(ing), true)}</dd></div>
      <div><dt>Entidades de consumo</dt><dd>${fmt(median(ne))}</dd></div><div><dt>Deuda en otras entidades</dt><dd>${soles(median(fu), true)}</dd></div></dl>
    <div class="act"><p class="k">Acción · ${GN[gi]}</p><b>${CELL_OF[gi]}</b><p>${CELL_WHY[gi]}</p>
      <button class="btn" data-seg="${r},${c}">Ver ${fmt(n)} clientes <span aria-hidden="true">→</span></button></div>`;
}

/* =================================================================== PLANIFICADOR */
const SIM = { mode: 'prob', ex: false, q: 30, c: 15, a: 0.2, m: 0.03, cache: {} };
const DEF = { q: 30, c: 15, a: 20, m: 3 };
const PP = Float64Array.from(C.p, v => v / 1000), TKV = Float64Array.from(C.tk, v => v * 100);
let ORD_VAL = null;
function curve(mode, ex) {
  const key = mode + (ex ? 1 : 0);
  if (SIM.cache[key]) return SIM.cache[key];
  if (mode === 'valor' && !ORD_VAL) ORD_VAL = Array.from({ length: N }, (_, i) => i).sort((a, b) => PP[b] * TKV[b] - PP[a] * TKV[a] || a - b);
  const el = [];
  for (let k = 0; k < N; k++) { const i = mode === 'valor' ? ORD_VAL[k] : k; if (ex && (C.fl[i] & 32)) continue; el.push(i); }
  const M = el.length, c1 = new Float64Array(M + 1), c2 = new Float64Array(M + 1);
  for (let k = 0; k < M; k++) { const i = el[k]; c1[k + 1] = c1[k] + PP[i]; c2[k + 1] = c2[k] + PP[i] * TKV[i]; }
  const K = new Int32Array(101), S1 = new Float64Array(101), S2 = new Float64Array(101);
  for (let q = 0; q <= 100; q++) { const k = Math.round(M * q / 100); K[q] = k; S1[q] = c1[k]; S2[q] = c2[k]; }
  return (SIM.cache[key] = { M, K, S1, S2, el });
}
function simModel() {
  const cv = curve(SIM.mode, SIM.ex), am = SIM.a * SIM.m, mean = cv.S2[100] / cv.M;
  const gain = q => am * cv.S2[q] - SIM.c * cv.K[q];
  const rnd = q => cv.K[q] * (am * mean - SIM.c);
  let best = 1;
  for (let q = 1; q <= 100; q++) if (gain(q) > gain(best)) best = q;
  return { cv, gain, rnd, best };
}
function ticks(lo, hi, n) {
  const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), e = raw / mag;
  const step = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * mag, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}
function renderSim() {
  $('#sQo').textContent = `${SIM.q}%`;
  const { cv, gain, rnd, best } = simModel(), q = SIM.q, K = cv.K[q], s1 = cv.S1[q], s2 = cv.S2[q], g = gain(q);
  const big = $('#sBig'); big.textContent = soles(g); big.classList.toggle('neg', g < 0);
  const gb = gain(best);
  $('#sOpt').innerHTML = gb > 0
    ? `Óptimo: contactar al <b>${best}%</b> de mayor prioridad (${fmt(cv.K[best])} clientes) → <b>${soles(gb)}</b>.${q === best ? ' Estás en el óptimo.' : ''}`
    : 'Con estos supuestos ninguna campaña es rentable: baja el costo por contacto o sube el margen.';
  $('#sKv').innerHTML = [
    [fmt(K), 'clientes a contactar'], [fmt(s1), 'sacarán un crédito'], [fmt(s1 * SIM.a), 'aceptarán tu oferta'],
    [soles(s2 * SIM.a), 'monto colocado'], [soles(K * SIM.c), 'costo de la campaña'], [pct(s1 / cv.S1[100]), 'de los créditos del mes, a tu alcance']
  ].map(([b, s]) => `<div><b class="num">${b}</b><span>${s}</span></div>`).join('');
  const r = rnd(q);
  $('#sCmp').textContent = `Sin priorizar (llamando al azar a ${fmt(K)} clientes): ${soles(r)}. Willaq suma ${soles(g - r)} más.`;
  // prueba real: en agosto (mes que el modelo no vio) qué parte de los que sí desembolsaron caía en el q% de mayor prioridad
  const capA = ((R.curvas[SIM.mode] && R.curvas[SIM.mode].captura) || R.curvas.prob.captura)[q - 1];
  $('#sAgo').innerHTML = `<span class="tg">Prueba con agosto</span>En agosto, un mes que el modelo no vio, llamar al ${q}% de mayor prioridad llegaba al <b>${pct(capA)}</b> de los clientes que sí sacaron un crédito. Al azar: ${q}%.`;
  $('#sStrip').innerHTML = `<span>${q}% · ${fmt(K)} clientes</span><span>${soles(g)}</span>`;
  $('#sDl').hidden = EMB;
  drawSim();
}
function drawSim() {
  const svg = $('#sSvg'), fig = svg.parentNode;
  if (!fig.clientWidth) return;
  const W = Math.max(260, fig.clientWidth), H = fig.clientHeight;
  const { gain, rnd, best, cv } = simModel();
  const narrow = W < 480, Rr = 16, T = 18, B = 30;
  const g = [], r = [];
  for (let q = 0; q <= 100; q++) { g.push(gain(q)); r.push(rnd(q)); }
  let lo = Math.min(0, ...g, ...r), hi = Math.max(0, ...g, ...r);
  const pad = (hi - lo) * 0.1 || 1; hi += pad; if (lo < 0) lo -= pad * 0.6;
  const TK = ticks(lo, hi, narrow ? 3 : 4), lab = TK.map(solesT);
  const L = 14 + 7.4 * Math.max(...lab.map(x => x.length));
  const xs = q => L + (W - L - Rr) * q / 100, ys = v => T + (H - T - B) * (hi - v) / (hi - lo);
  let s = '';
  TK.forEach((v, k) => {
    s += `<line class="${v === 0 ? 'z' : 'gl'}" x1="${L}" x2="${W - Rr}" y1="${ys(v)}" y2="${ys(v)}"/>`;
    s += `<text class="tx" x="${L - 8}" y="${ys(v) + 4}" text-anchor="end">${lab[k]}</text>`;
  });
  [0, 25, 50, 75, 100].forEach(q => { s += `<text class="tx" x="${xs(q)}" y="${H - 9}" text-anchor="${q === 0 ? 'start' : q === 100 ? 'end' : 'middle'}">${q}%</text>`; });
  const path = arr => arr.map((v, q) => `${q ? 'L' : 'M'}${xs(q).toFixed(1)},${ys(v).toFixed(1)}`).join('');
  s += `<path class="lz" d="${path(r)}"/><path class="lm" d="${path(g)}"/>`;
  const q = SIM.q;
  s += `<line class="cur" x1="${xs(q)}" x2="${xs(q)}" y1="${T}" y2="${H - B}"/><rect x="${xs(q) - 5}" y="${ys(g[q]) - 5}" width="10" height="10" fill="#004ff5" stroke="#fff" stroke-width="2"/>`;
  if (gain(best) > 0) {
    const bx = xs(best), by = ys(g[best]), right = bx > W - 150;
    s += `<rect class="op" x="${bx - 6}" y="${by - 6}" width="12" height="12"/>`;
    s += `<text class="ot" x="${right ? bx - 12 : bx + 12}" y="${by - 10}" text-anchor="${right ? 'end' : 'start'}">Óptimo · ${best}%</text>`;
  }
  s += `<line class="xh" id="sX" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>`;
  s += `<rect id="sHit" x="${L}" y="0" width="${W - L - Rr}" height="${H}" fill="transparent" style="cursor:crosshair"/>`;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = s;
  const hit = $('#sHit', svg), xl = $('#sX', svg), tip = $('#sTip');
  const qAt = ev => { const b = svg.getBoundingClientRect(); return Math.max(1, Math.min(100, Math.round((ev.clientX - b.left - L) / (W - L - Rr) * 100))); };
  hit.addEventListener('pointermove', ev => {
    const qq = qAt(ev), x = xs(qq);
    xl.setAttribute('x1', x); xl.setAttribute('x2', x); xl.setAttribute('visibility', 'visible');
    tip.hidden = false;
    tip.innerHTML = `Contactar ${qq}% · ${fmt(cv.K[qq])} clientes<br>Con Willaq: ${soles(g[qq])}<br>Al azar: ${soles(r[qq])}`;
    const tw = tip.offsetWidth, left = x + 14 + tw > W ? x - 14 - tw : x + 14;
    tip.style.left = left + 'px';
    tip.style.top = Math.max(4, Math.min(H - tip.offsetHeight - 4, ys(g[qq]) - tip.offsetHeight - 8)) + 'px';
  });
  hit.addEventListener('pointerleave', () => { xl.setAttribute('visibility', 'hidden'); tip.hidden = true; });
  hit.addEventListener('click', ev => setQ(qAt(ev)));
}
function setQ(q) { SIM.q = Math.max(1, Math.min(100, q)); $('#sQ').value = SIM.q; renderSim(); }
function campaign() {
  const { cv } = simModel(), K = cv.K[SIM.q], flag = new Uint8Array(N), L = cv.el.slice(0, K);
  L.forEach(i => { flag[i] = 1; });
  return { flag, L, n: K, label: `Campaña: ${fmt(K)} clientes (${SIM.q}%${SIM.mode === 'valor' ? ', por valor' : ''})` };
}
function initSim() {
  const num = (id, key, div, lo, hi) => $(id).addEventListener('input', e => {
    const v = Number(e.target.value); if (!isFinite(v) || e.target.value === '') return;
    SIM[key] = Math.max(lo, Math.min(hi, v)) / div; renderSim();
  });
  $('#sQ').addEventListener('input', e => { SIM.q = Number(e.target.value); renderSim(); });
  num('#sC', 'c', 1, 0, 500); num('#sA', 'a', 100, 1, 100); num('#sM', 'm', 100, 0, 50);
  $('#sModo').addEventListener('click', e => {
    const b = e.target.closest('button[data-m]'); if (!b) return;
    SIM.mode = b.dataset.m;
    $$('#sModo button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    renderSim();
  });
  $('#sEx').addEventListener('change', e => { SIM.ex = e.target.checked; renderSim(); });
  $('#sPre').addEventListener('click', e => {
    const b = e.target.closest('button[data-q]'); if (!b) return;
    const v = b.dataset.q;
    if (v === 'opt') setQ(simModel().best);
    else if (v === 'reset') {
      SIM.c = DEF.c; SIM.a = DEF.a / 100; SIM.m = DEF.m / 100; SIM.mode = 'prob'; SIM.ex = false;
      $('#sC').value = DEF.c; $('#sA').value = DEF.a; $('#sM').value = DEF.m; $('#sEx').checked = false;
      $$('#sModo button').forEach(x => x.setAttribute('aria-pressed', String(x.dataset.m === 'prob')));
      setQ(DEF.q);
    } else setQ(Number(v));
  });
  $('#sGo').addEventListener('click', () => {
    const c = campaign();
    toast(`Campaña creada con ${fmt(c.n)} clientes.`);
    goList({ camp: c });
  });
  $('#sDl').addEventListener('click', () => { const c = campaign(); download(c.L, `campana_${SIM.q}pct.csv`); });
  if ('ResizeObserver' in window) new ResizeObserver(() => { if (cur === 'plan') drawSim(); }).observe($('#sSvg').parentNode);
}

/* =================================================================== ASISTENTE */
// Responde las preguntas frecuentes de la jefatura y los asesores con los datos de esta página.
// No usa IA generativa ni sale a internet: la siguiente fase es un agente con IA dentro de la nube del banco.
const AQ = [
  ['primero', '¿A quién llamo primero hoy?'],
  ['perfil', '¿Cómo es el perfil de cada grupo?'],
  ['creditos', '¿Cuántos créditos esperamos este mes?'],
  ['cuantos', '¿A cuántos clientes conviene llamar?'],
  ['prueba', '¿Qué tan bien acierta Willaq?'],
  ['porque', '¿Por qué un cliente sale primero?'],
  ['compra', 'Arma una campaña de compra de deuda']
];
const PFV = [
  ['Edad', i => C.ed[i], v => fmt(v) + ' años'],
  ['Ingreso declarado', i => C.ing[i], v => soles(v, true)],
  ['Entidades con deuda de consumo', i => C.ne[i], v => fmt(v)],
  ['Deuda total en el sistema', i => (C.sc ? C.sc[i] : 0) * 100, v => soles(v)],
  ['Parte de su deuda en el banco', i => C.sow[i], v => fmt(v) + '%'],
  ['Deuda en otras entidades', i => C.fu[i] * 100, v => soles(v)],
  ['Uso de tarjetas', i => C.tj[i] * 100, v => soles(v)]
];
let PF_ALL = null;
function profileHtml(k) {
  const idx = []; let e = 0;
  for (let i = 0; i < N; i++) if (S.G[i] === k) { idx.push(i); e += S.P[i]; }
  if (!PF_ALL) PF_ALL = PFV.map(([, f]) => { const a = new Float64Array(N); for (let i = 0; i < N; i++) a[i] = f(i); return median(a); });
  const ga = R.grupos[k];
  return `<p><b>${GN[k]}</b> · ${fmt(idx.length)} clientes. ${GD[k]}</p>
    <table class="ptab"><thead><tr><th>Mediana</th><th class="r">Este grupo</th><th class="r">Toda la cartera</th></tr></thead><tbody>
    ${PFV.map(([t, f, fm], j) => `<tr><td>${t}</td><td class="r"><b>${fm(median(idx.map(f)))}</b></td><td class="r">${fm(PF_ALL[j])}</td></tr>`).join('')}
    <tr><td>Sacó un crédito en agosto</td><td class="r"><b>${pct(ga.tasa_ago)}</b></td><td class="r">${pct(BASE)}</td></tr>
    </tbody></table>
    <p>Sacarán un crédito en octubre: <b>${fmt(e / 1000)}</b>. Qué hacer: ${GOF[k].toLowerCase()}.</p>
    <button class="btn acc" data-g="${k}">Ver los ${fmt(idx.length)} clientes <span aria-hidden="true">→</span></button>`;
}
function pendingTop(n) { const t = []; for (const i of S.order) { if (!S.ST[i]) t.push(i); if (t.length === n) break; } return t; }
function answer(key, arg) {
  if (key === 'primero') {
    return `<p>Empieza por estos 5: son los de mayor prioridad que siguen pendientes.</p>` + pendingTop(5).map(i =>
      `<button class="ar" data-open="${i}"><span class="idc">#${fmt(S.pos[i] + 1)} · ${IDS[i]}</span><b>${pct(S.P[i] / 1000)}</b>
       <small><span class="pchip g${S.G[i]}">${GS[S.G[i]]}</span> ${OFN[offerKey(i)]} · ${esc(reasons(i, 1)[0] || '')}</small></button>`).join('') +
      `<a class="lnk" href="#lista">Abrir la lista de acción →</a>`;
  }
  if (key === 'perfil') {
    if (arg === undefined || arg < 0) return `<p>¿De qué grupo quieres ver el perfil?</p><div class="achips">${GS.map((g, k) => `<button class="ach" data-aq="perfil" data-ak="${k}"><i class="g${k}"></i>${g}</button>`).join('')}</div>`;
    return profileHtml(arg);
  }
  if (key === 'creditos') {
    const pk = [0, 0, 0, 0, 0]; for (let i = 0; i < N; i++) pk[S.G[i]] += S.P[i];
    const esp = sumP();
    return `<p>Unos <b>${fmt(esp)}</b> de tus ${fmt(N)} clientes sacarán un crédito en octubre, en el banco o en otra entidad (${pct(esp / N)}).</p>
      <ul class="gl">${GS.map((g, k) => `<li><i class="g${k}"></i>${g}<b>${fmt(pk[k] / 1000)}</b></li>`).join('')}</ul>
      <p class="ak">Es la suma de las probabilidades de cada cliente, calibradas con lo que pasó en agosto.</p>`;
  }
  if (key === 'cuantos') {
    const { cv, gain, rnd, best } = simModel(), gb = gain(best);
    if (gb <= 0) return `<p>Con los supuestos actuales del planificador ninguna campaña es rentable: baja el costo por contacto o sube el margen.</p><a class="lnk" href="#plan">Abrir el planificador →</a>`;
    return `<p>Con los supuestos del planificador (S/ ${fmt(SIM.c)} por contacto, ${pct(SIM.a)} acepta la oferta, margen de ${trim(fmt(SIM.m * 100, 1))}%), conviene contactar al <b>${best}%</b> de mayor prioridad: <b>${fmt(cv.K[best])}</b> clientes.</p>
      <p>Ganancia neta esperada: <b>${soles(gb)}</b>. Llamando al azar a la misma cantidad: ${soles(rnd(best))}.</p>
      <a class="lnk" href="#plan">Cambiar los supuestos en el planificador →</a>`;
  }
  if (key === 'prueba') {
    const d = R.deciles, cp = R.curvas.prob.captura, g0 = R.grupos[0];
    return `<p>Lo probamos con <b>agosto</b>, un mes que el modelo no vio al entrenar:</p>
      <ul class="al"><li>El 10% de mayor prioridad sacó un crédito en un <b>${pct(d[0].tasa)}</b>: ${fmt(d[0].lift, 1)} veces el promedio (${pct(BASE)}).</li>
      <li>Llamando al 30% se llegaba al <b>${pct(cp[29])}</b> de los que sí sacaron un crédito; al azar, al 30%.</li>
      <li>De los ${fmt(g0.n_ago)} clientes de Acelerar, desembolsó el <b>${pct(g0.tasa_ago)}</b>.</li></ul>`;
  }
  if (key === 'porque') {
    const i0 = pendingTop(1)[0], ev = R.eventos.find(x => x.id === 'ingreso');
    return `<p>Willaq ordena con las señales que más anticipan un crédito nuevo:</p>
      <ul class="al"><li><b>El banco actualizó su ingreso:</b> el cliente ya pidió una evaluación. El ${pct(ev ? ev.tasa : 0.88)} desembolsa al mes siguiente.</li>
      <li><b>Deuda de consumo en varias entidades</b> y uso activo de tarjetas.</li>
      <li><b>Poca deuda en el banco:</b> el crédito nuevo puede irse a otra entidad.</li>
      <li><b>Cambios del mes</b> en el reporte de la central de riesgos.</li></ul>
      <p>Cada ficha muestra los motivos de ese cliente.</p>
      ${i0 === undefined ? '' : `<button class="ar" data-open="${i0}"><span class="idc">Ver la ficha del primero · ${IDS[i0]}</span><b>→</b></button>`}`;
  }
  if (key === 'compra') {
    let n = 0, fu = 0; for (let i = 0; i < N; i++) if (offerKey(i) === 'compra') { n++; fu += C.fu[i] * 100; }
    return `<p>Listo: <b>${fmt(n)}</b> clientes de Defender deben más de S/ 20 mil en otras entidades. Entre todos suman <b>${soles(fu)}</b> que el banco podría traer con una compra de deuda.</p>
      <button class="btn acc" data-aq-go="compra">Ver la campaña en la lista <span aria-hidden="true">→</span></button>`;
  }
  if (key === 'cliente') {
    let i = -1; for (let j = 0; j < N; j++) if (String(C.id[j]) === arg) { i = j; break; }
    if (i < 0) return `<p>No encontré al cliente DL${esc(arg)}. Revisa el código.</p>`;
    return `<p><b>${IDS[i]}</b> está en el puesto <b>#${fmt(S.pos[i] + 1)}</b> de ${fmt(N)}: ${GN[S.G[i]]}, con ${pct(S.P[i] / 1000)} de probabilidad.</p>
      <p>Oferta: ${OFN[offerKey(i)]}. Motivos: ${esc(reasons(i).join(' · '))}.</p>
      <button class="ar" data-open="${i}"><span class="idc">Abrir su ficha</span><b>→</b></button>`;
  }
  return `<p>Por ahora respondo las preguntas frecuentes de la campaña con los datos de este mes. Elige una de las sugeridas o escribe el código de un cliente (por ejemplo, ${IDS[pendingTop(1)[0] || 0]}).</p>
    <p class="ak">Próxima versión: un agente con IA que responda cualquier pregunta sobre la cartera.</p>`;
}
function route(t) {
  const s = t.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '');
  const m = s.match(/(?:dl)?\s*(\d{4,})/); if (m) return ['cliente', m[1]];
  const gk = /acelerar/.test(s) ? 0 : /defender/.test(s) ? 1 : /ampliar/.test(s) ? 2 : /vigilar/.test(s) ? 3 : /no contactar/.test(s) ? 4 : -1;
  if (/perfil|quienes son|como son|caracteri/.test(s)) return ['perfil', gk];
  if (/compra de deuda|campana/.test(s)) return ['compra'];
  if (/por que|motivo|razon|explica|senal/.test(s)) return ['porque'];
  if (/azar|acierta|funciona|bueno|precis|confia|prueba|agosto|auc/.test(s)) return ['prueba'];
  if (/cuant.*(llam|contact)|optimo|conviene|rentab|presupuesto|ganancia/.test(s)) return ['cuantos'];
  if (/cuant.*(credito|desembols)|esperamos|demanda/.test(s)) return ['creditos'];
  if (/primero|llamo|prioridad|urgente|hoy/.test(s)) return ['primero'];
  if (gk >= 0) return ['perfil', gk];
  return ['nada'];
}
const qText = (key, arg) => key === 'perfil' && arg >= 0 ? `¿Cómo es el perfil del grupo ${GS[arg]}?` : (AQ.find(a => a[0] === key) || ['', ''])[1];
function aPush(cls, html) {
  const d = document.createElement('div'); d.className = 'msg ' + cls; d.innerHTML = html;
  $('#aLog').appendChild(d); return d;
}
function ask(key, arg, text) {
  const me = aPush('me', esc(text || qText(key, arg))), log = $('#aLog');
  const w = aPush('bot', '<span class="dots" aria-label="Escribiendo"><i></i><i></i><i></i></span>');
  log.scrollTop = log.scrollHeight;
  setTimeout(() => { w.innerHTML = answer(key, arg); log.scrollTop = Math.max(0, me.offsetTop - 10); }, RM ? 0 : 480);
}
function openAsis() {
  const p = $('#asis');
  if (!p.hidden) return;
  p.hidden = false; $('#aFab').setAttribute('aria-expanded', 'true');
  if (!$('#aLog').children.length) aPush('bot', '<p>Hola, soy el asistente de Willaq. Respondo las preguntas frecuentes de la campaña con los datos de este mes.</p><p class="ak">Elige una pregunta o escribe la tuya.</p>');
  $('#aSug').innerHTML = AQ.map(([k, t]) => `<button data-aq="${k}">${t}</button>`).join('');
  $('#aTxt').focus();
}
function closeAsis(back = true) {
  if ($('#asis').hidden) return;
  $('#asis').hidden = true; $('#aFab').setAttribute('aria-expanded', 'false');
  if (back) $('#aFab').focus();
}
$('#aFab').addEventListener('click', () => ($('#asis').hidden ? openAsis() : closeAsis()));
$('#asX').addEventListener('click', () => closeAsis());
$('#aIn').addEventListener('submit', e => {
  e.preventDefault();
  const t = $('#aTxt').value.trim(); if (!t) return;
  $('#aTxt').value = '';
  const [k, a] = route(t); ask(k, a, t);
});
$('#asis').addEventListener('click', e => {
  const q = e.target.closest('[data-aq]');
  if (q) { ask(q.dataset.aq, q.dataset.ak !== undefined ? Number(q.dataset.ak) : undefined); return; }
  const go2 = e.target.closest('[data-aq-go]');
  if (go2) { closeAsis(false); goList({ off: go2.dataset.aqGo }); return; }
  if (e.target.closest('[data-g],a[href^="#"]')) closeAsis(false);     // la navegación la hace el manejador general
});
document.addEventListener('click', e => { const b = e.target.closest('[data-pf]'); if (b) { openAsis(); ask('perfil', Number(b.dataset.pf)); } });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('#asis').hidden && S.open < 0) closeAsis(); }, true);

/* =================================================================== NAVEGACIÓN */
const VIEWS = ['inicio', 'lista', 'segmentos', 'plan'];
let cur = null;
function go(v, scroll) {
  if (!VIEWS.includes(v)) v = 'inicio';
  if (cur === v) { if (v === 'lista') renderList(); return; }
  cur = v;
  $$('.view').forEach(s => s.classList.toggle('on', s.id === 'v-' + v));
  $$('#tabs [role=tab]').forEach(t => { const on = t.dataset.v === v; t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1; });
  if (v === 'inicio') { renderInicio(); countUp(); }
  if (v === 'lista') renderList();
  if (v === 'plan') renderSim();
  if (scroll) window.scrollTo({ top: 0, behavior: 'auto' });
}

/* ---------------- reloj ---------------- */
function put(el, val, len) {
  const s = String(val).padStart(len, '0');
  if (el.children.length !== len) {
    el.innerHTML = Array.from({ length: len }, () => `<span class="dg"><span class="col">${'0123456789'.split('').map(d => `<span>${d}</span>`).join('')}</span></span>`).join('');
  }
  Array.from(el.children).forEach((dg, i) => { dg.firstChild.style.transform = `translateY(${-Number(s[i])}em)`; });
}
function tick() {
  const d = new Date(), t = hhmmss(d);
  $('#hClock').textContent = t; $('#aClock').textContent = t;
  put($('#odo [data-u=h]'), d.getHours(), 2); put($('#odo [data-u=m]'), d.getMinutes(), 2); put($('#odo [data-u=s]'), d.getSeconds(), 2);
}

/* ---------------- eventos de la interfaz ---------------- */
$('#bIng').addEventListener('click', fireIngreso);
$('#bRcc').addEventListener('click', fireRcc);
$('#bAuto').addEventListener('click', () => setAuto(!S.auto));
$('#bReset').addEventListener('click', resetSim);
$('#vFil').addEventListener('click', e => { const b = e.target.closest('button[data-f]'); if (!b) return; S.f = Number(b.dataset.f); S.page = 0; renderList(); });
$('#vPag').addEventListener('click', e => {
  const b = e.target.closest('button[data-pg]'); if (!b || b.disabled) return;
  S.page += Number(b.dataset.pg); renderList();
  $('#vFil').scrollIntoView({ block: 'nearest', behavior: RM ? 'auto' : 'smooth' });
});
let qt;
$('#vQ').addEventListener('input', e => { clearTimeout(qt); qt = setTimeout(() => { S.q = e.target.value; S.page = 0; renderList(); }, 160); });
$('#vOf').addEventListener('change', e => { S.off = e.target.value; S.page = 0; renderList(); });
$('#vAl').addEventListener('change', e => { S.al = e.target.checked; S.page = 0; renderList(); });
$('#vPen').addEventListener('change', e => { S.pen = e.target.checked; S.page = 0; renderList(); });
$('#vChips').addEventListener('click', e => { const b = e.target.closest('[data-clr]'); if (!b) return; S[b.dataset.clr] = null; S.page = 0; renderList(); });
$('#vDl').addEventListener('click', () => download(filtered(), 'willaq_lista_de_accion.csv'));
$('#vCp').addEventListener('click', () => copyRows(filtered().slice(0, 1000)));
if (EMB) $('#vDl').hidden = true;
$('#heat').addEventListener('click', e => { const b = e.target.closest('.cell'); if (b) renderSegDet(Number(b.dataset.r), Number(b.dataset.c)); });
$('#bell').addEventListener('click', e => { e.stopPropagation(); togglePop(); });
$('#popAll').addEventListener('click', () => { togglePop(false); goList({ al: true }); });
$('#scrim').addEventListener('click', closeFicha);
$('#drawer').addEventListener('click', e => {
  if (e.target.closest('#dX')) closeFicha();
  else if (e.target.closest('#dNext')) nextClient();
  else { const b = e.target.closest('[data-st]'); if (b) setEstado(Number(b.dataset.st)); }
});
document.addEventListener('click', e => {
  const pop = $('#pop');
  if (!pop.hidden && !e.target.closest('#pop') && !e.target.closest('#bell')) togglePop(false);
  const fe = e.target.closest('[data-fe]'); if (fe) { openFeed(Number(fe.dataset.fe)); return; }
  const op = e.target.closest('[data-open]'); if (op) { openFicha(Number(op.dataset.open)); return; }
  const row = e.target.closest('tr.rowb'); if (row) { openFicha(Number(row.dataset.i)); return; }
  const g = e.target.closest('[data-g]'); if (g) { goList({ f: Number(g.dataset.g) }); return; }
  const sg = e.target.closest('[data-seg]'); if (sg) { const [r, c] = sg.dataset.seg.split(',').map(Number); goList({ seg: { r, c } }); }
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') { if (S.open >= 0) closeFicha(); else togglePop(false); }
  if (e.key === 'Enter' && e.target.matches && e.target.matches('tr.rowb')) openFicha(Number(e.target.dataset.i));
  if (e.key === 'Tab' && S.open >= 0) {         // foco dentro de la ficha
    const f = $$('#drawer button'); if (!f.length) return;
    if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f[f.length - 1].focus(); }
    else if (!e.shiftKey && document.activeElement === f[f.length - 1]) { e.preventDefault(); f[0].focus(); }
  }
});
$('#tabs').addEventListener('click', e => { const t = e.target.closest('[role=tab]'); if (t) location.hash = t.dataset.v; });
$('#tabs').addEventListener('keydown', e => {
  if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
  const k = VIEWS.indexOf(cur), n = (k + (e.key === 'ArrowRight' ? 1 : -1) + VIEWS.length) % VIEWS.length;
  location.hash = VIEWS[n]; setTimeout(() => $(`#t-${VIEWS[n]}`).focus(), 0);
});
$$('#tabs [role=tab]').forEach(t => t.setAttribute('aria-controls', 'v-' + t.dataset.v));
window.addEventListener('hashchange', () => { closeFicha(); go(location.hash.slice(1), true); });

/* ---------------- arranque ---------------- */
initSim(); renderSegmentos(); renderLast(); renderBell(); renderFeedPanel();
$('#loading').remove();
go(location.hash.slice(1) || 'inicio', false);
tick(); setInterval(tick, 1000);
})();
