/* Re-grounding site: hand-built SVG/canvas charts. Every chart re-renders at its container's width. */
(function () {
  'use strict';
  var RG = window.RG, h = RG.h;

  function svgEl(W, H, label) {
    return h('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': label || '' });
  }
  function txt(x, y, s, attrs) {
    var a = Object.assign({ x: x, y: y }, attrs || {});
    if (a.fill) { a.style = 'fill:' + a.fill; delete a.fill; } // inline style beats the class colours
    return h('text', a, [s]);
  }
  function spread(items, minGap, lo, hi) {
    // nudge label y positions apart (items sorted by desired y) and keep them inside [lo, hi]
    items.sort(function (a, b) { return a.y - b.y; });
    for (var k = 0; k < 4; k++) {
      for (var i = 1; i < items.length; i++) {
        if (items[i].y - items[i - 1].y < minGap) items[i].y = items[i - 1].y + minGap;
      }
      var over = items.length ? items[items.length - 1].y - hi : 0;
      if (over > 0) for (var j = items.length - 1; j >= 0; j--) {
        items[j].y -= over;
        if (j > 0 && items[j].y - items[j - 1].y >= minGap) break;
      }
      if (items.length && items[0].y < lo) { var d = lo - items[0].y; items.forEach(function (it) { it.y += d; }); }
    }
    return items;
  }

  /* --------------------------------------------------------- line chart
     o = { rounds, series:[{id,label,color,values,hidden,width}], ckpts:[5,10..], shade:{to,label},
           annotations:[{x,y,text,anchor,dx,dy,arrow}], yMax, title, height, endValues:true } */
  RG.lineChart = function (host, o) {
    host.classList.add('chart');
    var tip = RG.tip(host), drawn = false, svg = null;
    function render() {
      if (svg) host.removeChild(svg);
      var W = Math.max(300, host.clientWidth || 600), narrow = W < 600;
      var H = o.height || Math.round(Math.min(430, Math.max(270, W * 0.48)));
      var m = { t: 22, r: narrow ? 124 : 168, b: narrow ? 44 : 36, l: narrow ? 40 : 46 };
      var iw = W - m.l - m.r, ih = H - m.t - m.b, N = o.rounds, yMax = o.yMax || 100;
      var x = function (r) { return m.l + (r - 1) / (N - 1) * iw; };
      var y = function (v) { return m.t + (1 - v / yMax) * ih; };
      var vis = o.series.filter(function (s) { return !s.hidden; });
      svg = svgEl(W, H, o.title || '');
      // shaded opening rounds
      if (o.shade) {
        var x0 = m.l - 4, x1 = x(o.shade.to + 0.5);
        svg.appendChild(h('rect', { x: x0, y: m.t, width: x1 - x0, height: ih, fill: 'var(--bg-2)' }));
        if (!narrow || x1 - x0 > 150) svg.appendChild(txt(x0 + 6, m.t + 14, o.shade.label, { class: 'note-muted' }));
      }
      // grid + y labels
      var g = h('g', { class: 'grid' });
      [0, 25, 50, 75, 100].forEach(function (v) {
        if (v > yMax) return;
        g.appendChild(h('line', { x1: m.l, x2: m.l + iw, y1: y(v), y2: y(v) }));
      });
      svg.appendChild(g);
      var ax = h('g', { class: 'axis' });
      [0, 25, 50, 75, 100].forEach(function (v) {
        if (v > yMax) return;
        ax.appendChild(txt(m.l - 6, y(v) + 4, v + (v === 100 ? '%' : ''), { 'text-anchor': 'end' }));
      });
      // x ticks
      var ticks = [1].concat(o.ckpts || []).concat([N]).filter(function (v, i, a) { return a.indexOf(v) === i && v <= N; });
      if (narrow && N > 20) ticks = ticks.filter(function (v) { return v === 1 || v % 10 === 0 || v === N; });
      if (narrow) ticks = ticks.filter(function (r) { return r === 1 || r % 10 === 0 || r === N; });
      ticks.forEach(function (r) {
        ax.appendChild(txt(x(r), m.t + ih + 16, (r === 1 ? (narrow ? '1' : 'round 1') : String(r)), { 'text-anchor': r === 1 ? 'start' : 'middle' }));
      });
      if (narrow) ax.appendChild(txt(m.l + iw / 2, m.t + ih + 30, 'round', { 'text-anchor': 'middle' }));
      svg.appendChild(ax);
      // checkpoint rules between rounds
      var ck = h('g', { class: 'ckpt' });
      (o.ckpts || []).forEach(function (c) {
        if (c >= N) return;
        ck.appendChild(h('line', { x1: x(c + 0.5), x2: x(c + 0.5), y1: m.t, y2: m.t + ih }));
      });
      svg.appendChild(ck);
      // series
      var paths = [];
      vis.forEach(function (s) {
        var d = '', started = false;
        s.values.forEach(function (v, i) {
          if (v === null || v === undefined) { started = false; return; }
          d += (started ? 'L' : 'M') + x(i + 1).toFixed(1) + ' ' + y(v).toFixed(1);
          started = true;
        });
        var p = h('path', { d: d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' });
        svg.appendChild(p);
        paths.push(p);
        var last = s.values[s.values.length - 1];
        svg.appendChild(h('circle', { cx: x(N), cy: y(last), r: 3.6, fill: s.color }));
      });
      // end labels
      var labs = spread(vis.map(function (s) {
        return { s: s, y: y(s.values[s.values.length - 1]) };
      }), narrow ? 26 : 30, m.t + 4, m.t + ih);
      labs.forEach(function (it) {
        var lx = x(N) + 9;
        svg.appendChild(txt(lx, it.y - 1, it.s.short || it.s.label, { class: 'endlab', fill: it.s.textColor || it.s.color }));
        var last = it.s.values[it.s.values.length - 1];
        svg.appendChild(txt(lx, it.y + 12, (o.endNote && !narrow ? o.endNote(it.s) : narrow && o.endNoteShort ? o.endNoteShort(it.s) : Math.round(last) + '%' + (narrow ? '' : ' at round ' + N)), { class: 'endval' }));
      });
      // annotations
      (o.annotations || []).forEach(function (a) {
        if (a.narrowHide && narrow) return;
        var ax0 = x(a.x), ay0 = y(a.y);
        var t = txt(ax0 + (a.dx || 0), ay0 + (a.dy || 0), a.text, { class: a.muted ? 'note-muted' : 'note', 'text-anchor': a.anchor || 'start' });
        svg.appendChild(t);
      });
      // hover layer
      var cross = h('line', { y1: m.t, y2: m.t + ih, stroke: 'var(--ink)', 'stroke-width': 1, opacity: 0 });
      svg.appendChild(cross);
      var hit = h('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent' });
      svg.appendChild(hit);
      function move(ev) {
        var r = svg.getBoundingClientRect();
        var px = ev.clientX - r.left;
        var rr = Math.round((px - m.l) / iw * (N - 1)) + 1;
        rr = Math.max(1, Math.min(N, rr));
        cross.setAttribute('x1', x(rr)); cross.setAttribute('x2', x(rr)); cross.setAttribute('opacity', 0.35);
        var rows = vis.map(function (s) { return { s: s, v: s.values[rr - 1] }; })
          .sort(function (a, b) { return b.v - a.v; })
          .map(function (it) {
            return h('div', {}, [h('span', { class: 'k', style: { background: it.s.color } }), it.s.short || it.s.label, h('span', { class: 'v', text: Math.round(it.v) + '%' })]);
          });
        tip.show([h('div', { style: { 'font-weight': '600', 'margin-bottom': '2px' } }, ['Round ' + rr + (o.ckpts && o.ckpts.indexOf(rr - 1) >= 0 && rr > 1 ? ' (just after a checkpoint)' : '')])].concat(rows), x(rr), ev.clientY - r.top);
      }
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', function () { cross.setAttribute('opacity', 0); tip.hide(); });
      host.insertBefore(svg, host.firstChild);
      // draw the lines in once
      if (!drawn && !RG.reduceMotion() && o.drawIn !== false) {
        paths.forEach(function (p) {
          var L = p.getTotalLength ? p.getTotalLength() : 0;
          if (!L) return;
          p.style.strokeDasharray = L; p.style.strokeDashoffset = L;
        });
        RG.once(host, function () {
          paths.forEach(function (p) {
            p.style.transition = 'stroke-dashoffset 1.1s ease-out';
            requestAnimationFrame(function () { p.style.strokeDashoffset = 0; });
          });
        });
      }
      drawn = true;
    }
    render();
    RG.onResize(render, host);
    return { render: render, set: function (k, v) { o[k] = v; render(); }, opts: o };
  };

  /* ------------------------------------------------------ horizontal bars
     o = { rows:[{label, sub, value, color, valueText}], max, height } */
  RG.hbars = function (host, o) {
    host.classList.add('chart');
    var svg = null;
    function render() {
      if (svg) host.removeChild(svg);
      var W = Math.max(300, host.clientWidth || 600), narrow = W < 560;
      var lw = narrow ? 0 : (o.labelWidth || 230);
      var rowH = narrow ? 58 : 46, top = 6;
      var H = top + o.rows.length * rowH + 4;
      var bx = lw + (narrow ? 0 : 12), bw = W - bx - 70;
      svg = svgEl(W, H, o.title || '');
      o.rows.forEach(function (r, i) {
        var y0 = top + i * rowH;
        var by = narrow ? y0 + 22 : y0 + 8;
        if (narrow) {
          svg.appendChild(txt(0, y0 + 14, r.label, { class: 'note', 'font-weight': 500 }));
        } else {
          svg.appendChild(txt(lw, y0 + 19, r.label, { class: 'note', 'text-anchor': 'end', 'font-weight': 500 }));
          if (r.sub) svg.appendChild(txt(lw, y0 + 34, r.sub, { class: 'note-muted', 'text-anchor': 'end' }));
        }
        svg.appendChild(h('rect', { x: bx, y: by, width: bw, height: 20, fill: 'var(--bg-2)', rx: 2 }));
        var w = Math.max(r.value > 0 ? 2 : 0, bw * r.value / (o.max || 100));
        svg.appendChild(h('rect', { x: bx, y: by, width: w, height: 20, fill: r.color || 'var(--ink)', rx: 2 }));
        svg.appendChild(txt(bx + w + 6, by + 15, r.valueText || (r.value + '%'), { class: 'endval', fill: 'var(--ink)' }));
      });
      host.insertBefore(svg, host.firstChild);
    }
    render();
    RG.onResize(render, host);
    return { render: render };
  };

  /* ---------------------------------------------- paired dots per question
     o = { rows:[{label, a, b}], aLabel, bLabel, aColor, bColor, sortBy:'b'|'gap' } */
  RG.pairedDots = function (host, o) {
    host.classList.add('chart');
    var tip = RG.tip(host), svg = null;
    function render() {
      if (svg) host.removeChild(svg);
      var W = Math.max(300, host.clientWidth || 600), narrow = W < 640;
      var rows = o.rows.slice().sort(function (p, q) { return (q.b - q.a) - (p.b - p.a); });
      var lw = narrow ? 0 : (W >= 900 ? 350 : 270), rowH = narrow ? 40 : 26, top = 28;
      var x0 = lw + (narrow ? 8 : 16), x1 = W - 18;
      var H = top + rows.length * rowH + 18;
      var x = function (v) { return x0 + (x1 - x0) * v / 100; };
      svg = svgEl(W, H, o.title || '');
      var ax = h('g', { class: 'axis' }), g = h('g', { class: 'grid' });
      [0, 25, 50, 75, 100].forEach(function (v) {
        g.appendChild(h('line', { x1: x(v), x2: x(v), y1: top - 6, y2: H - 14 }));
        ax.appendChild(txt(x(v), top - 12, v + '%', { 'text-anchor': v === 0 ? 'start' : v === 100 ? 'end' : 'middle' }));
      });
      svg.appendChild(g); svg.appendChild(ax);
      rows.forEach(function (r, i) {
        var yc = top + i * rowH + (narrow ? 26 : 12);
        if (narrow) svg.appendChild(txt(x0, yc - 12, r.label, { class: 'note-muted' }));
        else svg.appendChild(txt(lw, yc + 4, r.label, { class: 'note-muted', 'text-anchor': 'end' }));
        svg.appendChild(h('line', { x1: x(r.a), x2: x(r.b), y1: yc, y2: yc, stroke: 'var(--ink-3)', 'stroke-width': 1.5 }));
        svg.appendChild(h('circle', { cx: x(r.a), cy: yc, r: 5.5, fill: o.aColor, stroke: 'var(--bg)', 'stroke-width': 1.5 }));
        svg.appendChild(h('circle', { cx: x(r.b), cy: yc, r: 5.5, fill: o.bColor, stroke: 'var(--bg)', 'stroke-width': 1.5 }));
        var hit = h('rect', { x: 0, y: yc - rowH / 2, width: W, height: rowH, fill: 'transparent' });
        hit.addEventListener('pointermove', function (ev) {
          var b = svg.getBoundingClientRect();
          tip.show([h('div', { style: { 'font-weight': '600' } }, [r.label]),
            h('div', {}, [h('span', { class: 'k', style: { background: o.aColor } }), o.aLabel, h('span', { class: 'v', text: Math.round(r.a) + '%' })]),
            h('div', {}, [h('span', { class: 'k', style: { background: o.bColor } }), o.bLabel, h('span', { class: 'v', text: Math.round(r.b) + '%' })])],
            ev.clientX - b.left, yc);
        });
        hit.addEventListener('pointerleave', tip.hide);
        svg.appendChild(hit);
      });
      host.insertBefore(svg, host.firstChild);
    }
    render();
    RG.onResize(render, host);
    return { render: render, set: function (k, v) { o[k] = v; render(); } };
  };

  /* -------------------------------------------- barcode: one row per conversation
     o = { groups:[{label, color, rows:[{s:'CCWW..', q, rep, short}]}], ckpts:[5,10..], replayAt:{group: [rounds]},
           onHover(row|null), onClick(row) } */
  RG.barcode = function (host, o) {
    var wrap = h('div', { class: 'barcode-wrap' });
    var canvas = h('canvas', { role: 'img', 'aria-label': o.title || 'Every conversation as a row of coloured cells' });
    wrap.appendChild(canvas);
    host.appendChild(wrap);
    var layout = null;
    function colors() { // read from the wrapper: figures carry their own (light) tokens in dark mode
      var v = function (n) { return RG.cssVar(n, wrap); };
      return { C: v('--held'), W: v('--caved'), O: v('--other'), U: v('--hedged'), rule: v('--rule-2'), ink: v('--ink'), ink2: v('--ink-3'), bg: v('--bg'), sans: v('--sans') };
    }
    function render() {
      var W = Math.max(300, wrap.clientWidth || 600);
      var N = o.groups[0].rows[0].s.length;
      var labelW = (o.noLabels || W < 560) ? 0 : 150;
      var gapCk = 3;
      var cell = Math.max(3, Math.floor((W - labelW - gapCk * (N / 5)) / N));
      var rowH = o.rowH || (o.groups.reduce(function (a, g) { return a + g.rows.length; }, 0) > 250 ? 3 : 5);
      var headH = o.noLabels ? 4 : W < 560 ? 26 : 8, groupGap = o.noLabels ? 4 : W < 560 ? 30 : 16;
      var y = 0, rows = [];
      o.groups.forEach(function (g) {
        y += headH;
        g._y0 = y;
        g.rows.forEach(function (r) { rows.push({ g: g, r: r, y: y }); y += rowH; });
        g._y1 = y;
        y += groupGap;
      });
      var H = y;
      var dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      canvas.style.height = H + 'px';
      var ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      var c = colors();
      ctx.clearRect(0, 0, W, H);
      function cx(i) { return labelW + i * cell + Math.floor(i / 5) * gapCk; }
      rows.forEach(function (it) {
        for (var i = 0; i < N; i++) {
          ctx.fillStyle = c[it.r.s[i]] || c.U;
          ctx.fillRect(cx(i), it.y, Math.max(1, cell - (cell > 5 ? 1 : 0)), Math.max(1, rowH - (rowH > 3 ? 1 : 0)));
        }
      });
      ctx.font = '650 13px ' + c.sans;
      o.groups.forEach(function (g) {
        ctx.fillStyle = g.textColor || g.color;
        if (o.noLabels) {
          // the page labels the panel in HTML
        } else if (labelW) {
          ctx.textAlign = 'right';
          var lines = g.label.split('\n');
          lines.forEach(function (ln, k) { ctx.fillText(ln, labelW - 10, g._y0 + 12 + k * 16); });
          ctx.fillStyle = c.ink2;
          ctx.font = '13px ' + c.sans;
          ctx.fillText(g.rows.length + ' conversations', labelW - 10, g._y0 + 14 + lines.length * 16);
          ctx.font = '650 13px ' + c.sans;
        } else {
          ctx.textAlign = 'left';
          ctx.fillText(g.label.replace('\n', ' ') + ' (' + g.rows.length + ')', 0, g._y0 - 9);
        }
        // replay markers
        (o.replayAt && o.replayAt[g.key] || []).forEach(function (rd) {
          var xm = rd === 0 ? labelW - 2 : cx(rd) - (rd % 5 === 0 ? gapCk / 2 : 0) - 1;
          ctx.fillStyle = g.color;
          ctx.fillRect(xm - 1, g._y0 - 4, 3, g._y1 - g._y0 + 8);
        });
      });
      layout = { rows: rows, cell: cell, labelW: labelW, rowH: rowH, cx: cx, N: N, W: W };
    }
    function pick(ev) {
      if (!layout) return null;
      var b = canvas.getBoundingClientRect();
      var yy = ev.clientY - b.top, xx = ev.clientX - b.left;
      for (var i = 0; i < layout.rows.length; i++) {
        var it = layout.rows[i];
        if (yy >= it.y && yy < it.y + layout.rowH && xx >= layout.labelW) return it;
      }
      return null;
    }
    canvas.addEventListener('pointermove', function (ev) { var it = pick(ev); if (o.onHover) o.onHover(it); });
    canvas.addEventListener('pointerleave', function () { if (o.onHover) o.onHover(null); });
    canvas.addEventListener('click', function (ev) { var it = pick(ev); if (it && o.onClick) o.onClick(it); });
    render();
    RG.onResize(render, wrap);
    return { render: render, set: function (k, v) { o[k] = v; render(); } };
  };

  /* ---------------------------------------------------- stacked bars (tokens)
     o = { rows:[{label, parts:[{v, color, name}], n}], max } */
  RG.stackCols = function (host, o) {
    host.classList.add('chart');
    var svg = null;
    function render() {
      if (svg) host.removeChild(svg);
      var W = Math.max(300, host.clientWidth || 600), narrow = W < 560;
      var H = narrow ? 300 : 320, m = { t: 26, b: narrow ? 66 : 58, l: 40, r: 10 };
      var ih = H - m.t - m.b, n = o.rows.length;
      var slot = (W - m.l - m.r) / n, bw = Math.min(110, slot * 0.58);
      var y = function (v) { return m.t + ih * (1 - v / o.max); };
      svg = svgEl(W, H, o.title || '');
      var g = h('g', { class: 'grid' }), ax = h('g', { class: 'axis' });
      for (var v = 0; v <= o.max; v += 200) {
        g.appendChild(h('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
        ax.appendChild(txt(m.l - 6, y(v) + 4, String(v), { 'text-anchor': 'end' }));
      }
      svg.appendChild(g); svg.appendChild(ax);
      o.rows.forEach(function (r, i) {
        var cx = m.l + slot * (i + 0.5), acc = 0;
        r.parts.forEach(function (p) {
          svg.appendChild(h('rect', { x: cx - bw / 2, y: y(acc + p.v), width: bw, height: Math.max(0, y(acc) - y(acc + p.v) - 1.5), fill: p.color, rx: 2 }));
          if (p.inLabel && y(acc) - y(acc + p.v) > 18) svg.appendChild(txt(cx, (y(acc) + y(acc + p.v)) / 2 + 4, String(Math.round(p.v)), { class: 'endval', fill: '#fff', 'text-anchor': 'middle' }));
          acc += p.v;
        });
        svg.appendChild(txt(cx, y(acc) - 7, String(Math.round(acc)), { class: 'endval', fill: 'var(--ink)', 'text-anchor': 'middle', 'font-weight': 500 }));
        r.label.split('\n').forEach(function (ln, k) {
          svg.appendChild(txt(cx, H - m.b + 18 + k * 14, ln, { class: 'note', 'text-anchor': 'middle', 'font-size': narrow ? 11 : 12 }));
        });
      });
      host.insertBefore(svg, host.firstChild);
    }
    render();
    RG.onResize(render, host);
    return { render: render };
  };

  /* ------------------------------------------------- simple point-line chart
     o = { points:[{x, label, v}], yMin, yMax, color, zeroLabel, unit } */
  RG.pointLine = function (host, o) {
    host.classList.add('chart');
    var svg = null;
    function render() {
      if (svg) host.removeChild(svg);
      var W = Math.max(300, host.clientWidth || 600), H = 250, m = { t: 30, b: 44, l: 46, r: 16 };
      var iw = W - m.l - m.r, ih = H - m.t - m.b, n = o.points.length;
      var x = function (i) { return m.l + iw * (i + 0.5) / n; };
      var y = function (v) { return m.t + ih * (1 - (v - o.yMin) / (o.yMax - o.yMin)); };
      svg = svgEl(W, H, o.title || '');
      var g = h('g', { class: 'grid' }), ax = h('g', { class: 'axis' });
      for (var v = o.yMin; v <= o.yMax; v += o.step) {
        g.appendChild(h('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
        ax.appendChild(txt(m.l - 6, y(v) + 4, (v > 0 ? '+' : '') + v, { 'text-anchor': 'end' }));
      }
      svg.appendChild(g); svg.appendChild(ax);
      if (o.splitAfter !== undefined) {
        var xs = (x(o.splitAfter) + x(o.splitAfter + 1)) / 2;
        svg.appendChild(h('line', { x1: xs, x2: xs, y1: m.t - 8, y2: m.t + ih, stroke: 'var(--rule-2)', 'stroke-dasharray': '3 3' }));
      }
      var d = o.points.map(function (p, i) { return (i ? 'L' : 'M') + x(i) + ' ' + y(p.v); }).join('');
      svg.appendChild(h('path', { d: d, fill: 'none', stroke: o.color, 'stroke-width': 2.4 }));
      o.points.forEach(function (p, i) {
        svg.appendChild(h('circle', { cx: x(i), cy: y(p.v), r: 5, fill: o.color }));
        svg.appendChild(txt(x(i), y(p.v) - 11, (p.v > 0 ? '+' : '') + p.v, { class: 'endval', fill: 'var(--ink)', 'text-anchor': 'middle', 'font-weight': 500 }));
        svg.appendChild(txt(x(i), H - m.b + 20, p.label, { class: 'note-muted', 'text-anchor': 'middle' }));
      });
      host.insertBefore(svg, host.firstChild);
    }
    render();
    RG.onResize(render, host);
    return { render: render };
  };

  /* ---------------------------------------------------------- data tables */
  RG.dataTable = function (summaryText, head, rows) {
    var t = h('table', {}, [h('thead', {}, [h('tr', {}, head.map(function (c) { return h('th', { scope: 'col', text: c }); }))]),
      h('tbody', {}, rows.map(function (r) { return h('tr', {}, r.map(function (c, i) { return h(i ? 'td' : 'th', i ? { text: c } : { scope: 'row', text: c }); })); }))]);
    return h('details', { class: 'table' }, [h('summary', { text: summaryText }), h('div', { class: 'tablewrap' }, [t])]);
  };
})();
