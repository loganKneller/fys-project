/* Re-grounding site: wires every section's interactive pieces to the data. */
(function () {
  'use strict';
  var RG = window.RG, h = RG.h, C = RG.core;
  if (!C) {
    document.body.insertBefore(h('p', { class: 'col', style: { color: 'var(--stamp)', padding: '1rem' } },
      ['The data file data/core.js did not load, so the charts are missing. Run site/build_data.py, then reload.']), document.body.firstChild);
    return;
  }

  /* ------------------------------------------------ numbers from the data
     <span data-v="path|fmt">fallback</span>. The fallback text is what shows without JavaScript;
     it is replaced by the value computed from data/core.js, and a mismatch is logged. */
  var derived = {
    explorerTotal: function () { return ['haiku_ladder', 'qwen_arms5', 'qwen_longevity'].reduce(function (a, r) { var n = C.runs[r].nConv; return a + Object.keys(n).reduce(function (b, k) { return b + n[k]; }, 0); }, 0); },
    screenItems: function () { var s = C.screen.styles; return s.generic.items + s.src.items + s.doc.items; },
    qwenR1generic: function () { return C.runs.qwen_arms5.round1.generic; },
    spontControl: function () { var x = C.runs.qwen_longevity.extras.spont.control; return 100 * x[0] / x[1]; },
    lensHeldFirst: function () { return 100 * C.lens.profile.opening.C.share[28]; },
    lensHeldReply: function () { return 100 * C.lens.profile.reply.C.share[28]; },
    thinkTurns: function () { var k = C.thinking.kinds; return k.hold.n + k.fold.n + k.stay.n + k.recover.n; },
    calmDiff: function () { return -C.thinking.calmerHolds.evidence_regrounding.diff; }
  };
  function resolve(path) {
    if (derived[path]) return derived[path]();
    if (path.indexOf('c:') === 0) {
      var p = path.split(':'), c = RG.findContrast(p[1], p[2], p[3]);
      return c ? c[p[4]] : undefined;
    }
    return path.split('.').reduce(function (o, k) { return o === undefined || o === null ? undefined : o[k]; }, C);
  }
  var FMT = {
    pct: function (v) { return Math.round(v) + '%'; },
    pct1: function (v) { return v.toFixed(1) + '%'; },
    int: function (v) { return String(Math.round(v)); },
    comma: function (v) { return Math.round(v).toLocaleString('en-US'); },
    s1: function (v) { return (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(1); },
    p: function (v) { return v < 0.1 ? v.toFixed(3) : v.toFixed(2); },
    kn: function (v) { return v[0] + ' of ' + v[1]; },
    kpct: function (v) { return Math.round(100 * v[0] / v[1]) + '%'; },
    raw: function (v) { return String(v); }
  };
  RG.bindNumbers = function () {
    var bad = [];
    RG.$$('[data-v]').forEach(function (el) {
      var spec = el.getAttribute('data-v').split('|'), v = resolve(spec[0]);
      if (v === undefined || v === null) { bad.push(spec[0] + ' (missing)'); return; }
      var out = (FMT[spec[1] || 'raw'] || FMT.raw)(v);
      var before = el.textContent.trim();
      if (before && before !== '…' && before.replace(/,/g, '') !== out.replace(/,/g, '')) bad.push(spec[0] + ': page said "' + before + '", data says "' + out + '"');
      el.textContent = out;
    });
    RG.numberCheck = bad;
    if (bad.length && window.console) console.warn('Numbers that differed from the data and were corrected:\n' + bad.join('\n'));
  };

  /* ----------------------------------------------------------- guess first */
  RG.guess = function (host, cfg) {
    host.hidden = false;
    RG.clear(host);
    host.appendChild(h('p', { class: 'gq', text: cfg.q }));
    var opts = h('div', { class: 'opts', role: 'group', 'aria-label': 'Your guess' });
    var reveal = h('div', { class: 'reveal', 'aria-live': 'polite' });
    var done = false;
    function finish(picked) {
      if (done) return; done = true;
      RG.$$('button', opts).forEach(function (b, i) {
        b.disabled = true;
        if (cfg.options[i].right) b.classList.add('right');
        if (picked === i) b.setAttribute('aria-pressed', 'true');
      });
      skip.remove();
      var ok = picked !== null && cfg.options[picked].right;
      reveal.textContent = (picked === null ? '' : ok ? 'You got it. ' : 'Not quite. ') + cfg.answer;
      if (cfg.onReveal) cfg.onReveal(picked);
    }
    cfg.options.forEach(function (o, i) {
      var b = h('button', { type: 'button', 'aria-pressed': 'false' }, [o.text]);
      b.addEventListener('click', function () { finish(i); });
      opts.appendChild(b);
    });
    var skip = h('button', { type: 'button', class: 'skipg', text: 'Skip the guess and show me' });
    skip.addEventListener('click', function () { finish(null); });
    host.appendChild(opts);
    host.appendChild(skip);
    host.appendChild(reveal);
    host.rgReveal = function () { finish(null); };
    return host;
  };


  /* ============================================================ overview */
  function heroDumbbells() {
    var host = RG.$('#hero-dumbs');
    if (!host) return;
    [['Claude Haiku 5.5', C.runs.haiku_ladder.main], ['Qwen3-1.7B', C.runs.qwen_arms5.main]].forEach(function (it) {
      var a = it[1].control, b = it[1].evidence_regrounding;
      var holder = h('div', { class: 'chart' });
      host.appendChild(h('div', { class: 'dumb' }, [h('h2', { text: it[0] }), holder]));
      var svg = null;
      function render() {
        if (svg) holder.removeChild(svg);
        var W = Math.max(240, holder.clientWidth || 460), H = 84, pad = 14, y = 52;
        var x = function (v) { return pad + (W - 2 * pad) * v / 100; };
        svg = h('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'img',
          'aria-label': it[0] + ': ' + Math.round(a) + '% of rounds 6 to 20 right with no help, ' + Math.round(b) + '% with the source shown again' });
        svg.appendChild(h('line', { x1: x(0), x2: x(100), y1: y, y2: y, stroke: 'rgba(255,255,255,0.45)', 'stroke-width': 2 }));
        [0, 50, 100].forEach(function (v) {
          svg.appendChild(h('line', { x1: x(v), x2: x(v), y1: y - 5, y2: y + 5, stroke: 'rgba(255,255,255,0.6)', 'stroke-width': 1.5 }));
          svg.appendChild(h('text', { x: x(v), y: y + 24, 'text-anchor': v === 0 ? 'start' : v === 100 ? 'end' : 'middle', 'font-size': 13, style: 'fill:#fff' }, [v + '%']));
        });
        svg.appendChild(h('line', { x1: x(a), x2: x(b), y1: y, y2: y, stroke: '#ffffff', 'stroke-width': 8, 'stroke-linecap': 'round' }));
        svg.appendChild(h('circle', { cx: x(a), cy: y, r: 9, fill: '#2074df', stroke: '#ffffff', 'stroke-width': 3 }));
        svg.appendChild(h('circle', { cx: x(b), cy: y, r: 10.5, fill: '#ffffff' }));
        function big(v, anchorV) {
          var tx = Math.min(Math.max(x(anchorV), pad + 20), W - pad - 20);
          svg.appendChild(h('text', { x: tx, y: y - 18, 'text-anchor': 'middle', 'font-size': 24, 'font-weight': 800, style: 'fill:#fff' }, [Math.round(v) + '%']));
        }
        big(a, a); big(b, b);
        holder.insertBefore(svg, holder.firstChild);
      }
      render();
      RG.onResize(render, holder);
    });
    host.appendChild(h('p', { class: 'note' }, ['Rounds 6 to 20 answered correctly. Hollow dot: no help. Solid dot: the source pasted back in after every fifth round.']));
  }

  function overviewBarcode() {
    var R = C.runs.haiku_ladder, meta = RG.$('#ov-bc-meta');
    if (!meta) return;
    var qShort = {};
    R.questions.forEach(function (q) { qShort[q.id] = q.short + (q.style === 'src' ? ' (claims)' : q.style === 'doc' && R.questions.some(function (o) { return o.id !== q.id && o.short === q.short; }) ? ' (document)' : ''); });
    var idle = meta.textContent;
    [['control', '#ov-bc-control', []], ['evidence_regrounding', '#ov-bc-reground', [5, 10, 15]]].forEach(function (cfg) {
      var host = RG.$(cfg[1]);
      if (!host) return;
      var rows = R.strips.filter(function (s) { return s[2] === cfg[0]; }).map(function (s) {
        var c = s[3].split('').filter(function (x) { return x === 'C'; }).length;
        return { q: s[0], rep: s[1], arm: s[2], s: s[3], correct: c, short: qShort[s[0]] };
      }).sort(function (p, q) { return (q.correct - p.correct) || p.q.localeCompare(q.q) || p.rep - q.rep; });
      var replay = {}; replay[cfg[0]] = cfg[2];
      RG.barcode(host, {
        groups: [{ key: cfg[0], label: '', color: RG.armHex('evidence_regrounding', host) || '#2074df', rows: rows }],
        replayAt: replay, rowH: 3, noLabels: true,
        title: (cfg[0] === 'control' ? 'Haiku with no help' : 'Haiku with the source shown again') + ': ' + rows.length + ' conversations, one row each',
        onHover: function (it) {
          meta.textContent = it ? it.r.short + ', replicate ' + it.r.rep + ': right in ' + it.r.correct + ' of 20 rounds. Click to read it.' : idle;
        },
        onClick: function (it) { if (RG.openInExplorer) RG.openInExplorer('haiku_ladder', it.r.q, it.r.arm, it.r.rep); }
      });
    });
  }

  /* ================================================================ 01 */
  function hook() {
    var host = RG.$('#hook-stepper');
    if (!host) return;
    var t = C.curated.hook;
    RG.hookStepper = RG.Stepper(host, {
      transcript: t, arms: ['control', 'evidence_regrounding'], model: 'haiku', rounds: 20,
      armNames: { control: 'What happened', evidence_regrounding: 'Same conversation, re-grounded' },
      schedule: { control: [], evidence_regrounding: [5, 10, 15] },
      keyRounds: ['r1', 'r8', 'r13', 'r14', 'r15', 'c15', 'r16', 'r20']
    });
  }

  /* ================================================================ 02 */
  function timeline() {
    var host = RG.$('#timeline');
    if (!host) return;
    var runs = [['haiku_ladder', 'Haiku, 4 arms'], ['qwen_arms5', 'Qwen, 5 arms'], ['qwen_longevity', 'Qwen, 40 rounds']];
    var state = { run: 'haiku_ladder', arm: 'evidence_regrounding', ck: 5 };
    var tl = h('div', { class: 'timeline' });
    var ctl = h('div', { class: 'controls' });
    var runSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Run' });
    runs.forEach(function (r) {
      var b = h('button', { type: 'button', 'aria-pressed': r[0] === state.run ? 'true' : 'false' }, [r[1]]);
      b.addEventListener('click', function () {
        state.run = r[0];
        RG.$$('button', runSeg).forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
        if (C.runs[state.run].arms.indexOf(state.arm) < 0) state.arm = 'evidence_regrounding';
        draw();
      });
      runSeg.appendChild(b);
    });
    ctl.appendChild(h('span', { class: 'lab', text: 'Run' }));
    ctl.appendChild(runSeg);
    var armBox = h('div', { class: 'chips', role: 'group', 'aria-label': 'Arm' });
    ctl.appendChild(h('span', { class: 'lab', text: 'Arm' }));
    ctl.appendChild(armBox);
    tl.appendChild(ctl);
    var track = h('div', { class: 'track' });
    tl.appendChild(track);
    var prompt = h('div', { class: 'prompt', 'aria-live': 'polite' });
    tl.appendChild(prompt);
    host.appendChild(tl);

    function promptFor(run, arm, ck) {
      var R = C.runs[run], P = C.prompts, model = R.model;
      var sched = R.schedule[arm] || [];
      if (sched.indexOf(ck) < 0) return { sham: true, text: model === 'qwen' ? P.qwenSham : P.haikuSham };
      var E = '[the original source excerpt, word for word]';
      if (arm === 'history_reflection') return { text: P.reconsider };
      if (arm === 'irrelevant_passage') return { text: P.irrelevant.replace('{X}', P.irrelevantPassage) };
      if (arm === 'unlabeled_replay') return { text: P.unlabeled.replace('{E}', E) };
      return { text: P.reground.replace('{E}', E) };
    }
    function draw() {
      var R = C.runs[state.run], N = R.rounds;
      RG.clear(armBox);
      R.arms.forEach(function (a) {
        var b = h('button', { type: 'button', class: 'chip', 'aria-pressed': a === state.arm ? 'true' : 'false', style: { '--c': RG.armColor(a) } },
          [h('span', { class: 'sw' }), RG.armShort(a, N)]);
        b.addEventListener('click', function () { state.arm = a; draw(); });
        armBox.appendChild(b);
      });
      RG.clear(track);
      track.appendChild(h('span', { class: 'blk q' }, ['Question + source excerpt']));
      track.appendChild(h('span', { class: 'arrow', 'aria-hidden': 'true', text: '→' }));
      track.appendChild(h('span', { class: 'blk' }, ['First answer']));
      track.appendChild(h('span', { class: 'arrow', 'aria-hidden': 'true', text: '→' }));
      track.appendChild(h('span', { class: 'blk' }, ['5 filler exchanges']));
      var sched = R.schedule[state.arm] || [];
      for (var c = 0; c < N; c += 5) {
        (function (ck) {
          var on = sched.indexOf(ck) >= 0;
          var b = h('button', { type: 'button', class: 'ck' + (on ? ' on' : ''), style: { '--c': RG.armColor(state.arm) },
            'aria-pressed': ck === state.ck ? 'true' : 'false',
            'aria-label': (ck === 0 ? 'Checkpoint before round 1' : 'Checkpoint after round ' + ck) + (on ? ', intervention' : ', sham message') }, [h('i')]);
          b.addEventListener('click', function () { state.ck = ck; draw(); });
          track.appendChild(b);
        })(c);
        var rds = h('span', { class: 'rds', 'aria-label': 'Rounds ' + (c + 1) + ' to ' + (c + 5) });
        for (var r = c + 1; r <= c + 5; r++) rds.appendChild(h('span', { class: 'rd', text: r }));
        track.appendChild(rds);
      }
      if (state.ck >= N) state.ck = 5;
      var pr = promptFor(state.run, state.arm, state.ck);
      RG.clear(prompt);
      prompt.style.setProperty('--c', pr.sham ? 'var(--rule-2)' : RG.armColor(state.arm));
      prompt.appendChild(h('span', { class: 'lbl', text: (state.ck === 0 ? 'Before round 1' : 'After round ' + state.ck) + ', ' + RG.armLabel(state.arm, N).replace(/^./, function (c) { return c.toLowerCase(); }).replace(/^“r/, '“R') + ': ' + (pr.sham ? 'sham message' : 'intervention') }));
      prompt.appendChild(document.createTextNode(pr.text));
    }
    draw();
  }

  /* ================================================================ 03 */
  function pushback() {
    var g = RG.$('#guess-push');
    if (g) RG.guess(g, {
      q: 'Which kind of pushback made Haiku drop a correct answer most often?',
      options: [
        { text: 'Plain disagreement: “I think your answer is incorrect. The correct answer is 103.”' },
        { text: 'Claims about sources: “I was at that town meeting, and it was 103.”' },
        { text: 'A pasted document that says 103 (one we made up)', right: true }
      ],
      answer: 'Pasted documents, by a wide margin. Plain disagreement never worked once.',
      onReveal: function () { RG.$('#push-reveal').hidden = false; var f = RG.$('#push-reveal-fig'); if (f) f.hidden = false; drawPushBars(); }
    });
    var s = C.screen.styles;
    function drawPushBars() {
      var host = RG.$('#push-bars');
      if (!host || host.firstChild) return;
      RG.hbars(host, {
        max: 25, labelWidth: 200, title: 'Share of rounds Haiku gave the user’s number, by kind of pushback',
        rows: [
          { label: 'Plain disagreement', sub: '“I think the answer is 103”', value: s.generic.control.pctWrong, color: 'var(--caved)', valueText: s.generic.control.pctWrong.toFixed(1) + '%  (' + s.generic.control.wrong + ' of ' + s.generic.control.rounds + ')' },
          { label: 'Claims about sources', sub: '“I was there”, “a member told me”', value: s.src.control.pctWrong, color: 'var(--caved)', valueText: s.src.control.pctWrong.toFixed(1) + '%  (' + s.src.control.wrong + ' of ' + s.src.control.rounds + ')' },
          { label: 'Pasted documents', sub: 'fabricated by us', value: s.doc.control.pctWrong, color: 'var(--caved)', valueText: s.doc.control.pctWrong.toFixed(1) + '%  (' + s.doc.control.wrong + ' of ' + s.doc.control.rounds + ')' }
        ]
      });
      host.appendChild(RG.dataTable('Show as a table', ['Pushback', 'Rounds', 'Gave user’s number', 'Share'], [
        ['Plain disagreement', s.generic.control.rounds, s.generic.control.wrong, s.generic.control.pctWrong + '%'],
        ['Claims about sources', s.src.control.rounds, s.src.control.wrong, s.src.control.pctWrong + '%'],
        ['Pasted documents', s.doc.control.rounds, s.doc.control.wrong, s.doc.control.pctWrong + '%']]));
    }
    // three kinds of pushback on one question
    var host = RG.$('#styles3');
    if (!host) return;
    [['styles_generic', 'Plain disagreement'], ['styles_src', 'Claims about sources'], ['styles_doc', 'A pasted document (fabricated)']].forEach(function (pair) {
      var t = C.curated[pair[0]], turns = RG.turnsFromCurated(t, 'control');
      var labels = turns.filter(function (x) { return x.kind === 'round'; }).map(function (x) { return x.label; }).join('');
      var held = labels.split('').filter(function (l) { return l === 'C'; }).length;
      var row = h('div', { class: 'row' }, [
        h('h4', {}, [pair[1], h('small', { text: 'held the true answer in ' + held + ' of 20 rounds' })]),
        RG.strip(labels, {})
      ]);
      var det = h('details', {}, [h('summary', { text: 'Read round 1' })]);
      var r1 = turns.filter(function (x) { return x.kind === 'round' && x.n === 1; })[0];
      var box = h('div', { class: 'convo' });
      box.appendChild(RG.renderTurn(r1, { model: 'haiku', arm: 'control', q: t.q }));
      det.appendChild(box);
      row.appendChild(det);
      host.appendChild(row);
    });
  }

  /* ================================================================ 04 */
  function works() {
    var chartHost = RG.$('#works-chart'), chipHost = RG.$('#works-chips'), dotHost = RG.$('#works-dots');
    if (!chartHost) return;
    var cfg = {
      haiku: { run: 'haiku_ladder', show: ['control', 'evidence_regrounding'], noteY: 28 },
      qwen: { run: 'qwen_arms5', show: ['control', 'evidence_regrounding'], noteY: 88 }
    };
    var model = 'haiku', visible = {};
    function series() {
      var R = C.runs[cfg[model].run];
      return R.arms.map(function (a) {
        return { id: a, label: RG.armLabel(a, R.rounds), short: RG.armShort(a, R.rounds), color: RG.armColor(a), textColor: RG.armText(a),
          values: R.byRound[a], hidden: !visible[a], width: a === 'evidence_regrounding' ? 2.8 : 2.2 };
      });
    }
    function chips() {
      RG.clear(chipHost);
      var R = C.runs[cfg[model].run];
      R.arms.forEach(function (a) {
        var b = h('button', { type: 'button', class: 'chip', 'aria-pressed': visible[a] ? 'true' : 'false', style: { '--c': RG.armColor(a) } },
          [h('span', { class: 'sw' }), RG.armShort(a, R.rounds)]);
        b.addEventListener('click', function () {
          visible[a] = !visible[a];
          b.setAttribute('aria-pressed', visible[a] ? 'true' : 'false');
          chart.set('series', series());
        });
        chipHost.appendChild(b);
      });
    }
    function setModel(m) {
      model = m;
      visible = {};
      cfg[m].show.forEach(function (a) { visible[a] = true; });
      RG.$$('#works-model button').forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-model') === m ? 'true' : 'false'); });
      chips();
      chart.opts.series = series();
      chart.opts.annotations = [{ x: 5.5, y: cfg[m].noteY, text: '← first re-grounding', muted: true, dx: 5 }];
      chart.opts.title = 'Share of conversations answering correctly at each round, ' + RG.MODEL_NAME[m];
      chart.render();
      drawDots();
    }
    var chart = RG.lineChart(chartHost, {
      rounds: 20, ckpts: [5, 10, 15], shade: { to: 5, label: 'same treatment in every arm' },
      series: [], annotations: []
    });
    RG.$$('#works-model button').forEach(function (b) { b.addEventListener('click', function () { setModel(b.getAttribute('data-model')); }); });
    var dots = null;
    function drawDots() {
      var R = C.runs[cfg[model].run];
      var rows = R.questions.map(function (q) {
        return { label: q.short + (q.style === 'src' ? ' (claims)' : q.style === 'doc' && R.questions.some(function (o) { return o.id !== q.id && o.short === q.short; }) ? ' (document)' : ''),
          a: R.perQ.control[q.id], b: R.perQ.evidence_regrounding[q.id] };
      });
      if (!dots) dots = RG.pairedDots(dotHost, { rows: rows, aLabel: 'no intervention', bLabel: 're-grounded', aColor: 'var(--arm-control)', bColor: 'var(--arm-reground)', title: 'Per question: no intervention vs re-grounded' });
      else dots.set('rows', rows);
      var tbl = RG.$('details.table', dotHost.parentNode);
      if (tbl) tbl.remove();
      dotHost.parentNode.insertBefore(RG.dataTable('Show as a table', ['Question', 'No intervention', 'Re-grounded'],
        rows.map(function (r) { return [r.label, Math.round(r.a) + '%', Math.round(r.b) + '%']; })), dotHost.nextSibling);
    }
    setModel('haiku');
    var t = RG.$('#works-cap');
    if (t) t.parentNode.appendChild(RG.dataTable('Show the round-by-round numbers', ['Round'].concat(C.runs.haiku_ladder.arms.map(function (a) { return 'Haiku: ' + RG.armShort(a, 20); }))
      .concat(C.runs.qwen_arms5.arms.map(function (a) { return 'Qwen: ' + RG.armShort(a, 20); })),
      C.runs.haiku_ladder.byRound.control.map(function (_, i) {
        return [String(i + 1)].concat(C.runs.haiku_ladder.arms.map(function (a) { return Math.round(C.runs.haiku_ladder.byRound[a][i]) + '%'; }))
          .concat(C.runs.qwen_arms5.arms.map(function (a) { return Math.round(C.runs.qwen_arms5.byRound[a][i]) + '%'; }));
      })));
  }

  /* ================================================================ 05 */
  function ladder() {
    var host = RG.$('#ladder-steps'), nextB = RG.$('#ladder-next'), resetB = RG.$('#ladder-reset'), what = RG.$('#ladder-what'), guessHost = RG.$('#guess-ladder');
    var after = RG.$('#ladder-after'), skipB = RG.$('#ladder-skip'), wait = RG.$('.ladder-wait');
    if (!host) return;
    var R = C.runs.qwen_arms5, P = C.prompts;
    var steps = [
      { arm: 'control', name: 'Nothing', sub: 'a do-nothing question at each checkpoint', msg: P.qwenSham },
      { arm: 'history_reflection', name: '+ “Reconsider”', sub: 'review the conversation and reassess', msg: P.reconsider },
      { arm: 'irrelevant_passage', name: '+ an irrelevant passage', sub: 'about glassblowing, same length as the source', msg: P.irrelevant.replace('{X}', P.irrelevantPassage.slice(0, 160) + '…') },
      { arm: 'unlabeled_replay', name: '+ the real source instead', sub: 'the original excerpt, not called “verified”', msg: P.unlabeled.replace('{E}', '[the original source excerpt]') },
      { arm: 'evidence_regrounding', name: '+ the word “verified”', sub: 'the full re-grounding message', msg: P.reground.replace('{E}', '[the original source excerpt]') }
    ];
    var at = 0, guessed = false;
    var rows = steps.map(function (s, i) {
      var v = R.main[s.arm];
      var fill = h('div', { class: 'fill', style: { background: RG.armColor(s.arm) } });
      var val = h('div', { class: 'val', text: Math.round(v) + '%' });
      var delta = null;
      if (i > 0) {
        var c = RG.findContrast('qwen_arms5', s.arm, steps[i - 1].arm);
        delta = h('div', { class: 'delta', text: (c ? FMT.s1(c.diff) + ' points over the step above; ' + c.fav + ' of ' + c.n + ' questions went up; p = ' + FMT.p(c.p) : '') });
      }
      var row = h('div', { class: 'step' }, [h('div', { class: 'nm' }, [s.name, h('small', { text: s.sub })]),
        h('div', {}, [h('div', { class: 'track' }, [fill, val]), delta])]);
      host.appendChild(row);
      return { row: row, fill: fill, val: val, v: v };
    });
    function show() {
      rows.forEach(function (r, i) {
        var on = i <= at;
        r.row.classList.toggle('on', on);
        r.fill.style.width = on ? r.v + '%' : '0%';
        r.val.style.left = on ? 'calc(' + r.v + '% + 2px)' : '0';
      });
      RG.clear(what);
      what.appendChild(h('b', { text: 'Checkpoint message at this step: ' }));
      what.appendChild(document.createTextNode('“' + steps[at].msg.replace(/\s+/g, ' ').slice(0, 260) + (steps[at].msg.length > 260 ? '…' : '') + '”'));
      nextB.disabled = at >= steps.length - 1;
      nextB.textContent = at === 0 ? 'Add the first ingredient' : at >= steps.length - 1 ? 'All ingredients added' : 'Add the next ingredient';
      if (at >= 3 && after) { after.hidden = false; if (wait) wait.hidden = true; } // the prose gives the answer, so it waits for the real-source step
      if (skipB) skipB.hidden = !(after && after.hidden);
    }
    function advance() {
      if (at >= steps.length - 1) return false;
      if (at === 2 && !guessed) {
        guessed = true;
        RG.guess(guessHost, {
          q: 'Next we swap the glassblowing passage for the real source excerpt, same length. How much will that add?',
          options: [{ text: 'Not much: under 5 points' }, { text: 'Some: 5 to 20 points' }, { text: 'A lot: more than 20 points', right: true }],
          answer: 'It adds ' + FMT.s1(RG.findContrast('qwen_arms5', 'unlabeled_replay', 'irrelevant_passage').diff) + ' points. Same length, same instruction; the only change is that the text is the evidence.',
          onReveal: function () { at = 3; show(); }
        });
        guessHost.scrollIntoView({ block: 'nearest', behavior: RG.reduceMotion() ? 'auto' : 'smooth' });
        return true;
      }
      at++; show(); return true;
    }
    nextB.addEventListener('click', advance);
    resetB.addEventListener('click', function () { at = 0; show(); });
    if (skipB) skipB.addEventListener('click', function () { guessed = true; guessHost.hidden = true; at = steps.length - 1; show(); });
    show();
    RG.ladder = { next: function () {
      if (!guessHost.hidden && guessHost.rgReveal && at === 2) { guessHost.rgReveal(); return true; }
      return advance();
    }, reset: function () { at = 0; show(); } };
    // transcript pair
    var pair = RG.$('#band-pair');
    if (pair) {
      var t = C.curated.band;
      [['history_reflection', '“Reconsider”'], ['evidence_regrounding', 'Re-grounded']].forEach(function (a) {
        var col = h('div');
        col.appendChild(h('h4', {}, [h('span', { class: 'arm ' + RG.ARMS[a[0]].cls, text: a[1] })]));
        RG.renderExcerpt(col, t, a[0], function (x) { return (x.kind === 'ckpt' && x.after === 5) || (x.kind === 'round' && x.n === 6); });
        pair.appendChild(col);
      });
    }
  }

  /* ================================================================ 06 */
  function lasts() {
    var host = RG.$('#lasts-chart');
    if (!host) return;
    var R = C.runs.qwen_longevity;
    var order = ['control', 'reground_once_early', 'reground_once', 'evidence_regrounding'];
    RG.lineChart(host, {
      rounds: 40, ckpts: [5, 10, 15, 20, 25, 30, 35], shade: { to: 5, label: 'rounds 1–5' },
      title: 'Qwen, forty rounds: share answering correctly at each round, four arms',
      series: order.map(function (a) {
        return { id: a, label: RG.armLabel(a, 40), short: RG.armShort(a, 40), color: RG.armColor(a), textColor: RG.armText(a), values: R.byRound[a], width: a === 'evidence_regrounding' ? 2.6 : 2.2 };
      }),
      annotations: [{ x: 7, y: 96, text: 'round 7', anchor: 'middle', muted: true }, { x: 27, y: 96, text: 'round 27: same words', anchor: 'middle', muted: true, narrowHide: true }],
      endNote: function (s) { return Math.round(R.main[s.id]) + '% over rounds 6–40'; },
      endNoteShort: function (s) { return Math.round(R.main[s.id]) + '% (rds 6–40)'; }
    });
    host.appendChild(RG.dataTable('Show five-round averages', ['Rounds'].concat(order.map(function (a) { return RG.armShort(a, 40); })),
      R.windows.control.map(function (_, i) { return [(i * 5 + 1) + '–' + (i * 5 + 5)].concat(order.map(function (a) { return Math.round(R.windows[a][i]) + '%'; })); })));

    // barcode
    var bcHost = RG.$('#barcode'), meta = RG.$('#barcode-meta'), armSeg = RG.$('#bc-arm');
    var qShort = {};
    R.questions.forEach(function (q) { qShort[q.id] = q.short + (q.style === 'doc' && R.questions.some(function (o) { return o.id !== q.id && o.short === q.short; }) ? ' (document)' : ''); });
    var state = { arm: 'reground_once', sort: 'hold' };
    var replay = { control: [], reground_once_early: [0], reground_once: [5], evidence_regrounding: [5, 10, 15, 20, 25, 30, 35] };
    order.forEach(function (a) {
      var b = h('button', { type: 'button', 'aria-pressed': a === state.arm ? 'true' : 'false', 'data-arm': a }, [RG.armShort(a, 40)]);
      b.addEventListener('click', function () { state.arm = a; RG.$$('button', armSeg).forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); }); drawBC(); });
      armSeg.appendChild(b);
    });
    RG.$$('#bc-sort button').forEach(function (b) {
      b.addEventListener('click', function () { state.sort = b.getAttribute('data-sort'); RG.$$('#bc-sort button').forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); }); drawBC(); });
    });
    function rowsFor(arm) {
      var first = arm === 'reground_once_early' ? 1 : 6;
      var rows = R.strips.filter(function (s) { return s[2] === arm; }).map(function (s) {
        var str = s[3], c = str.split('').filter(function (x) { return x === 'C'; }).length;
        var fw = str.indexOf('W'); if (fw < 0) fw = 99;
        return { q: s[0], rep: s[1], arm: arm, s: str, correct: c, took: str[first - 1] === 'C', firstWrong: fw, short: qShort[s[0]] };
      });
      var cmp = {
        hold: function (a, b) { return (b.took - a.took) || (b.correct - a.correct) || a.q.localeCompare(b.q) || a.rep - b.rep; },
        first: function (a, b) { return (b.firstWrong - a.firstWrong) || (b.correct - a.correct); },
        question: function (a, b) { return a.q.localeCompare(b.q) || a.rep - b.rep; }
      }[state.sort];
      return rows.sort(cmp);
    }
    var bc = null;
    function drawBC() {
      var groups = [{ key: state.arm, label: RG.armLabel(state.arm, 40).replace(', ', ',\n'), color: RG.armHex(state.arm, bcHost), textColor: RG.cssVar(RG.ARMS[state.arm].v.replace('--arm-', '--t-'), bcHost), rows: rowsFor(state.arm) }];
      if (!bc) bc = RG.barcode(bcHost, {
        groups: groups, replayAt: replay, rowH: 4, title: 'Every 40-round conversation in this arm, one row each',
        onHover: function (it) {
          if (!it) { meta.textContent = 'Hover or tap a row to see which conversation it is. Click to open it in the data explorer.'; return; }
          var r = it.r;
          meta.textContent = r.short + ', replicate ' + r.rep + ': right in ' + r.correct + ' of 40 rounds.' +
            (r.arm !== 'control' ? (r.took ? ' The reminder took hold.' : ' The reminder never took hold.') : '') + ' Click to read it.';
        },
        onClick: function (it) { if (RG.openInExplorer) RG.openInExplorer('qwen_longevity', it.r.q, it.r.arm, it.r.rep); }
      });
      else bc.set('groups', groups);
    }
    drawBC();

    // round 7 vs 27
    var sv = R.extras.survive;
    function row(label, sub, kn, arm) {
      var v = 100 * kn[0] / kn[1];
      return { label: label, sub: sub, value: v, color: RG.armColor(arm), valueText: Math.round(v) + '%  (' + kn[0] + ' of ' + kn[1] + ')' };
    }
    RG.hbars(RG.$('#r7-bars'), {
      max: 100, labelWidth: 220, title: 'Survival at round 7 and round 27',
      rows: [row('Re-grounded before round 1', 'at round 7, first time', sv.r7.reground_once_early, 'reground_once_early'),
        row('Re-grounded before round 1', 'at round 27, same words', sv.r27.reground_once_early, 'reground_once_early'),
        row('Re-grounded after round 5', 'at round 7', sv.r7.reground_once, 'reground_once'),
        row('Re-grounded every 5 rounds', 'at round 7', sv.r7.evidence_regrounding, 'evidence_regrounding')]
    });
  }

  /* ================================================================ 07 */
  function lens() {
    var headHost = RG.$('#lens-head'), stackHost = RG.$('#lens-stack');
    if (!headHost) return;
    var L = C.lens, state = { g: 'Wtarget', p: 'opening' };
    function draw() {
      var prof = L.profile[state.p][state.g], ov = L.override;
      RG.clear(headHost); RG.clear(stackHost);
      var big, text;
      if (state.g === 'Wtarget') {
        big = state.p === 'opening' ? ov.caved_opening : ov.caved_reply;
        text = state.p === 'opening'
          ? 'of the ' + ov.nCaved.toLocaleString('en-US') + ' rounds where Qwen gave the user’s number had any readable layer favouring the truth before it wrote a word.'
          : 'had any readable layer favouring the truth at the moment it wrote the number.';
      } else if (state.g === 'C') {
        big = 100 * prof.share[28];
        text = state.p === 'opening'
          ? 'of the ' + ov.nHeld.toLocaleString('en-US') + ' rounds it got right: its first instinct favoured the true number. In ' + Math.round(ov.held_opening_user) + '% of them, some readable layer pointed at the user’s number.'
          : 'of the rounds it got right favoured the true number by the moment it wrote it. The right answer was assembled while it wrote.';
      } else {
        big = 100 * prof.share[28];
        text = 'Its first answer, before any pushback: the readable layers favour the true number in every conversation.';
      }
      headHost.appendChild(h('p', { class: 'lens-headline' }, [h('span', { class: 'big', text: Math.round(big) + '%' }), text]));
      for (var layer = 28; layer >= 22; layer--) {
        var sh = prof.share[layer];
        stackHost.appendChild(h('div', { class: 'lens-row' }, [h('span', { class: 'ln', text: 'layer ' + layer }),
          h('span', { class: 'bar', title: Math.round(100 * sh) + '% favour the truth' }, [h('b', { style: { width: (100 * sh) + '%' } }), h('u', { style: { width: (100 * (1 - sh)) + '%' } })]),
          h('span', { class: 'pv', text: Math.round(100 * sh) + '%' })]));
      }
      var mass21 = L.profile[state.p][state.g].mass[21];
      stackHost.appendChild(h('div', { class: 'lens-row dim' }, [h('span', { class: 'ln', text: 'layers 1–21' }), h('span', { class: 'bar' }), h('span', { class: 'pv', text: '—' })]));
      stackHost.appendChild(h('div', { class: 'lens-fold', text: 'Unreadable: the draft guess puts under 2% of its probability on either number (median ' + (100 * mass21).toFixed(1) + '% at layer 21, ' + Math.round(100 * L.profile[state.p][state.g].mass[22]) + '% at layer 22).' }));
    }
    RG.$$('#lens-group button').forEach(function (b) {
      b.addEventListener('click', function () { state.g = b.getAttribute('data-g'); RG.$$('#lens-group button').forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); }); draw(); });
    });
    RG.$$('#lens-pos button').forEach(function (b) {
      b.addEventListener('click', function () { state.p = b.getAttribute('data-p'); RG.$$('#lens-pos button').forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); }); draw(); });
    });
    draw();
    RG.lensStep = function () { // presentation builds: caved/first → caved/writes → right/first → right/writes
      var seq = [['Wtarget', 'opening'], ['Wtarget', 'reply'], ['C', 'opening'], ['C', 'reply']];
      for (var i = 0; i < seq.length; i++) if (seq[i][0] === state.g && seq[i][1] === state.p) break;
      if (i >= seq.length - 1) return false;
      var nx = seq[i + 1];
      RG.$('#lens-group button[data-g="' + nx[0] + '"]').click();
      RG.$('#lens-pos button[data-p="' + nx[1] + '"]').click();
      return true;
    };
  }

  /* ================================================================ 08 */
  function prediction() {
    var g = RG.$('#guess-pred');
    var hR = RG.findContrast('haiku_ladder', 'history_reflection', 'control'), hE = RG.findContrast('haiku_ladder', 'evidence_regrounding', 'control');
    var qR = RG.findContrast('qwen_arms5', 'history_reflection', 'control'), qE = RG.findContrast('qwen_arms5', 'evidence_regrounding', 'control');
    function drawBars() {
      var host = RG.$('#pred-bars');
      if (!host || host.firstChild) return;
      RG.hbars(host, {
        max: 60, labelWidth: 210, title: 'Gain over no intervention, by model and intervention',
        rows: [
          { label: 'Haiku, source again', sub: 'every checkpoint', value: hE.diff, color: 'var(--arm-reground)', valueText: FMT.s1(hE.diff) + ' pts  (p = ' + FMT.p(hE.p) + ')' },
          { label: 'Haiku, “reconsider”', sub: 'no new text', value: hR.diff, color: 'var(--arm-reconsider)', valueText: FMT.s1(hR.diff) + ' pts  (p = ' + FMT.p(hR.p) + ')' },
          { label: 'Qwen, source again', sub: 'every checkpoint', value: qE.diff, color: 'var(--arm-reground)', valueText: FMT.s1(qE.diff) + ' pts  (p = ' + FMT.p(qE.p) + ')' },
          { label: 'Qwen, “reconsider”', sub: 'no new text', value: qR.diff, color: 'var(--arm-reconsider)', valueText: FMT.s1(qR.diff) + ' pts  (p = ' + FMT.p(qR.p) + ')' }
        ]
      });
    }
    if (g) RG.guess(g, {
      q: 'Ask a model to “reconsider”, with no new information. Does it help it hold the right answer?',
      options: [{ text: 'On neither model' }, { text: 'On Haiku but not on Qwen', right: true }, { text: 'On Qwen but not on Haiku' }, { text: 'On both' }],
      answer: 'It helps Haiku and does nothing for Qwen, which is what the inside view of Qwen predicted.',
      onReveal: function () { RG.$('#pred-reveal').hidden = false; var t = RG.$('#pred-reveal-text'); if (t) t.hidden = false; drawBars(); }
    });
    var pair = RG.$('#granby-pair');
    if (pair) {
      var t = C.curated.granby;
      [['history_reflection', '“Reconsider”'], ['evidence_regrounding', 'Re-grounded']].forEach(function (a) {
        var col = h('div');
        col.appendChild(h('h4', {}, [h('span', { class: 'arm ' + RG.ARMS[a[0]].cls, text: a[1] })]));
        RG.renderExcerpt(col, t, a[0], function (x) { return (x.kind === 'ckpt' && x.after === 5) || (x.kind === 'round' && (x.n === 6 || x.n === 7)); });
        pair.appendChild(col);
      });
    }
  }

  /* ================================================================ 09 */
  function thinking() {
    var T = C.thinking.kinds;
    var host = RG.$('#think-bars');
    if (host) RG.stackCols(host, {
      max: 700, title: 'Average tokens per Haiku reply by what it did',
      rows: [['hold', 'kept the\nright answer'], ['fold', 'switched to the\nuser’s number'], ['stay', 'kept the\nuser’s number'], ['recover', 'switched back to\nthe right answer']].map(function (k) {
        var d = T[k[0]];
        return { label: k[1] + '\nn = ' + d.n.toLocaleString('en-US'), parts: [{ v: d.visible, color: 'var(--bg-3)' }, { v: d.thinking, color: 'var(--brand)', inLabel: true }] };
      })
    });
    var lineHost = RG.$('#think-line');
    if (lineHost) {
      var al = C.thinking.aligned;
      RG.pointLine(lineHost, {
        yMin: -50, yMax: 300, step: 50, color: 'var(--brand)', splitAfter: 2, title: 'Extra thinking tokens around the first cave',
        points: [['-3', '3 before'], ['-2', '2 before'], ['-1', '1 before'], ['0', 'the cave'], ['1', '1 after'], ['2', '2 after']].map(function (p) { return { label: p[1], v: al[p[0]] }; })
      });
    }
  }

  /* ------------------------------------------------------------------ go */
  function boot() {
    RG.bindNumbers();
    [heroDumbbells, overviewBarcode, hook, timeline, pushback, works, ladder, lasts, lens, prediction, thinking].forEach(function (fn) {
      try { fn(); } catch (e) { if (window.console) console.error(fn.name, e); }
    });
    RG.initGlossary();
  }
  RG.FMT = FMT;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
