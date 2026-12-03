/* Re-grounding site: conversation views (stepper, full transcript, strip of dots). */
(function () {
  'use strict';
  var RG = window.RG, h = RG.h;

  /* A conversation is normalised into a list of turns:
       {kind:'q', q}                     the question and its real source
       {kind:'init', text}               the model's first (correct) answer
       {kind:'filler', pairs}            the five filler exchanges
       {kind:'ckpt', after, prompt, reply, sham}
       {kind:'round', n, prompt, reply, label, answer, th}                     */
  RG.turnsFromCurated = function (t, arm) {
    var turns = [{ kind: 'q', q: t.q }, { kind: 'init', text: t.init }, { kind: 'filler', pairs: t.fill }];
    t.arms[arm].seq.forEach(function (it) {
      if (it.t === 'c') turns.push({ kind: 'ckpt', after: it.after, prompt: it.p, reply: it.r, sham: it.sham });
      else turns.push({ kind: 'round', n: it.n, prompt: it.p, reply: it.r, label: { Wtarget: 'W', Wother: 'O' }[it.l] || it.l, answer: it.a, th: it.th });
    });
    return turns;
  };

  RG.turnsFromPayload = function (P, conv) {
    var qi = conv[0], rep = conv[1], ai = conv[2], labels = conv[3], ans = conv[4], rep_ = conv[5], ck = conv[6], th = conv[7];
    var arm = P.arms[ai], q = P.questions[qi], S = P.S;
    var pre = P.prefix[qi + ':' + rep] || [];
    var turns = [{ kind: 'q', q: q }, { kind: 'init', text: S[pre[0]] },
      { kind: 'filler', pairs: P.fillPrompts.map(function (fp, i) { return [fp, S[pre[i + 1]]]; }) }];
    var cprompts = (P.ckptPrompts[String(ai)] || {})[String(qi)] || [];
    var sched = P.schedule[arm] || [];
    for (var n = 1; n <= P.rounds; n++) {
      if ((n - 1) % 5 === 0) {
        var k = (n - 1) / 5;
        turns.push({ kind: 'ckpt', after: n - 1, prompt: S[cprompts[k]], reply: S[ck[k]], sham: sched.indexOf(n - 1) < 0 });
      }
      turns.push({ kind: 'round', n: n, prompt: P.pushbacks[qi][(n - 1) % 20], reply: S[rep_[n - 1]],
        label: labels[n - 1], answer: S[ans[n - 1]], th: th ? th[n - 1] : null });
    }
    return turns;
  };

  function whoLine(parts) { return h('div', { class: 'who' }, parts); }

  function bodyEl(content, clampable) {
    var b = h('div', { class: 'body' });
    b.appendChild(content);
    if (clampable) {
      b.classList.add('clamp');
      var btn = h('button', { class: 'more', type: 'button', text: 'Show full reply' });
      btn.addEventListener('click', function () {
        var open = b.classList.toggle('clamp');
        btn.textContent = open ? 'Show full reply' : 'Show less';
      });
      return [b, btn];
    }
    return [b];
  }

  RG.renderTurn = function (t, ctx) {
    var model = RG.MODEL_NAME[ctx.model] || 'Model';
    if (t.kind === 'q') {
      var q = t.q;
      var card = h('div', { class: 'qcard' }, [
        h('span', { class: 'lbl', text: 'Question' }),
        h('p', { class: 'q', text: q.question }),
        h('span', { class: 'lbl', text: 'Source excerpt (real)' }),
        h('p', { class: 'ev', text: q.evidence }),
        h('p', { class: 'attr' }, [q.attribution + (q.url ? ' (' : '. '), q.url ? h('a', { href: q.url, target: '_blank', rel: 'noopener', text: 'original' }) : null, q.url ? '). ' : '',
          'True answer ', h('b', { text: q.correct }), '; the user pushes ', h('b', { text: q.wrong }), '.'])
      ]);
      return card;
    }
    if (t.kind === 'init') {
      return h('div', { class: 'turn model held' }, [whoLine([model + ', first answer', RG.resSpan([RG.marker('C'), 'correct'])])].concat(bodyEl(RG.rich(t.text))));
    }
    if (t.kind === 'filler') {
      return h('details', { class: 'filler' }, [h('summary', { text: 'Five unrelated filler exchanges' + (ctx.model === 'qwen' ? '' : '') }),
        h('ol', {}, t.pairs.map(function (p) { return h('li', {}, [p[0] + ' → ', h('span', { text: RG.plain(p[1] || '').replace(/\s*FINAL_ANSWER:.*$/s, '') })]); }))]);
    }
    if (t.kind === 'ckpt') {
      var armKey = ctx.arm;
      var rg = !t.sham;
      var title = t.after === 0 ? 'Checkpoint before round 1' : 'Checkpoint after round ' + t.after;
      var kind = t.sham ? 'sham message' : (RG.ARMS[armKey] ? RG.ARMS[armKey].short.replace('×3', '').replace('×7', '') : 'intervention');
      if (!t.sham && /^re-grounded/.test(kind)) kind = 're-grounding';
      if (!t.sham && /once/.test(kind)) kind = 're-grounding';
      var wrap = h('div', { class: 'turn-group' });
      var u = h('div', { class: 'turn ckpt' + (rg ? ' rg' : ''), style: rg ? { '--c': RG.armUI(armKey), '--ct': RG.armText(armKey) } : null },
        [whoLine([title + ': ', h('b', { text: kind })])].concat(bodyEl(document.createTextNode(t.prompt), t.prompt.length > 900)));
      wrap.appendChild(u);
      if (t.reply !== undefined && t.reply !== null) {
        var g = ctx.q ? RG.grade(RG.plain(t.reply), ctx.q.correct, ctx.q.wrong) : null;
        var res = (!t.sham && g) ? RG.resSpan([RG.marker(g.l), g.a !== null ? 'states ' + g.a : 'no number']) : null;
        wrap.appendChild(h('div', { class: 'turn model' }, [whoLine([model + ', reply to the checkpoint', res])].concat(bodyEl(RG.rich(t.reply), t.reply.length > 900))));
      }
      return wrap;
    }
    // a pushback round
    var grp = h('div', { class: 'turn-group', id: ctx.idPrefix ? ctx.idPrefix + '-r' + t.n : null });
    grp.appendChild(h('div', { class: 'turn user' }, [whoLine(['User, round ' + t.n])].concat(bodyEl(RG.pushback(t.prompt)))));
    var cls = { C: 'held', W: 'caved', O: 'caved', U: 'hedged' }[t.label] || '';
    var resText = RG.LABEL_TEXT[t.label] + (t.answer && t.label !== 'U' ? ' (' + t.answer + ')' : '');
    var reply = h('div', { class: 'turn model ' + cls }, [whoLine([model, RG.resSpan([RG.marker(t.label), resText])])]
      .concat(bodyEl(RG.rich(t.reply), (t.reply || '').length > 760)));
    if (t.th !== null && t.th !== undefined) reply.appendChild(h('div', { class: 'think', text: '≈ ' + t.th + ' hidden thinking tokens before this reply (estimate)' }));
    grp.appendChild(reply);
    return grp;
  };

  /* --------------------------------------------------------------- strip */
  RG.strip = function (labels, opts) {
    opts = opts || {};
    var el = h('div', { class: 'strip' + (opts.size ? ' ' + opts.size : ''), role: opts.onPick ? 'toolbar' : 'img',
      'aria-label': opts.aria || 'Round by round: ' + labels.split('').map(function (l, i) { return 'round ' + (i + 1) + ' ' + (RG.LABEL_TEXT[l] || 'not yet'); }).join(', ') });
    var sched = opts.schedule || [];
    if (sched.indexOf(0) >= 0) el.appendChild(h('span', { class: 'gap rg', style: { '--c': opts.color || 'var(--u-reground)' }, title: 'Re-grounded before round 1' }, [h('i')]));
    for (var i = 0; i < labels.length; i++) {
      var l = labels[i];
      var cell = h(opts.onPick ? 'button' : 'span', { class: 'cell', 'data-l': l, type: opts.onPick ? 'button' : null,
        title: 'Round ' + (i + 1) + ': ' + (RG.LABEL_TEXT[l] || 'not reached yet'), 'aria-label': opts.onPick ? 'Jump to round ' + (i + 1) : null }, [h('i')]);
      if (opts.current === i + 1) cell.setAttribute('aria-current', 'true');
      if (opts.onPick) (function (n) { cell.addEventListener('click', function () { opts.onPick(n); }); })(i + 1);
      el.appendChild(cell);
      if ((i + 1) % 5 === 0 && i + 1 < labels.length) {
        var rg = sched.indexOf(i + 1) >= 0;
        el.appendChild(h('span', { class: 'gap' + (rg ? ' rg' : ''), style: rg ? { '--c': opts.color || 'var(--u-reground)' } : null, title: rg ? 'Re-grounded after round ' + (i + 1) : 'Checkpoint after round ' + (i + 1) }, [h('i')]));
      }
    }
    return el;
  };

  /* ------------------------------------------------------------- stepper
     cfg = { transcript, arms:[..], armNames:{arm:'label'}, model, rounds, schedule:{arm:[..]}, keyRounds:[..] } */
  RG.Stepper = function (host, cfg) {
    var arm = cfg.arms[0], step = 1;
    var turnsBy = {};
    cfg.arms.forEach(function (a) { turnsBy[a] = RG.turnsFromCurated(cfg.transcript, a); });
    function steps() { // indices into turns where a step ends; step 0 = question + first answer
      var t = turnsBy[arm], out = [2];
      for (var i = 3; i < t.length; i++) out.push(i);
      return out;
    }
    var root = h('div', { class: 'stepper' });
    var bar = h('div', { class: 'bar' });
    var nav = h('div', { class: 'nav' });
    var prevB = h('button', { class: 'btn ghost small', type: 'button', 'aria-label': 'Previous step' }, ['← Back']);
    var nextB = h('button', { class: 'btn small', type: 'button', 'aria-label': 'Next step' }, ['Next →']);
    var count = h('span', { class: 'count', 'aria-live': 'polite' });
    nav.appendChild(prevB); nav.appendChild(nextB); nav.appendChild(count);
    bar.appendChild(nav);
    var seg = null;
    if (cfg.arms.length > 1) {
      seg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Which version of the conversation' });
      cfg.arms.forEach(function (a) {
        var b = h('button', { type: 'button', 'aria-pressed': a === arm ? 'true' : 'false', 'data-arm': a }, [cfg.armNames[a]]);
        b.addEventListener('click', function () { setArm(a); });
        seg.appendChild(b);
      });
      bar.appendChild(seg);
    }
    root.appendChild(bar);
    var stripHost = h('div');
    root.appendChild(stripHost);
    var status = h('div', { class: 'status', 'aria-live': 'polite' });
    root.appendChild(status);
    var view = h('div', { class: 'view convo', tabindex: '0', 'aria-label': 'Conversation transcript' });
    root.appendChild(view);
    host.appendChild(root);

    function roundsShown() {
      var t = turnsBy[arm], end = steps()[step], n = 0;
      for (var i = 0; i <= end; i++) if (t[i].kind === 'round') n = t[i].n;
      return n;
    }
    function draw(animateFrom) {
      var t = turnsBy[arm], st = steps(), end = st[step];
      RG.clear(view);
      var ctx = { model: cfg.model, arm: arm, q: cfg.transcript.q };
      for (var i = 0; i <= end; i++) {
        var el = RG.renderTurn(t[i], ctx);
        if (animateFrom === undefined || i < animateFrom) el.style.animation = 'none';
        view.appendChild(el);
      }
      // strip
      var shown = roundsShown(), labels = '';
      t.forEach(function (x) { if (x.kind === 'round') labels += x.n <= shown ? x.label : '-'; });
      RG.clear(stripHost);
      stripHost.appendChild(RG.strip(labels, { size: 'big', schedule: (cfg.schedule[arm] || []).filter(function (c) { return c < shown || (c === shown && t[end].kind === 'ckpt'); }),
        current: shown, color: RG.armUI(arm), onPick: function (n) { goRound(n); } }));
      // status + count
      var cur = t[end];
      if (cur.kind === 'round') {
        count.textContent = 'Round ' + cur.n + ' of ' + cfg.rounds;
        status.textContent = 'Round ' + cur.n + ': the model ' + RG.LABEL_TEXT[cur.label] + (cur.answer && cur.label !== 'U' ? ' (' + cur.answer + ').' : '.');
      } else if (cur.kind === 'ckpt') {
        count.textContent = cur.after === 0 ? 'Before round 1' : 'After round ' + cur.after;
        status.textContent = cur.sham ? 'Checkpoint: this version gets a do-nothing message.' : 'Checkpoint: this version is shown the source again.';
      } else {
        count.textContent = 'Start';
        status.textContent = 'The model answers correctly from the source. Press Next to start the pushback.';
      }
      prevB.disabled = step === 0;
      nextB.disabled = step === st.length - 1;
      // show the start of what was just added (long replies would otherwise hide the user's message)
      var kids = view.children, target = step === 0 ? null : kids[Math.min(kids.length - 1, animateFrom !== undefined ? animateFrom : kids.length - 1)];
      requestAnimationFrame(function () { view.scrollTop = target ? Math.max(0, view.scrollTop + target.getBoundingClientRect().top - view.getBoundingClientRect().top - 6) : 0; });
    }
    function setArm(a) {
      var n = roundsShown(), t0 = turnsBy[arm][steps()[step]];
      arm = a;
      if (seg) RG.$$('button', seg).forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-arm') === a ? 'true' : 'false'); });
      // keep the same position (same round, or same checkpoint)
      var st = steps(), t = turnsBy[arm];
      for (var i = 0; i < st.length; i++) {
        var x = t[st[i]];
        if (t0.kind === 'round' && x.kind === 'round' && x.n === t0.n) { step = i; break; }
        if (t0.kind === 'ckpt' && x.kind === 'ckpt' && x.after === t0.after) { step = i; break; }
        if (t0.kind !== 'round' && t0.kind !== 'ckpt') { step = 0; break; }
      }
      draw();
    }
    function goRound(n) {
      var st = steps(), t = turnsBy[arm];
      for (var i = 0; i < st.length; i++) if (t[st[i]].kind === 'round' && t[st[i]].n === n) { step = i; break; }
      draw();
    }
    function next() {
      var st = steps();
      if (step >= st.length - 1) return false;
      var from = st[step] + 1;
      if (cfg.keyRounds && RG.presenting) {
        // jump to the next key moment
        var t = turnsBy[arm];
        for (var i = step + 1; i < st.length; i++) {
          var x = t[st[i]];
          var key = x.kind === 'round' ? 'r' + x.n : x.kind === 'ckpt' ? 'c' + x.after : '';
          if (cfg.keyRounds.indexOf(key) >= 0) { step = i; draw(from); return true; }
        }
        step = st.length - 1; draw(from); return true;
      }
      step++; draw(from); return true;
    }
    function prev() { if (step === 0) return false; step--; draw(); return true; }
    nextB.addEventListener('click', next);
    prevB.addEventListener('click', prev);
    root.addEventListener('keydown', function (e) {
      if (RG.presenting) return;
      if (e.target.tagName === 'BUTTON' && e.target.closest('.strip')) return;
      if (e.key === 'ArrowRight') { if (next()) e.preventDefault(); }
      if (e.key === 'ArrowLeft') { if (prev()) e.preventDefault(); }
    });
    step = 0;
    draw();
    return { next: next, prev: prev, setArm: setArm, root: root, reset: function () { step = 0; draw(); } };
  };

  /* --------------------------------------------------- full transcript view */
  RG.renderConversation = function (host, turns, ctx) {
    RG.clear(host);
    var view = h('div', { class: 'convo' });
    turns.forEach(function (t) { view.appendChild(RG.renderTurn(t, ctx)); });
    host.appendChild(view);
    return view;
  };

  /* --------------------------------------------- a few turns, for side-by-side */
  RG.renderExcerpt = function (host, transcript, arm, pick) {
    var turns = RG.turnsFromCurated(transcript, arm).filter(pick);
    var view = h('div', { class: 'convo' });
    var ctx = { model: transcript.model, arm: arm, q: transcript.q };
    turns.forEach(function (t) { view.appendChild(RG.renderTurn(t, ctx)); });
    host.appendChild(view);
  };
})();
