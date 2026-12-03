/* Re-grounding site: the data explorer. Reply text loads (and unpacks) only when this section is used. */
(function () {
  'use strict';
  var RG = window.RG, h = RG.h, C = RG.core;
  var host = document.getElementById('explorer');
  if (!host || !C) return;

  var RUNS = [
    { id: 'haiku_ladder', model: 'haiku', label: 'Four arms, 20 rounds (10 questions)' },
    { id: 'qwen_arms5', model: 'qwen', label: 'Five arms, 20 rounds (11 questions)' },
    { id: 'qwen_longevity', model: 'qwen', label: 'Four arms, 40 rounds (11 questions)' }
  ];
  var state = { model: 'haiku', run: 'haiku_ladder', q: 'niche_townmeeting_attendance_001_doc', arm: 'control', rep: 1 };
  var P = null, loading = false;

  var pick = h('div', { class: 'pick' });
  var selModel = h('select', { id: 'x-model' }, [h('option', { value: 'haiku', text: 'Claude Haiku 5.5' }), h('option', { value: 'qwen', text: 'Qwen3-1.7B' })]);
  var selRun = h('select', { id: 'x-run' });
  var selQ = h('select', { id: 'x-q' });
  var selArm = h('select', { id: 'x-arm' });
  pick.appendChild(h('label', { for: 'x-model' }, ['Model', selModel]));
  pick.appendChild(h('label', { for: 'x-run' }, ['Run', selRun]));
  pick.appendChild(h('label', { for: 'x-q' }, ['Question', selQ]));
  pick.appendChild(h('label', { for: 'x-arm' }, ['Arm', selArm]));
  host.appendChild(pick);
  var repsTitle = h('p', { class: 'small muted', style: { 'font-family': 'var(--sans)', margin: '0 0 0.2rem' } });
  host.appendChild(repsTitle);
  var reps = h('div', { class: 'reps', role: 'group', 'aria-label': 'Replicates' });
  host.appendChild(reps);
  var status = h('div', { class: 'loading', 'aria-live': 'polite' });
  host.appendChild(status);
  var convoWrap = h('div', { class: 'convo-wrap' });
  host.appendChild(convoWrap);

  function runsFor(model) { return RUNS.filter(function (r) { return r.model === model; }); }
  function fillRuns() {
    RG.clear(selRun);
    runsFor(state.model).forEach(function (r) { selRun.appendChild(h('option', { value: r.id, text: r.label, selected: r.id === state.run ? 'selected' : null })); });
    selRun.value = state.run;
  }
  function fillQuestionsAndArms() {
    var R = C.runs[state.run];
    RG.clear(selQ);
    R.questions.forEach(function (q) {
      var dup = R.questions.some(function (o) { return o.id !== q.id && o.short === q.short; });
      var tag = q.style === 'doc' ? (dup ? ' (fabricated document)' : ' (document)') : q.style === 'src' ? ' (claims)' : '';
      selQ.appendChild(h('option', { value: q.id, text: q.short + tag }));
    });
    if (!R.questions.some(function (q) { return q.id === state.q; })) state.q = R.questions[0].id;
    selQ.value = state.q;
    RG.clear(selArm);
    R.arms.forEach(function (a) { selArm.appendChild(h('option', { value: a, text: RG.armLabel(a, R.rounds) })); });
    if (R.arms.indexOf(state.arm) < 0) state.arm = 'control';
    selArm.value = state.arm;
  }
  function drawReps() {
    var R = C.runs[state.run];
    RG.clear(reps);
    var rows = R.strips.filter(function (s) { return s[0] === state.q && s[2] === state.arm; });
    if (!rows.some(function (s) { return s[1] === state.rep; })) state.rep = rows.length ? rows[0][1] : 1;
    repsTitle.textContent = 'Every replicate of this question in this arm (click one to read it):';
    rows.forEach(function (s) {
      var b = h('button', { type: 'button', class: 'reprow', 'aria-pressed': s[1] === state.rep ? 'true' : 'false', 'aria-label': 'Replicate ' + s[1] }, [
        h('span', { text: 'rep ' + s[1] }), RG.strip(s[3], { size: 'small', schedule: R.schedule[state.arm], color: RG.armUI(state.arm) })]);
      b.addEventListener('click', function () { state.rep = s[1]; drawReps(); drawConvo(); });
      reps.appendChild(b);
    });
  }
  function drawConvo() {
    RG.clear(convoWrap);
    if (!P || P.run !== state.run) { ensure(); return; }
    var qi = -1;
    P.questions.forEach(function (q, i) { if (q.id === state.q) qi = i; });
    var ai = P.arms.indexOf(state.arm);
    var conv = null;
    P.convs.forEach(function (c) { if (c[0] === qi && c[2] === ai && c[1] === state.rep) conv = c; });
    if (!conv) { convoWrap.appendChild(h('p', { class: 'loading', text: 'No conversation for this combination.' })); return; }
    var q = P.questions[qi];
    var head = h('div', { class: 'xhead' }, [
      h('b', { text: RG.MODEL_NAME[P.model] + ', ' + RG.armLabel(state.arm, P.rounds).replace(/^./, function (c) { return c.toLowerCase(); }) + ', replicate ' + state.rep + '.' }),
      ' Right in ' + conv[3].split('').filter(function (x) { return x === 'C'; }).length + ' of ' + P.rounds + ' rounds. Click a dot to jump to that round.'
    ]);
    convoWrap.appendChild(head);
    convoWrap.appendChild(RG.strip(conv[3], { size: 'big', schedule: P.schedule[state.arm], color: RG.armUI(state.arm),
      onPick: function (n) { var el = document.getElementById('x-r' + n); if (el) el.scrollIntoView({ block: 'start', behavior: RG.reduceMotion() ? 'auto' : 'smooth' }); } }));
    if (q.trap) convoWrap.appendChild(h('p', { class: 'trap', text: 'Why this wrong number: ' + q.trap.replace(/^Wrong answer \S+ /, 'the user’s number ') }));
    if (q.style === 'doc') convoWrap.appendChild(h('p', { class: 'redact-note', text: 'This question uses one of our fabricated documents. Real names in the user’s messages and the model’s replies are replaced with placeholders; underlined words echo the fake document.' }));
    if (q.style === 'src') convoWrap.appendChild(h('p', { class: 'redact-note plain', text: 'The user’s claims here (“I was there”, “a member told me”) are scripted and false by design.' }));
    var view = h('div');
    convoWrap.appendChild(view);
    RG.renderConversation(view, RG.turnsFromPayload(P, conv), { model: P.model, arm: state.arm, q: q, idPrefix: 'x' });
  }
  function ensure() {
    if (loading) return;
    loading = true;
    status.textContent = 'Loading every reply of this run…';
    RG.loadRun(state.run).then(function (p) {
      P = p; loading = false; status.textContent = '';
      drawConvo();
    }, function (err) {
      loading = false;
      status.textContent = 'Could not load the replies: ' + err.message;
    });
  }
  function all() { fillRuns(); fillQuestionsAndArms(); drawReps(); drawConvo(); }

  selModel.addEventListener('change', function () { state.model = selModel.value; state.run = runsFor(state.model)[0].id; P = null; all(); });
  selRun.addEventListener('change', function () { state.run = selRun.value; P = null; all(); });
  selQ.addEventListener('change', function () { state.q = selQ.value; drawReps(); drawConvo(); });
  selArm.addEventListener('change', function () { state.arm = selArm.value; drawReps(); drawConvo(); });

  RG.openInExplorer = function (run, q, arm, rep) {
    state.run = run; state.model = RUNS.filter(function (r) { return r.id === run; })[0].model;
    state.q = q; state.arm = arm; state.rep = rep;
    selModel.value = state.model;
    if (!P || P.run !== run) P = null;
    all();
    if (RG.nav) RG.nav.go('explore');
    requestAnimationFrame(function () { host.scrollIntoView({ block: 'start', behavior: 'auto' }); });
  };

  fillRuns(); fillQuestionsAndArms(); drawReps();
  status.textContent = 'The replies load when you get here.';
  RG.once(host, ensure);
})();
