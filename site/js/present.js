/* Re-grounding site: presentation mode. P or the Present button toggles it. → plays a page's
   built-in steps (the conversation, the guesses, the ingredient ladder, the logit-lens views)
   before moving to the next page; ← goes back; Esc leaves. */
(function () {
  'use strict';
  var RG = window.RG, nav = RG.nav;
  if (!nav) return;
  var hud = RG.$('.present-hud'), count = RG.$('#hud-count'), btn = RG.$('#present-btn');

  var builds = {
    hook: function () { return RG.hookStepper ? RG.hookStepper.next() : false; },
    pushback: function () { var g = RG.$('#guess-push'); if (RG.$('#push-reveal').hidden && g && g.rgReveal) { g.rgReveal(); return true; } return false; },
    ingredient: function () { return RG.ladder ? RG.ladder.next() : false; },
    inside: function () { return RG.lensStep ? RG.lensStep() : false; },
    prediction: function () { var g = RG.$('#guess-pred'); if (RG.$('#pred-reveal').hidden && g && g.rgReveal) { g.rgReveal(); return true; } return false; }
  };
  var unbuilds = { hook: function () { return RG.hookStepper ? RG.hookStepper.prev() : false; } };

  function index() { return nav.pages.indexOf(nav.current()); }
  function update() { if (count) count.textContent = (index() + 1) + ' / ' + nav.pages.length; }
  function relayout() { setTimeout(function () { RG.refresh(nav.current()); }, 60); }
  function goTo(i) { nav.go(nav.pages[Math.max(0, Math.min(nav.pages.length - 1, i))].getAttribute('data-page')); }

  function enter() {
    RG.presenting = true;
    document.body.classList.add('present');
    if (RG.hookStepper && nav.currentId() === 'hook') RG.hookStepper.reset();
    var de = document.documentElement;
    if (de.requestFullscreen && !document.fullscreenElement) { try { de.requestFullscreen().catch(function () {}); } catch (e) { /* not allowed here */ } }
    hud.setAttribute('aria-hidden', 'false');
    window.scrollTo(0, 0);
    update(); relayout();
  }
  function exit() {
    RG.presenting = false;
    document.body.classList.remove('present');
    if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(function () {});
    hud.setAttribute('aria-hidden', 'true');
    relayout();
  }
  function next() {
    var b = builds[nav.currentId()];
    if (b && b()) return;
    if (index() < nav.pages.length - 1) goTo(index() + 1);
  }
  function prev() {
    var b = unbuilds[nav.currentId()];
    if (b && b()) return;
    if (index() > 0) goTo(index() - 1);
  }
  document.addEventListener('keydown', function (e) {
    var tag = (e.target && e.target.tagName) || '';
    if (/INPUT|TEXTAREA|SELECT/.test(tag) || e.metaKey || e.ctrlKey || e.altKey) return;
    if (!RG.presenting) {
      if (e.key === 'p' || e.key === 'P') { e.preventDefault(); enter(); }
      return;
    }
    if (e.key === 'Escape' || e.key === 'p' || e.key === 'P') { e.preventDefault(); exit(); }
    else if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') { e.preventDefault(); next(); }
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); prev(); }
    else if (e.key === 'Home') { e.preventDefault(); goTo(0); }
    else if (e.key === 'End') { e.preventDefault(); goTo(nav.pages.length - 1); }
  });
  document.addEventListener('rg:page', function () { if (RG.presenting) { update(); relayout(); } });
  if (btn) btn.addEventListener('click', function () { if (RG.presenting) exit(); else enter(); });
  RG.$('#hud-next').addEventListener('click', next);
  RG.$('#hud-prev').addEventListener('click', prev);
  RG.$('#hud-exit').addEventListener('click', exit);
  RG.present = { enter: enter, exit: exit, next: next, prev: prev };
})();
