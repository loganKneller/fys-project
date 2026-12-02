/* Re-grounding site: one page at a time. The URL hash names the page (#works, #lasts, ...), so
   pages can be linked and the browser's back button works. Sub-tabs and previous/next links are
   built here from each page's data-tab and data-short attributes. */
(function () {
  'use strict';
  var RG = window.RG, h = RG.h;
  var pages = RG.$$('section.page');
  if (!pages.length) return;
  var byId = {};
  pages.forEach(function (p) { byId[p.getAttribute('data-page')] = p; });
  var tabs = RG.$$('.tabs a');
  var current = null, home = pages[0].getAttribute('data-page');

  function short(p) { return p.getAttribute('data-short') || p.id; }
  function title(p) { var t = RG.$('h1', p); return t ? t.textContent : short(p); }

  pages.forEach(function (p, i) {
    var tab = p.getAttribute('data-tab');
    var siblings = pages.filter(function (q) { return q.getAttribute('data-tab') === tab; });
    var st = RG.$('.subtabs', p);
    if (st) {
      if (siblings.length < 2) st.remove();
      else siblings.forEach(function (q) {
        var m = short(q).match(/^(\d+)\s+(.*)$/);
        st.appendChild(h('a', { href: '#' + q.getAttribute('data-page'), 'aria-current': q === p ? 'page' : null },
          m ? [h('span', { class: 'n', text: m[1] }), m[2]] : [short(q)]));
      });
    }
    var pager = RG.$('.pager', p);
    if (pager) {
      var prev = pages[i - 1], next = pages[i + 1];
      if (prev) pager.appendChild(h('a', { class: 'prev', href: '#' + prev.getAttribute('data-page') }, [h('small', { text: '← Previous' }), h('span', { text: title(prev) })]));
      if (next) pager.appendChild(h('a', { class: 'next', href: '#' + next.getAttribute('data-page') }, [h('small', { text: 'Next →' }), h('span', { text: title(next) })]));
    }
  });

  function show(id, anchor) {
    var p = byId[id] || pages[0];
    var changed = p !== current;
    if (changed) {
      pages.forEach(function (q) { q.hidden = q !== p; });
      current = p;
      var tab = p.getAttribute('data-tab');
      tabs.forEach(function (a) { a.setAttribute('aria-current', a.getAttribute('data-tab') === tab ? 'true' : 'false'); });
      RG.refresh(p);
      document.dispatchEvent(new CustomEvent('rg:page', { detail: { id: p.getAttribute('data-page') } }));
    }
    if (anchor) requestAnimationFrame(function () { anchor.scrollIntoView({ block: 'start' }); });
    else if (changed) window.scrollTo(0, 0);
  }
  function route() {
    var id = '';
    try { id = decodeURIComponent((location.hash || '').slice(1)); } catch (e) { id = ''; }
    if (!id) { show(home); return; }
    if (byId[id]) { show(id); return; }
    var el = document.getElementById(id);
    if (el) {
      var pg = el.closest('section.page');
      if (pg) { show(pg.getAttribute('data-page'), el); return; }
      if (!current) show(home);
      el.scrollIntoView({ block: 'start' }); // e.g. the skip link
      return;
    }
    show(home);
  }
  function go(id) {
    if (('#' + id) === location.hash) { show(id); return; }
    try { location.hash = id; } catch (e) { show(id); }
    if (current !== byId[id]) show(id); // in case hashchange doesn't fire (sandboxed frames)
  }
  window.addEventListener('hashchange', route);
  RG.nav = { pages: pages, current: function () { return current; }, currentId: function () { return current ? current.getAttribute('data-page') : home; }, show: show, go: go };
  route();
})();
