/* Miner Pose Lab site-layer interactions. Loaded after app.js; the uploader/result logic remains in app.js. */
(function () {
  'use strict';

  const byId = (id) => document.getElementById(id);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));
  const reducedMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const scrollMode = () => reducedMotion() ? 'auto' : 'smooth';

  /* ------------------------------------------------------------------
     1. Long-scroll navigation: top menu + right-hand section rail
     ------------------------------------------------------------------ */
  const sectionIds = ['home', 'devlog', 'code', 'api-docs', 'download'];
  const sectionLinks = $$('.top-link').filter((a) => {
    const href = a.getAttribute('href') || '';
    return sectionIds.includes(href.replace(/^#/, ''));
  });
  const railLinks = $$('.section-rail [data-section-rail]');

  function currentSection() {
    const threshold = Math.max(120, window.innerHeight * 0.36);
    let active = sectionIds[0];
    for (const id of sectionIds) {
      const el = byId(id);
      if (!el) continue;
      if (el.getBoundingClientRect().top <= threshold) active = id;
    }
    // At the very bottom, the small download section can be below the 36% line.
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
      active = sectionIds[sectionIds.length - 1];
    }
    return active;
  }

  function setSectionActive(id) {
    for (const a of sectionLinks) {
      const on = (a.getAttribute('href') || '') === '#' + id;
      a.classList.toggle('is-active', on);
      if (on) a.setAttribute('aria-current', 'location');
      else a.removeAttribute('aria-current');
    }
    for (const a of railLinks) {
      const target = a.getAttribute('data-section-rail');
      const on = target === id;
      a.classList.toggle('is-active', on);
      if (on) a.setAttribute('aria-current', 'location');
      else a.removeAttribute('aria-current');
    }
  }

  let sectionFrame = 0;
  function scheduleSectionSync() {
    if (sectionFrame) return;
    sectionFrame = window.requestAnimationFrame(() => {
      sectionFrame = 0;
      setSectionActive(currentSection());
    });
  }
  window.addEventListener('scroll', scheduleSectionSync, {passive: true});
  window.addEventListener('resize', scheduleSectionSync, {passive: true});
  // The GitHub menu item is now an external repository link (not part of sectionLinks).
  // The footer GitHub link still jumps to the repository card via #github.

  /* ------------------------------------------------------------------
     2. Dev log: clickable chapter rail + a self-contained scroll view
     ------------------------------------------------------------------ */
  const devScroller = byId('devlogScroller');
  const chapters = $$('.devlog-chapter', devScroller || document);
  const devNodes = $$('.devlog-node');
  const devProgress = byId('devlogProgress');
  const devPrev = byId('devlogPrev');
  const devNext = byId('devlogNext');
  let devIndex = 0;
  let devFrame = 0;

  function setDevIndex(index) {
    if (!chapters.length) return;
    const safe = Math.max(0, Math.min(chapters.length - 1, Number(index) || 0));
    devIndex = safe;
    devNodes.forEach((node) => {
      const on = Number(node.dataset.chapter) === safe;
      node.classList.toggle('is-active', on);
      if (on) node.setAttribute('aria-current', 'step');
      else node.removeAttribute('aria-current');
    });
    if (devProgress) devProgress.textContent = String(safe + 1).padStart(2, '0') + ' / ' + String(chapters.length).padStart(2, '0');
    if (devPrev) devPrev.disabled = safe === 0;
    if (devNext) devNext.disabled = safe === chapters.length - 1;
  }

  function readDevIndex() {
    if (!devScroller || !chapters.length) return 0;
    if (devScroller.scrollTop + devScroller.clientHeight >= devScroller.scrollHeight - 2) return chapters.length - 1;
    const threshold = devScroller.scrollTop + Math.max(90, devScroller.clientHeight * 0.32);
    let idx = 0;
    for (let i = 0; i < chapters.length; i += 1) {
      if (chapters[i].offsetTop <= threshold) idx = i;
    }
    return idx;
  }

  function scheduleDevSync() {
    if (devFrame) return;
    devFrame = window.requestAnimationFrame(() => {
      devFrame = 0;
      setDevIndex(readDevIndex());
    });
  }

  function scrollToChapter(index) {
    if (!devScroller || !chapters.length) return;
    const safe = Math.max(0, Math.min(chapters.length - 1, Number(index) || 0));
    const ch = chapters[safe];
    const top = ch.getBoundingClientRect().top - devScroller.getBoundingClientRect().top + devScroller.scrollTop;
    devScroller.scrollTo({top: Math.max(0, top), behavior: scrollMode()});
    setDevIndex(safe);
  }

  if (devScroller && chapters.length) {
    devScroller.addEventListener('scroll', scheduleDevSync, {passive: true});
    devScroller.addEventListener('keydown', (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      let target = null;
      if (event.key === 'ArrowDown' || event.key === 'PageDown') target = devIndex + 1;
      else if (event.key === 'ArrowUp' || event.key === 'PageUp') target = devIndex - 1;
      else if (event.key === 'Home') target = 0;
      else if (event.key === 'End') target = chapters.length - 1;
      if (target === null) return;
      event.preventDefault();
      scrollToChapter(target);
    });
  }
  for (const node of devNodes) {
    node.addEventListener('click', () => scrollToChapter(Number(node.dataset.chapter)));
  }
  if (devPrev) devPrev.addEventListener('click', () => scrollToChapter(devIndex - 1));
  if (devNext) devNext.addEventListener('click', () => scrollToChapter(devIndex + 1));
  window.addEventListener('resize', () => { if (devScroller && chapters.length) scheduleDevSync(); }, {passive: true});

  /* ------------------------------------------------------------------
     3. API docs: tabbed examples and field tables
     ------------------------------------------------------------------ */
  const docTabs = $$('.doc-tab');
  const docPanes = $$('.doc-pane');

  function activateDoc(key, options) {
    const focus = options && options.focus;
    let selectedTab = null;
    for (const tab of docTabs) {
      const on = tab.dataset.doc === key;
      tab.classList.toggle('is-active', on);
      tab.setAttribute('aria-selected', on ? 'true' : 'false');
      tab.tabIndex = on ? 0 : -1;
      if (on) selectedTab = tab;
    }
    for (const pane of docPanes) {
      const on = pane.dataset.docPane === key;
      pane.hidden = !on;
      pane.setAttribute('aria-hidden', on ? 'false' : 'true');
    }
    if (focus && selectedTab) selectedTab.focus();
  }

  for (const tab of docTabs) {
    tab.tabIndex = tab.getAttribute('aria-selected') === 'true' ? 0 : -1;
    tab.addEventListener('click', () => activateDoc(tab.dataset.doc));
    tab.addEventListener('keydown', (event) => {
      const index = docTabs.indexOf(tab);
      let next = null;
      if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (index + 1) % docTabs.length;
      else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') next = (index - 1 + docTabs.length) % docTabs.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = docTabs.length - 1;
      if (next === null) return;
      event.preventDefault();
      activateDoc(docTabs[next].dataset.doc, {focus: true});
    });
  }

  /* ------------------------------------------------------------------
     4. Copy buttons for API snippets
     ------------------------------------------------------------------ */
  async function writeClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); return true; } catch (err) { /* fall through */ }
    }
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.top = '-1000px';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (err) { ok = false; }
    document.body.removeChild(ta);
    return ok;
  }

  for (const button of $$('.copy-btn[data-copy]')) {
    button.addEventListener('click', async () => {
      const block = byId(button.dataset.copy);
      if (!block) return;
      const original = button.textContent;
      try {
        const ok = await writeClipboard(block.textContent || '');
        button.textContent = ok ? '已复制 ✓' : '复制失败';
        button.classList.toggle('is-copied', !!ok);
      } catch (err) {
        button.textContent = '复制失败';
      }
      window.setTimeout(() => { button.textContent = original; button.classList.remove('is-copied'); }, 1700);
    });
  }

  /* ------------------------------------------------------------------
     5. Use the origin that actually served the page in API examples
     ------------------------------------------------------------------ */
  if (location.protocol === 'http:' || location.protocol === 'https:') {
    for (const node of $$('[data-api-base]')) node.textContent = location.origin;
  }

  /* ------------------------------------------------------------------
     6. The offline archive is optional until build; fill the real size when available
     ------------------------------------------------------------------ */
  function prettyBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return null;
    if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MiB';
    if (bytes >= 1024) return Math.round(bytes / 1024) + ' KiB';
    return bytes + ' B';
  }
  async function refreshDownloadSize() {
    const link = byId('downloadLink');
    const size = byId('downloadSize');
    if (!link || !size) return;
    try {
      const response = await fetch(link.href, {method: 'HEAD', cache: 'no-store'});
      if (!response.ok) return;
      const n = Number(response.headers.get('content-length'));
      const pretty = prettyBytes(n);
      if (pretty) size.textContent = pretty;
    } catch (err) { /* the static “待构建” label stays visible */ }
  }
  refreshDownloadSize();

  /* ------------------------------------------------------------------
     Initial state
     ------------------------------------------------------------------ */
  setSectionActive(currentSection());
  setDevIndex(0);
})();
