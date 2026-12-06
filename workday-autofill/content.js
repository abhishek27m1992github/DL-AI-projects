(() => {
  if (window.__wdAutofillLoaded) return;
  window.__wdAutofillLoaded = true;

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const norm = (s) => (s || '').toLowerCase().replace(/\s+/g, ' ').trim();
  const visible = (el) => !!(el && (el.offsetParent || el.getClientRects().length));
  const byId = (root, id) => root.querySelector(`[data-automation-id="${id}"]`);
  const firstOf = (root, ids) => {
    for (const id of ids) { const el = byId(root, id); if (el) return el; }
    return null;
  };

  async function waitFor(fn, timeout = 2500) {
    const start = Date.now();
    while (Date.now() - start < timeout) {
      const r = fn();
      if (r) return r;
      await sleep(100);
    }
    return null;
  }

  // Return the real control inside a Workday wrapper element
  function ctl(el) {
    if (!el) return null;
    if (el.matches('input,textarea,button,select')) return el;
    return (
      el.querySelector('button[aria-haspopup]') ||
      el.querySelector('input:not([type=hidden]):not([type=checkbox]):not([type=radio]),textarea,select') ||
      el.querySelector('button') ||
      el
    );
  }

  function click(el) {
    ['mousedown', 'mouseup', 'click'].forEach((t) =>
      el.dispatchEvent(new MouseEvent(t, { bubbles: true, cancelable: true, view: window }))
    );
  }

  // React-safe value setter
  function setText(el, value) {
    el.focus();
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    el.dispatchEvent(new Event('blur', { bubbles: true }));
  }

  function bestMatch(opts, text) {
    const t = norm(text);
    return (
      opts.find((o) => norm(o.textContent) === t) ||
      opts.find((o) => norm(o.textContent).startsWith(t)) ||
      opts.find((o) => norm(o.textContent).includes(t)) ||
      null
    );
  }

  const optionNodes = () =>
    [...document.querySelectorAll('[role="option"],[data-automation-id="promptOption"]')].filter(visible);

  async function pickDropdown(wrapper, text) {
    const btn = ctl(wrapper);
    if (!btn) return false;
    const current = norm(btn.textContent);
    if (current && current !== 'select one' && current.includes(norm(text))) return true;
    click(btn);
    const opts = await waitFor(() => { const o = optionNodes(); return o.length ? o : null; });
    if (!opts) return false;
    const m = bestMatch(opts, text);
    if (m) { click(m); await sleep(250); return true; }
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    return false;
  }

  async function pickPrompt(wrapper, text, allowFirst = false) {
    const input = wrapper.matches('input') ? wrapper : wrapper.querySelector('input:not([type=hidden])');
    if (!input) return false;
    setText(input, text);
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
    const opts = await waitFor(() => { const o = optionNodes(); return o.length ? o : null; }, 3000);
    if (!opts) return false;
    const m = bestMatch(opts, text) || (allowFirst ? opts[0] : null);
    if (!m) return false;
    click(m);
    await sleep(300);
    return true;
  }

  async function smartPick(wrapper, text, allowFirst) {
    if (!wrapper) return false;
    if (wrapper.querySelector('button[aria-haspopup]') || wrapper.matches('button[aria-haspopup]'))
      return pickDropdown(wrapper, text);
    return pickPrompt(wrapper, text, allowFirst);
  }

  const has = (v) => v !== undefined && v !== null && String(v).trim() !== '';

  // ---------- Resume upload ----------
  async function uploadResume(report) {
    const { resume } = await chrome.storage.local.get('resume');
    if (!resume) return;
    const input = document.querySelector('[data-automation-id="file-upload-input-ref"]') ||
      document.querySelector('input[type=file]');
    if (!input) return;
    if (document.querySelector('[data-automation-id="file-upload-successful"]')) return;
    const blob = await (await fetch(resume.data)).blob();
    const file = new File([blob], resume.name, { type: resume.type || blob.type });
    const dt = new DataTransfer();
    dt.items.add(file);
    input.files = dt.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    report.filled.push('Resume upload');
    await sleep(800);
  }

  // ---------- Dynamic sections (experience / education) ----------
  function blocksOf(section, prefix) {
    return [...section.querySelectorAll(`[data-automation-id^="${prefix}-"]`)].filter((b) =>
      new RegExp(`^${prefix}-\\d+$`).test(b.getAttribute('data-automation-id'))
    );
  }

  async function ensureBlocks(section, prefix, needed) {
    while (blocksOf(section, prefix).length < needed) {
      const before = blocksOf(section, prefix).length;
      const add = section.querySelector('[data-automation-id="add-button"],[data-automation-id="add-another-button"]') ||
        [...section.querySelectorAll('button')].find((b) => /^add/i.test(b.textContent.trim()));
      if (!add) return;
      click(add);
      const ok = await waitFor(() => blocksOf(section, prefix).length > before, 3000);
      if (!ok) return;
      await sleep(300);
    }
  }

  async function setDate(scope, month, year) {
    const m = scope.querySelector('[data-automation-id="dateSectionMonth-input"]');
    const y = scope.querySelector('[data-automation-id="dateSectionYear-input"]');
    if (m && has(month)) setText(m, String(month).padStart(2, '0'));
    if (y && has(year)) setText(y, String(year));
    return !!((m && has(month)) || (y && has(year)));
  }

  async function fillExperience(list, report) {
    const section = byId(document, 'workExperienceSection');
    if (!section || !list.length) return;
    await ensureBlocks(section, 'workExperience', list.length);
    const blocks = blocksOf(section, 'workExperience');
    for (let i = 0; i < Math.min(blocks.length, list.length); i++) {
      const b = blocks[i], e = list[i];
      const t = (id, v) => { const el = ctl(byId(b, id)); if (el && has(v)) { setText(el, v); return true; } return false; };
      t('jobTitle', e.title); t('company', e.company); t('location', e.location);
      const desc = b.querySelector('textarea'); if (desc && has(e.description)) setText(desc, e.description);
      const cur = b.querySelector('[data-automation-id="currentlyWorkHere"] input, input[type=checkbox]');
      if (cur && !!cur.checked !== !!e.current) click(cur);
      const start = byId(b, 'formField-startDate') || b;
      await setDate(start, e.startMonth, e.startYear);
      if (!e.current) {
        const end = byId(b, 'formField-endDate');
        if (end) await setDate(end, e.endMonth, e.endYear);
      }
      report.filled.push(`Experience ${i + 1}: ${e.company || e.title || ''}`);
    }
  }

  async function fillEducation(list, report) {
    const section = byId(document, 'educationSection');
    if (!section || !list.length) return;
    await ensureBlocks(section, 'education', list.length);
    const blocks = blocksOf(section, 'education');
    for (let i = 0; i < Math.min(blocks.length, list.length); i++) {
      const b = blocks[i], e = list[i];
      const school = byId(b, 'school') || byId(b, 'schoolName');
      if (school && has(e.school)) await smartPick(school, e.school, false) || ctl(school) && setText(ctl(school), e.school);
      const degree = byId(b, 'degree');
      if (degree && has(e.degree)) await smartPick(degree, e.degree, false);
      const field = byId(b, 'fieldOfStudy');
      if (field && has(e.field)) await smartPick(field, e.field, true);
      const gpa = ctl(byId(b, 'gpa')); if (gpa && has(e.gpa)) setText(gpa, e.gpa);
      const fy = b.querySelector('[data-automation-id="formField-firstYearAttended"] input,[data-automation-id="firstYearAttended"] input');
      const ly = b.querySelector('[data-automation-id="formField-lastYearAttended"] input,[data-automation-id="lastYearAttended"] input');
      if (fy && has(e.startYear)) setText(fy, e.startYear);
      if (ly && has(e.endYear)) setText(ly, e.endYear);
      report.filled.push(`Education ${i + 1}: ${e.school || ''}`);
    }
  }

  async function fillSkills(skills, report) {
    const section = byId(document, 'skillsSection');
    if (!section || !has(skills)) return;
    const input = section.querySelector('input:not([type=hidden])');
    if (!input) return;
    let n = 0;
    for (const s of skills.split(',').map((x) => x.trim()).filter(Boolean)) {
      if (await pickPrompt(section, s, true)) n++;
    }
    if (n) report.filled.push(`Skills (${n})`);
  }

  // ---------- Label-based question matching ----------
  async function answerField(field, answer) {
    const radios = [...field.querySelectorAll('input[type=radio]')];
    if (radios.length) {
      const target = radios.find((r) => {
        const lab = field.querySelector(`label[for="${r.id}"]`);
        return norm(lab ? lab.textContent : r.getAttribute('aria-label') || r.value) === norm(answer);
      });
      if (target) { click(target); return true; }
      return false;
    }
    if (field.querySelector('button[aria-haspopup]')) return pickDropdown(field, answer);
    const cb = field.querySelector('input[type=checkbox]');
    if (cb) {
      const want = /^(yes|true|y|1)$/i.test(answer.trim());
      if (!!cb.checked !== want) click(cb);
      return true;
    }
    const text = field.querySelector('textarea, input:not([type=hidden]):not([type=file])');
    if (text) {
      if (text.value) return true; // never overwrite something already filled
      setText(text, answer);
      return true;
    }
    return false;
  }

  async function fillByLabels(p, report) {
    const rules = [
      { q: 'linkedin', a: p.linkedin },
      { q: 'github', a: p.github },
      { q: 'portfolio', a: p.portfolio },
      { q: 'website', a: p.portfolio },
      ...(p.custom || []),
    ].filter((r) => has(r.q) && has(r.a));

    const fields = [...document.querySelectorAll('[data-automation-id^="formField"]')];
    for (const f of fields) {
      const label = norm((f.querySelector('label,legend') || {}).textContent || '');
      if (!label) continue;
      const rule = rules.find((r) => label.includes(norm(r.q)));
      if (!rule) continue;
      if (await answerField(f, String(rule.a))) report.filled.push(`"${label.slice(0, 40)}"`);
    }
  }

  // ---------- Main ----------
  async function fillPage() {
    const { profile: p } = await chrome.storage.local.get('profile');
    const report = { filled: [], skipped: [] };
    if (!p) { report.error = 'No profile saved yet. Open the extension and fill in your details.'; return report; }

    await uploadResume(report);

    const textMap = [
      [['legalNameSection_firstName'], p.firstName],
      [['legalNameSection_middleName'], p.middleName],
      [['legalNameSection_lastName'], p.lastName],
      [['email'], p.email],
      [['phone-number'], p.phone],
      [['addressSection_addressLine1'], p.addressLine1],
      [['addressSection_addressLine2'], p.addressLine2],
      [['addressSection_city'], p.city],
      [['addressSection_postalCode'], p.postalCode],
    ];
    const pickMap = [
      [['countryDropdown', 'country', 'addressSection_country'], p.country, false],
      [['addressSection_countryRegion', 'countryRegion'], p.state, false],
      [['phone-device-type', 'phoneType'], p.phoneType, false],
      [['country-phone-code', 'countryPhoneCode'], p.phoneCode, false],
      [['source', 'sourceSection'], p.howHeard, true],
    ];

    // Dropdowns that other fields depend on go first (country -> state)
    for (const [ids, val, first] of pickMap.slice(0, 2)) {
      const w = firstOf(document, ids);
      if (w && has(val)) (await smartPick(w, val, first)) ? report.filled.push(ids[0]) : report.skipped.push(ids[0]);
    }
    for (const [ids, val] of textMap) {
      const el = ctl(firstOf(document, ids));
      if (el && has(val)) { setText(el, val); report.filled.push(ids[0]); }
    }
    for (const [ids, val, first] of pickMap.slice(2)) {
      const w = firstOf(document, ids);
      if (w && has(val)) (await smartPick(w, val, first)) ? report.filled.push(ids[0]) : report.skipped.push(ids[0]);
    }

    await fillExperience(p.experience || [], report);
    await fillEducation(p.education || [], report);
    await fillSkills(p.skills, report);
    await fillByLabels(p, report);
    return report;
  }

  chrome.runtime.onMessage.addListener((msg, _s, send) => {
    if (msg && msg.type === 'WD_FILL') {
      fillPage().then(send).catch((e) => send({ filled: [], skipped: [], error: String(e) }));
      return true;
    }
  });

  // ---------- Floating button ----------
  function mountButton() {
    if (document.getElementById('wd-autofill-host')) return;
    const host = document.createElement('div');
    host.id = 'wd-autofill-host';
    const root = host.attachShadow({ mode: 'open' });
    root.innerHTML = `
      <style>
        button{position:fixed;right:20px;bottom:20px;z-index:2147483647;border:0;border-radius:999px;
          padding:10px 16px;font:600 13px system-ui,sans-serif;color:#fff;background:#2b3a67;
          box-shadow:0 4px 14px rgba(0,0,0,.25);cursor:pointer}
        button:hover{background:#1f2b4f} button:focus-visible{outline:3px solid #9db4ff}
        .toast{position:fixed;right:20px;bottom:64px;max-width:280px;padding:8px 12px;border-radius:8px;
          font:12px/1.4 system-ui,sans-serif;background:#fff;color:#1b1b1b;box-shadow:0 4px 14px rgba(0,0,0,.2);display:none}
      </style>
      <div class="toast"></div><button type="button">Autofill</button>`;
    const btn = root.querySelector('button'), toast = root.querySelector('.toast');
    btn.addEventListener('click', async () => {
      btn.textContent = 'Filling…'; btn.disabled = true;
      const r = await fillPage();
      btn.textContent = 'Autofill'; btn.disabled = false;
      toast.textContent = r.error || `Filled ${r.filled.length} item(s)${r.skipped.length ? `, ${r.skipped.length} need a manual look` : ''}. Review before continuing.`;
      toast.style.display = 'block';
      setTimeout(() => (toast.style.display = 'none'), 6000);
    });
    document.documentElement.appendChild(host);
  }
  mountButton();
})();
