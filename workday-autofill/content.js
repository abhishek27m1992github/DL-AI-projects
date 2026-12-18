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
  const normalizeQuestion = (text) => (text || '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
  const standardFieldLabels = new Set([
    'first name', 'middle name', 'last name', 'legal first name', 'legal middle name',
    'legal last name', 'preferred name', 'email', 'email address',
    'phone', 'phone number', 'phone type', 'phone country code', 'country phone code',
    'country', 'country region', 'state', 'state region', 'province', 'city',
    'postal code', 'zip code', 'postal zip code',
    'address', 'address line 1', 'address line 2', 'linkedin', 'linkedin profile',
    'github', 'github profile', 'portfolio',
    'website', 'how did you hear about us', 'skills', 'job title', 'company', 'work location',
    'company name', 'location', 'start date', 'end date', 'start month', 'start year',
    'end month', 'end year', 'currently work here', 'description', 'school',
    'degree', 'field of study', 'gpa', 'start year', 'end year', 'start year attended',
    'first year attended', 'last year attended',
  ]);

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

  async function pickDropdown(wrapper, text, timeout = 2500) {
    const btn = ctl(wrapper);
    if (!btn) return false;
    const current = norm(btn.textContent);
    if (current && current !== 'select one' && current.includes(norm(text))) return true;
    click(btn);
    const opts = await waitFor(() => { const o = optionNodes(); return o.length ? o : null; }, timeout);
    if (!opts) return false;
    const m = bestMatch(opts, text);
    if (m) { click(m); await sleep(250); return true; }
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    return false;
  }

  async function pickPrompt(wrapper, text, allowFirst = false, timeout = 3000) {
    const input = wrapper.matches('input') ? wrapper : wrapper.querySelector('input:not([type=hidden])');
    if (!input) return false;
    setText(input, text);
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
    const opts = await waitFor(() => { const o = optionNodes(); return o.length ? o : null; }, timeout);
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
  let fillToast = null;
  const reportProgress = (step) => {
    if (fillToast) {
      fillToast.textContent = `Filling: ${step}…`;
      fillToast.style.display = 'block';
    }
    chrome.runtime.sendMessage({ type: 'WD_FILL_PROGRESS', step }).catch(() => {});
  };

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
    const inputs = [...scope.querySelectorAll('input:not([type=hidden])')];
    const describe = (input) => [
      input.getAttribute('aria-label'),
      input.getAttribute('placeholder'),
      input.getAttribute('data-automation-id'),
      input.name,
    ].filter(Boolean).join(' ').toLowerCase();
    const m = scope.querySelector('[data-automation-id="dateSectionMonth-input"]') ||
      inputs.find((input) => /month|\bmm\b/.test(describe(input)));
    const y = scope.querySelector('[data-automation-id="dateSectionYear-input"]') ||
      inputs.find((input) => /year|\byyyy?\b/.test(describe(input)));
    if (m && has(month)) setText(m, String(month).padStart(2, '0'));
    if (y && has(year)) setText(y, String(year));
    return !!((m && has(month)) || (y && has(year)));
  }

  async function fillExperienceByLabels(list, report) {
    const rules = [
      { labels: ['job title', 'position'], value: (entry) => entry.title },
      { labels: ['company name', 'employer', 'company'], value: (entry) => entry.company },
      { labels: ['work location', 'location'], value: (entry) => entry.location },
      { labels: ['description', 'responsibilities'], value: (entry) => entry.description },
      { labels: ['start date', 'from date'], date: (entry) => [entry.startMonth, entry.startYear] },
      { labels: ['start month'], value: (entry) => entry.startMonth },
      { labels: ['end date', 'to date'], date: (entry) => [entry.endMonth, entry.endYear] },
      { labels: ['end month'], value: (entry) => entry.endMonth },
      { labels: ['currently work here', 'i currently work here'], value: (entry) => entry.current ? 'Yes' : 'No' },
    ];
    const fields = [...document.querySelectorAll('[data-automation-id^="formField"]')].filter(visible);
    const fieldsByRule = rules.map((rule) => {
      const aliases = rule.labels.map(normalizeQuestion);
      return fields.filter((field) => {
        const label = normalizeQuestion(
          field.querySelector('label,legend')?.textContent || field.getAttribute('aria-label') || ''
        );
        return aliases.some((alias) => label.includes(alias));
      });
    });

    if (!fieldsByRule[0].length && !fieldsByRule[1].length) {
      report.unavailable.push('Experience fields were not found on this step');
      return;
    }

    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let filled = false;
      for (let ruleIndex = 0; ruleIndex < rules.length; ruleIndex++) {
        const rule = rules[ruleIndex];
        const field = fieldsByRule[ruleIndex][i];
        if (!field) continue;
        if (rule.date) {
          const [month, yearValue] = rule.date(entry);
          if (has(month) || has(yearValue)) {
            filled = (await setDate(field, month, yearValue)) || filled;
          }
        } else {
          const value = rule.value(entry);
          if (has(value)) filled = (await answerField(field, String(value))) || filled;
        }
      }
      if (filled) report.filled.push(`Experience ${i + 1}: ${entry.company || entry.title || ''}`);
    }
  }

  async function fillExperience(list, report) {
    if (!list.length) return;
    const section = byId(document, 'workExperienceSection');
    if (!section) return fillExperienceByLabels(list, report);
    await ensureBlocks(section, 'workExperience', list.length);
    const blocks = blocksOf(section, 'workExperience');
    if (!blocks.length) return fillExperienceByLabels(list, report);
    let filledEntries = 0;
    for (let i = 0; i < Math.min(blocks.length, list.length); i++) {
      const b = blocks[i], e = list[i];
      let filled = false;
      const t = (id, v) => {
        const el = ctl(byId(b, id));
        if (!el || !has(v)) return false;
        setText(el, v);
        return true;
      };
      filled = t('jobTitle', e.title) || filled;
      filled = t('company', e.company) || filled;
      filled = t('location', e.location) || filled;
      const desc = b.querySelector('textarea');
      if (desc && has(e.description)) { setText(desc, e.description); filled = true; }
      const cur = b.querySelector('[data-automation-id="currentlyWorkHere"] input, input[type=checkbox]');
      if (cur) {
        if (!!cur.checked !== !!e.current) click(cur);
        filled = true;
      }
      const start = byId(b, 'formField-startDate') || b;
      filled = await setDate(start, e.startMonth, e.startYear) || filled;
      if (!e.current) {
        const end = byId(b, 'formField-endDate');
        if (end) filled = await setDate(end, e.endMonth, e.endYear) || filled;
      }
      if (filled) {
        filledEntries++;
        report.filled.push(`Experience ${i + 1}: ${e.company || e.title || ''}`);
      }
    }
    if (!filledEntries) await fillExperienceByLabels(list, report);
  }

  async function fillEducationByLabels(list, report) {
    const rules = [
      { labels: ['school name', 'school', 'university', 'college', 'institution'], key: 'school', suggest: true },
      { labels: ['degree'], key: 'degree', suggest: true },
      { labels: ['field of study', 'major'], key: 'field', suggest: true, allowFirst: true },
      { labels: ['gpa', 'cgpa'], key: 'gpa' },
      { labels: ['first year attended', 'start year attended'], key: 'startYear' },
      { labels: ['last year attended', 'end year attended'], key: 'endYear' },
    ];
    const fields = [...document.querySelectorAll('[data-automation-id^="formField"]')].filter(visible);
    const fieldsByRule = rules.map((rule) => {
      const aliases = rule.labels.map(normalizeQuestion);
      return fields.filter((field) => {
        const label = normalizeQuestion(
          field.querySelector('label,legend')?.textContent || field.getAttribute('aria-label') || ''
        );
        return aliases.some((alias) => label.includes(alias));
      });
    });

    if (!fieldsByRule[0].length && !fieldsByRule[1].length) {
      report.unavailable.push('Education fields were not found on this step');
      return;
    }

    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let filled = false;
      for (let ruleIndex = 0; ruleIndex < rules.length; ruleIndex++) {
        const rule = rules[ruleIndex];
        const field = fieldsByRule[ruleIndex][i];
        const value = entry[rule.key];
        if (!field || !has(value)) continue;
        if (rule.suggest) {
          let matched = await smartPick(field, String(value), !!rule.allowFirst);
          if (!matched) matched = await answerField(field, String(value));
          filled = matched || filled;
        } else {
          filled = await answerField(field, String(value)) || filled;
        }
      }
      if (filled) report.filled.push(`Education ${i + 1}: ${entry.school || ''}`);
    }
  }

  async function fillEducation(list, report) {
    if (!list.length) return;
    const section = byId(document, 'educationSection');
    if (!section) return fillEducationByLabels(list, report);
    await ensureBlocks(section, 'education', list.length);
    const blocks = blocksOf(section, 'education');
    if (!blocks.length) return fillEducationByLabels(list, report);
    let filledEntries = 0;
    for (let i = 0; i < Math.min(blocks.length, list.length); i++) {
      const b = blocks[i], e = list[i];
      let filled = false;
      const school = byId(b, 'school') || byId(b, 'schoolName');
      if (school && has(e.school)) {
        let matched = await smartPick(school, e.school, false);
        if (!matched) {
          const control = ctl(school);
          if (control?.matches('input,textarea')) { setText(control, e.school); matched = true; }
          else matched = await answerField(school, e.school);
        }
        filled = matched || filled;
      }
      const degree = byId(b, 'degree');
      if (degree && has(e.degree)) {
        let matched = await smartPick(degree, e.degree, false);
        if (!matched) matched = await answerField(degree, e.degree);
        filled = matched || filled;
      }
      const field = byId(b, 'fieldOfStudy');
      if (field && has(e.field)) {
        let matched = await smartPick(field, e.field, true);
        if (!matched) matched = await answerField(field, e.field);
        filled = matched || filled;
      }
      const gpa = ctl(byId(b, 'gpa'));
      if (gpa && has(e.gpa)) { setText(gpa, e.gpa); filled = true; }
      const fy = b.querySelector('[data-automation-id="formField-firstYearAttended"] input,[data-automation-id="firstYearAttended"] input');
      const ly = b.querySelector('[data-automation-id="formField-lastYearAttended"] input,[data-automation-id="lastYearAttended"] input');
      if (fy && has(e.startYear)) { setText(fy, e.startYear); filled = true; }
      if (ly && has(e.endYear)) { setText(ly, e.endYear); filled = true; }
      if (filled) {
        filledEntries++;
        report.filled.push(`Education ${i + 1}: ${e.school || ''}`);
      }
    }
    if (!filledEntries) await fillEducationByLabels(list, report);
  }

  async function fillSkills(skills, report) {
    if (!has(skills)) return;
    const skillField = [...document.querySelectorAll('[data-automation-id^="formField"]')].find((field) => {
      const label = normalizeQuestion(
        field.querySelector('label,legend')?.textContent || field.getAttribute('aria-label') || ''
      );
      return visible(field) && (label === 'skills' || label.includes('technical skill') || label.includes('list your skills'));
    });
    const section = byId(document, 'skillsSection');
    const target = section?.querySelector('input:not([type=hidden])') ? section : skillField || section;
    if (!target) {
      report.unavailable.push('Skills field was not found on this step');
      return;
    }
    const input = target.querySelector('input:not([type=hidden])');
    if (!input) {
      report.unavailable.push('Skills input was not found on this step');
      return;
    }
    let n = 0;
    let skipped = 0;
    for (const s of skills.split(',').map((x) => x.trim()).filter(Boolean)) {
      if (await pickPrompt(target, s, true, 500)) n++;
      else skipped++;
    }
    if (n) report.filled.push(`Skills (${n})`);
    if (skipped) report.skipped.push(`Skills (${skipped} not matched)`);
  }

  // ---------- Label-based question matching ----------
  async function answerField(field, answer, dropdownTimeout = 2500) {
    const radios = [...field.querySelectorAll('input[type=radio]')];
    if (radios.length) {
      const target = radios.find((r) => {
        const lab = field.querySelector(`label[for="${r.id}"]`);
        return norm(lab ? lab.textContent : r.getAttribute('aria-label') || r.value) === norm(answer);
      });
      if (target) { click(target); return true; }
      return false;
    }
    if (field.querySelector('button[aria-haspopup]')) return pickDropdown(field, answer, dropdownTimeout);
    const select = field.querySelector('select');
    if (select) {
      const option = bestMatch([...select.options], answer);
      if (!option) return false;
      select.value = option.value;
      select.dispatchEvent(new Event('input', { bubbles: true }));
      select.dispatchEvent(new Event('change', { bubbles: true }));
      return true;
    }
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
      { q: 'phone country code', a: p.phoneCode },
      { q: 'country phone code', a: p.phoneCode },
      { q: 'phone code', a: p.phoneCode },
      { q: 'address line 1', a: p.addressLine1 },
      { q: 'address line 2', a: p.addressLine2 },
      { q: 'first name', a: p.firstName },
      { q: 'middle name', a: p.middleName },
      { q: 'last name', a: p.lastName },
      { q: 'email address', a: p.email },
      { q: 'email', a: p.email },
      { q: 'phone number', a: p.phone },
      { q: 'telephone', a: p.phone },
      { q: 'phone', a: p.phone },
      { q: 'postal code', a: p.postalCode },
      { q: 'zip code', a: p.postalCode },
      { q: 'city', a: p.city },
      { q: 'state / region', a: p.state },
      { q: 'state region', a: p.state },
      { q: 'state', a: p.state },
      { q: 'province', a: p.state },
      { q: 'country / region', a: p.country },
      { q: 'country region', a: p.country },
      { q: 'country', a: p.country },
      { q: 'how did you hear about us', a: p.howHeard },
      { q: 'linkedin', a: p.linkedin },
      { q: 'github', a: p.github },
      { q: 'portfolio', a: p.portfolio },
      { q: 'website', a: p.portfolio },
      ...(p.custom || []),
    ].filter((r) => has(r.q) && has(r.a));

    const fields = [...document.querySelectorAll('[data-automation-id^="formField"]')].filter(visible);
    let matchedCount = 0;
    for (const f of fields) {
      const label = norm((f.querySelector('label,legend') || {}).textContent || '');
      if (!label) continue;
      const rule = rules.find((r) => label.includes(norm(r.q)));
      if (!rule) continue;
      matchedCount++;
      reportProgress(`answering question ${matchedCount}: ${label.slice(0, 36)}`);
      if (await answerField(f, String(rule.a), 1000)) {
        report.filled.push(`"${label.slice(0, 40)}"`);
      } else {
        report.skipped.push(`"${label.slice(0, 40)}"`);
      }
    }
  }

  function scanQuestions() {
    const questions = new Set();
    const fields = [...document.querySelectorAll('[data-automation-id^="formField"]')];
    for (const field of fields) {
      if (!visible(field)) continue;
      const hasControl = field.querySelector(
        'input,textarea,select,button,[role="combobox"],[role="textbox"],[role="radio"],[role="checkbox"],[contenteditable="true"]'
      );
      if (!hasControl) continue;
      const labelledBy = (field.getAttribute('aria-labelledby') || '')
        .split(/\s+/)
        .map((id) => document.getElementById(id)?.textContent || '')
        .join(' ');
      const label = (
        field.querySelector('label,legend')?.textContent ||
        field.getAttribute('aria-label') ||
        labelledBy
      ).replace(/\s*\*\s*/g, ' ').replace(/\s+/g, ' ').replace(/\s*:\s*$/, '').trim();
      const normalized = normalizeQuestion(label);
      if (!label || label.length > 240 || !normalized || standardFieldLabels.has(normalized)) continue;
      questions.add(label);
    }
    return [...questions];
  }

  // ---------- Main ----------
  async function fillPage() {
    reportProgress('loading your saved profile');
    const { profile: p } = await chrome.storage.local.get('profile');
    const report = { filled: [], skipped: [], unavailable: [] };
    if (!p) { report.error = 'No profile saved yet. Open the extension and fill in your details.'; return report; }

    reportProgress('uploading your resume');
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
    reportProgress('filling contact details');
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

    reportProgress('filling work experience');
    await fillExperience(p.experience || [], report);
    reportProgress('filling education');
    await fillEducation(p.education || [], report);
    reportProgress('filling skills');
    await fillSkills(p.skills, report);
    reportProgress('filling custom questions');
    await fillByLabels(p, report);
    return report;
  }

  chrome.runtime.onMessage.addListener((msg, _s, send) => {
    if (msg && msg.type === 'WD_SCAN_QUESTIONS') {
      send({ questions: scanQuestions() });
      return;
    }
    if (msg && msg.type === 'WD_FILL') {
      fillPage().then(send).catch((e) => send({ filled: [], skipped: [], error: String(e) }));
      return true;
    }
  });

  // ---------- Floating button ----------
  function mountButton() {
    document.getElementById('wd-autofill-host')?.remove();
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
    fillToast = toast;
    btn.addEventListener('click', async () => {
      btn.textContent = 'Filling…'; btn.disabled = true;
      toast.textContent = 'Starting autofill…';
      toast.style.display = 'block';
      let message;
      try {
        const report = await fillPage();
        message = report.error || (report.filled.length
          ? `Filled ${report.filled.length} item(s)${report.skipped.length ? `, ${report.skipped.length} need a manual look` : ''}. Review before continuing.`
          : `No saved profile values matched this step.${report.unavailable.length ? ` ${report.unavailable.join('; ')}.` : ''}${report.skipped.length ? ` ${report.skipped.join('; ')}.` : ''} For application questions, scan them in the Questions tab and add answers.`);
      } catch (error) {
        const detail = error.message || String(error);
        message = detail.includes('Extension context invalidated')
          ? 'The extension was reloaded. Refresh this Workday tab, then click Autofill again.'
          : `Autofill failed: ${detail}`;
      } finally {
        btn.textContent = 'Autofill';
        btn.disabled = false;
      }
      toast.textContent = message;
      toast.style.display = 'block';
      setTimeout(() => (toast.style.display = 'none'), 6000);
    });
    document.documentElement.appendChild(host);
  }
  mountButton();
})();
