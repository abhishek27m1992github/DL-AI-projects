const DEFAULTS = {
  firstName: '', middleName: '', lastName: '', email: '', phone: '', phoneType: 'Mobile', phoneCode: '',
  country: '', state: '', addressLine1: '', addressLine2: '', city: '', postalCode: '',
  linkedin: '', github: '', portfolio: '', howHeard: '', skills: '',
  experience: [], education: [],
  custom: [
    { q: 'authorized to work', a: 'Yes' },
    { q: 'sponsorship', a: 'No' },
    { q: 'previously worked', a: 'No' },
    { q: 'notice period', a: '' },
    { q: 'expected salary', a: '' },
  ],
};

const SCHEMAS = {
  experience: [
    ['title', 'Job title'], ['company', 'Company'], ['location', 'Location'],
    ['startMonth', 'Start month (MM)'], ['startYear', 'Start year (YYYY)'],
    ['endMonth', 'End month (MM)'], ['endYear', 'End year (YYYY)'],
    ['current', 'I currently work here', 'checkbox'], ['description', 'Description', 'textarea'],
  ],
  education: [
    ['school', 'School'], ['degree', 'Degree'], ['field', 'Field of study'],
    ['gpa', 'GPA'], ['startYear', 'Start year'], ['endYear', 'End year'],
  ],
  custom: [['q', 'Question contains…'], ['a', 'Answer']],
};
const LISTS = { experience: 'expList', education: 'eduList', custom: 'cusList' };
const TITLES = { experience: 'Job', education: 'Education', custom: 'Question' };

let profile = structuredClone(DEFAULTS);
let timer;
const $ = (id) => document.getElementById(id);

function save() {
  clearTimeout(timer);
  $('saved').textContent = 'Saving…';
  timer = setTimeout(async () => {
    await chrome.storage.local.set({ profile });
    $('saved').textContent = 'Saved';
  }, 300);
}

function bindBasics() {
  document.querySelectorAll('[data-k]').forEach((el) => {
    el.addEventListener('input', () => { profile[el.dataset.k] = el.value; save(); });
  });
  refreshBasics();
}
function refreshBasics() {
  document.querySelectorAll('[data-k]').forEach((el) => { el.value = profile[el.dataset.k] ?? ''; });
}

function renderList(key) {
  const box = $(LISTS[key]);
  box.innerHTML = '';
  profile[key].forEach((item, i) => {
    const card = document.createElement('div');
    card.className = 'item';
    const head = document.createElement('div');
    head.className = 'row';
    head.innerHTML = `<span>${TITLES[key]} ${i + 1}</span>`;
    const del = document.createElement('button');
    del.className = 'link del'; del.textContent = 'Remove';
    del.onclick = () => { profile[key].splice(i, 1); save(); renderList(key); };
    head.appendChild(del);
    card.appendChild(head);

    const grid = document.createElement('div');
    grid.className = 'grid';
    SCHEMAS[key].forEach(([k, label, type]) => {
      const wrap = document.createElement('label');
      let input;
      if (type === 'textarea') { input = document.createElement('textarea'); wrap.className = 'full'; }
      else if (type === 'checkbox') {
        input = document.createElement('input'); input.type = 'checkbox';
        wrap.className = 'full chk';
      } else if (key === 'custom') { input = document.createElement('input'); wrap.className = 'full'; }
      else input = document.createElement('input');

      if (type === 'checkbox') {
        input.checked = !!item[k];
        input.onchange = () => { item[k] = input.checked; save(); };
        wrap.append(input, document.createTextNode(label));
      } else {
        input.value = item[k] ?? '';
        input.oninput = () => { item[k] = input.value; save(); };
        wrap.append(document.createTextNode(label), input);
      }
      grid.appendChild(wrap);
    });
    card.appendChild(grid);
    box.appendChild(card);
  });
}

const questionKey = (text) => String(text || '')
  .normalize('NFKD')
  .replace(/[\u0300-\u036f]/g, '')
  .toLowerCase()
  .replace(/[^a-z0-9]+/g, ' ')
  .trim();

function setStatus(msg, cls = '') { const s = $('status'); s.textContent = msg; s.className = cls; }

let fillingTabId = null;
chrome.runtime.onMessage.addListener((msg, sender) => {
  if (msg?.type === 'WD_FILL_PROGRESS' && sender.tab?.id === fillingTabId) {
    setStatus(`Filling: ${msg.step}…`);
  }
});

async function fill() {
  const btn = $('fill');
  if (location.search.includes('tab=1')) return setStatus('This is the extension tab. Open your Workday page and click the extension icon there to fill.', 'err');
  btn.disabled = true; setStatus('Filling…');
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) throw new Error('Open a Workday application page first, then try again.');
    fillingTabId = tab.id;
    const send = () => chrome.tabs.sendMessage(tab.id, { type: 'WD_FILL' });
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
    const res = await send();
    if (!res) throw new Error('The Workday page did not return a fill result. Reload the page and try again.');
    if (res.error) return setStatus(res.error, 'err');
    if (!res.filled.length) {
      const details = [...(res.unavailable || []), ...res.skipped].filter(Boolean);
      const reason = details.length ? ` ${details.join('; ')}.` : '';
      return setStatus(`No saved profile values matched this step.${reason} For application questions, scan them in Questions and add answers.`, 'err');
    }
    const skipped = res.skipped.length ? ` Check manually: ${res.skipped.join(', ')}.` : '';
    setStatus(`Filled ${res.filled.length} item(s).${skipped} Review, then click Next yourself.`, 'ok');
  } catch (e) {
    setStatus(e.message || 'Autofill failed. Reload the Workday page and try again.', 'err');
  } finally {
    fillingTabId = null;
    btn.disabled = false;
  }
}

async function scanWorkdayQuestions() {
  const btn = $('scanQuestions');
  if (location.search.includes('tab=1')) {
    return setStatus('Open your Workday page, then click the extension icon there to scan its questions.', 'err');
  }
  btn.disabled = true;
  setStatus('Reading visible questions from Workday…');
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) throw new Error('Open a Workday application page first, then try again.');
    const send = () => chrome.tabs.sendMessage(tab.id, { type: 'WD_SCAN_QUESTIONS' });
    let result;
    try { result = await send(); }
    catch {
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
      result = await send();
    }
    if (!Array.isArray(result?.questions)) {
      throw new Error('Could not read questions. Refresh the Workday tab and try again.');
    }

    const existing = new Set((profile.custom || []).map((item) => questionKey(item.q)).filter(Boolean));
    const newQuestions = [];
    for (const question of result.questions) {
      const key = questionKey(question);
      if (!key || [...existing].some((saved) => key.includes(saved) || saved.includes(key))) continue;
      newQuestions.push(question);
      existing.add(key);
    }
    if (!newQuestions.length) {
      setStatus(`Read ${result.questions.length} question(s); no new questions to add.`, 'ok');
      return;
    }

    profile.custom = profile.custom || [];
    profile.custom.push(...newQuestions.map((q) => ({ q, a: '' })));
    save();
    renderList('custom');
    setStatus(`Added ${newQuestions.length} new question(s) with blank answers. Review and answer them in the Questions tab.`, 'ok');
  } catch (error) {
    setStatus(error.message || 'Could not read questions from this Workday page.', 'err');
  } finally {
    btn.disabled = false;
  }
}

// ---------- Resume import ----------
const BASIC_KEYS = ['firstName', 'middleName', 'lastName', 'email', 'phone', 'phoneCode', 'country',
  'city', 'state', 'postalCode', 'addressLine1', 'linkedin', 'github', 'portfolio', 'skills'];

async function loadPdfjs() {
  const pdfjs = await import('./lib/pdf.min.mjs');
  pdfjs.GlobalWorkerOptions.workerSrc = new URL('lib/pdf.worker.min.mjs', location.href).href;
  return pdfjs;
}

function showTab(name) {
  document.querySelectorAll('nav button').forEach((x) => x.setAttribute('aria-selected', x.dataset.tab === name));
  document.querySelectorAll('main section').forEach((s) => s.classList.toggle('on', s.id === name));
}

function applyParsed(parsed) {
  const overwrite = $('overwrite').checked;
  BASIC_KEYS.forEach((k) => {
    if (!parsed[k]) return;
    if (overwrite || !String(profile[k] || '').trim()) profile[k] = parsed[k];
  });
  ['experience', 'education'].forEach((k) => {
    if (parsed[k].length && (overwrite || !profile[k].length)) profile[k] = parsed[k];
  });
  refreshBasics();
  Object.keys(LISTS).forEach(renderList);
  save();
  const parts = [];
  if (parsed.firstName) parts.push('name');
  if (parsed.email || parsed.phone) parts.push('contact info');
  if (parsed.city || parsed.state || parsed.postalCode) parts.push('address');
  if (parsed.experience.length) parts.push(`${parsed.experience.length} job(s)`);
  if (parsed.education.length) parts.push(`${parsed.education.length} education entr${parsed.education.length > 1 ? 'ies' : 'y'}`);
  if (parsed.skills) parts.push('skills');
  if (!parts.length) { setStatus('Gemini did not find resume details. Check the file and try again.', 'err'); return; }
  showTab('basics');
  setStatus(`Read with Gemini: ${parts.join(', ')}. Check each tab, add anything missing, then click Fill this page.`, 'ok');
}

async function importFromBuffer(name, buf) {
  const geminiKey = $('geminiKey').value.trim();
  const geminiModel = $('geminiModel').value.trim();
  const stream = $('geminiStream');
  await chrome.storage.local.set({ geminiKey, geminiModel });
  if (!geminiKey) {
    stream.textContent = '';
    stream.hidden = true;
    return setStatus('Enter your Gemini API key to extract profile details. The resume is saved for Workday upload.', 'err');
  }

  setStatus('Reading resume with Gemini…');
  stream.textContent = '';
  stream.hidden = false;
  try {
    const isPdf = name.toLowerCase().endsWith('.pdf') && buf.byteLength < 10 * 1024 * 1024;
    const input = isPdf ? { pdf: buf } : { text: await ResumeExtract.extractText(name, buf, loadPdfjs) };
    const parsed = await GeminiParser.parse({
      key: geminiKey,
      model: geminiModel || GeminiParser.DEFAULT_MODEL,
      ...input,
      onChunk: (chunk) => { stream.textContent += chunk; stream.scrollTop = stream.scrollHeight; },
      onRetry: (error, nextAttempt) => {
        stream.textContent = `Attempt failed; retrying (${nextAttempt}/${GeminiParser.MAX_ATTEMPTS}):\n${error}\n\n`;
      },
    });
    applyParsed(parsed);
  } catch (error) {
    setStatus(`Gemini failed (${error.message}). The resume is saved, but the profile was not updated.`, 'err');
  }
}

const fileToDataUrl = (buf, type) => new Promise((res) => {
  const r = new FileReader(); r.onload = () => res(r.result); r.readAsDataURL(new Blob([buf], { type }));
});

async function handleResumeFile(f) {
  const buf = await f.arrayBuffer();
  const ext = f.name.split('.').pop().toLowerCase();
  const type = f.type || ({ pdf: 'application/pdf', docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', txt: 'text/plain' }[ext] || '');
  await chrome.storage.local.set({ resume: { name: f.name, type, data: await fileToDataUrl(buf, type) } });
  $('resumeName').textContent = `Saved: ${f.name}`;
  await importFromBuffer(f.name, buf);
}

async function reparseSavedWithGemini() {
  const { resume } = await chrome.storage.local.get('resume');
  if (!resume) return setStatus('No resume saved yet. Upload one first.', 'err');
  const buf = await (await fetch(resume.data)).arrayBuffer();
  await importFromBuffer(resume.name, buf);
}

async function init() {
  const stored = await chrome.storage.local.get(['profile', 'resume', 'geminiKey', 'geminiModel']);
  profile = { ...structuredClone(DEFAULTS), ...(stored.profile || {}) };
  bindBasics();
  Object.keys(LISTS).forEach(renderList);
  if (stored.resume) $('resumeName').textContent = `Saved: ${stored.resume.name}`;
  $('geminiKey').value = stored.geminiKey || '';
  $('geminiModel').value = stored.geminiModel || GeminiParser.DEFAULT_MODEL;

  document.querySelectorAll('nav button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach((x) => x.setAttribute('aria-selected', x === b));
    document.querySelectorAll('main section').forEach((s) => s.classList.toggle('on', s.id === b.dataset.tab));
  }));

  $('addExp').onclick = () => { profile.experience.push({}); save(); renderList('experience'); };
  $('addEdu').onclick = () => { profile.education.push({}); save(); renderList('education'); };
  $('addCus').onclick = () => { profile.custom.push({ q: '', a: '' }); save(); renderList('custom'); };
  $('scanQuestions').onclick = scanWorkdayQuestions;

  $('resumeFile').onchange = (e) => { const f = e.target.files[0]; if (f) handleResumeFile(f); e.target.value = ''; };
  $('geminiKey').oninput = (e) => chrome.storage.local.set({ geminiKey: e.target.value.trim() });
  $('geminiModel').oninput = (e) => chrome.storage.local.set({ geminiModel: e.target.value.trim() });
  $('reparseGemini').onclick = reparseSavedWithGemini;
  $('openTab').onclick = () => chrome.tabs.create({ url: chrome.runtime.getURL('popup.html?tab=1') });
  $('resumeClear').onclick = async () => { await chrome.storage.local.remove('resume'); $('resumeName').textContent = 'No resume saved.'; };

  $('fill').onclick = fill;

  $('export').onclick = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(profile, null, 2)], { type: 'application/json' }));
    const a = Object.assign(document.createElement('a'), { href: url, download: 'workday-profile.json' });
    a.click(); URL.revokeObjectURL(url);
  };
  $('import').onclick = () => $('importFile').click();
  $('importFile').onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try {
      profile = { ...structuredClone(DEFAULTS), ...JSON.parse(await f.text()) };
      await chrome.storage.local.set({ profile });
      refreshBasics(); Object.keys(LISTS).forEach(renderList);
      setStatus('Profile imported.', 'ok');
    } catch { setStatus('That file is not a valid profile JSON.', 'err'); }
  };
}
init();
