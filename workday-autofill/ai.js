/* Streams resume extraction through the local Python service. */
(function (root) {
  const API_URL = 'http://127.0.0.1:8000/parse';
  const DEFAULT_MODEL = 'gemini-3.8-flash';

  const PROFILE_KEYS = [
    'firstName', 'middleName', 'lastName', 'email', 'phone', 'phoneCode', 'country',
    'city', 'state', 'postalCode', 'addressLine1', 'linkedin', 'github', 'portfolio', 'skills',
    'experience', 'education',
  ];
  const EXPERIENCE_KEYS = [
    'title', 'company', 'location', 'startMonth', 'startYear', 'endMonth', 'endYear', 'current', 'description',
  ];
  const EDUCATION_KEYS = ['school', 'degree', 'field', 'gpa', 'startYear', 'endYear'];

  const exactKeys = (value, keys) => value && typeof value === 'object' &&
    !Array.isArray(value) && keys.length === Object.keys(value).length &&
    keys.every((key) => Object.prototype.hasOwnProperty.call(value, key));

  function validateProfile(value) {
    if (!exactKeys(value, PROFILE_KEYS) ||
        PROFILE_KEYS.filter((key) => key !== 'experience' && key !== 'education')
          .some((key) => typeof value[key] !== 'string') ||
        !Array.isArray(value.experience) || !Array.isArray(value.education)) {
      throw new Error('Python service returned data outside the resume schema.');
    }
    if (value.experience.some((entry) =>
      !exactKeys(entry, EXPERIENCE_KEYS) ||
      EXPERIENCE_KEYS.some((key) => typeof entry[key] !== (key === 'current' ? 'boolean' : 'string'))
    )) throw new Error('Python service returned an invalid experience entry.');
    if (value.education.some((entry) =>
      !exactKeys(entry, EDUCATION_KEYS) || EDUCATION_KEYS.some((key) => typeof entry[key] !== 'string')
    )) throw new Error('Python service returned an invalid education entry.');
    return value;
  }

  const str = (v) => (v === null || v === undefined ? '' : String(v).trim());
  const digits2 = (v) => { const s = str(v).replace(/\D/g, ''); return s ? s.padStart(2, '0').slice(-2) : ''; };
  const year = (v) => { const m = str(v).match(/\d{4}/); return m ? m[0] : ''; };

  function normalize(o) {
    const out = {};
    ['firstName', 'middleName', 'lastName', 'email', 'phone', 'phoneCode', 'country', 'city', 'state',
      'postalCode', 'addressLine1', 'linkedin', 'github', 'portfolio'].forEach((k) => { out[k] = str(o[k]); });
    out.phone = out.phone.replace(/\D/g, '').slice(-10) || out.phone;
    out.skills = str(o.skills);
    out.experience = o.experience.map((e) => ({
      title: str(e.title), company: str(e.company), location: str(e.location),
      startMonth: digits2(e.startMonth), startYear: year(e.startYear),
      endMonth: e.current ? '' : digits2(e.endMonth), endYear: e.current ? '' : year(e.endYear),
      current: e.current, description: str(e.description).slice(0, 2000),
    })).filter((e) => e.title || e.company);
    out.education = o.education.map((e) => ({
      school: str(e.school), degree: str(e.degree), field: str(e.field), gpa: str(e.gpa),
      startYear: year(e.startYear), endYear: year(e.endYear),
    })).filter((e) => e.school || e.degree);
    return out;
  }

  function parseEvent(raw) {
    const data = raw.split(/\r?\n/).filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trim()).join('\n');
    return data ? JSON.parse(data) : null;
  }

  async function parse({ key, model, text, pdf, onChunk = () => {}, onRetry = () => {} }) {
    if (!key || !key.trim()) throw new Error('Enter your Gemini API key on the Resume tab first.');
    const body = new FormData();
    if (pdf) body.append('resume', new Blob([pdf], { type: 'application/pdf' }), 'resume.pdf');
    else body.append('text', String(text || '').slice(0, 60000));

    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 90000);
    let response;
    try {
      response = await fetch(API_URL, {
        method: 'POST',
        headers: {
          'X-Extension-Request': 'workday-autofill',
          'X-Gemini-Api-Key': key.trim(),
          'X-Gemini-Model': model || DEFAULT_MODEL,
        },
        body,
        signal: ctl.signal,
      });
    } catch (e) {
      clearTimeout(timer);
      throw new Error(e.name === 'AbortError'
        ? 'Python/Gemini request timed out.'
        : 'Could not connect to the Python service. Start it with `python server.py`.');
    }

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try { detail = (await response.json()).detail || detail; } catch { /* Keep the HTTP status. */ }
      clearTimeout(timer);
      throw new Error(detail);
    }
    if (!response.body) {
      clearTimeout(timer);
      throw new Error('Python service did not return a streaming response.');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '', completed = null;
    const consume = (raw) => {
      const message = parseEvent(raw);
      if (!message) return;
      if (message.type === 'chunk') onChunk(message.text);
      else if (message.type === 'retry') onRetry(message.error);
      else if (message.type === 'error') throw new Error(message.message);
      else if (message.type === 'complete') completed = message.data;
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        let boundary;
        while ((boundary = buffer.indexOf('\n\n')) !== -1) {
          consume(buffer.slice(0, boundary));
          buffer = buffer.slice(boundary + 2);
        }
        if (done) break;
      }
      if (buffer.trim()) consume(buffer);
    } catch (e) {
      if (e.name === 'AbortError') throw new Error('Python/Gemini request timed out.');
      throw e;
    } finally {
      reader.releaseLock();
      clearTimeout(timer);
    }
    if (!completed) throw new Error('Python service ended without a validated resume profile.');
    return normalize(validateProfile(completed));
  }

  root.GeminiParser = { parse, normalize, validateProfile, DEFAULT_MODEL };
  if (typeof module !== 'undefined') module.exports = root.GeminiParser;
})(typeof self !== 'undefined' ? self : globalThis);
