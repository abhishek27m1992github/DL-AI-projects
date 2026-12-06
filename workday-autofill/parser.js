/* Resume text -> profile fields. Heuristic: results are a starting point the user reviews. */
(function (root) {
  const MON = '(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)';
  const DATE = `(?:${MON}\\.?,?\\s*\\d{4}|\\d{1,2}\\s*[\\/.-]\\s*\\d{4}|\\d{4})`;
  const PRESENT = '(?:present|current|now|till\\s+date|to\\s+date|ongoing)';
  const RANGE = new RegExp(`(${DATE})\\s*(?:-|–|—|to|until|till)\\s*(${DATE}|${PRESENT})`, 'i');
  const MONTHS = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };

  const HEADS = {
    experience: /^(?:professional\s+|work\s+|relevant\s+|industry\s+)?(?:experience|employment(?:\s+history)?|work\s+history|internships?)(?:\s+experience)?$/i,
    education: /^(?:academic\s+)?(?:education|qualifications?|academics|academic\s+background)(?:\s+(?:and|&)\s+\w+)?$/i,
    skills: /^(?:(?:technical|key|core)\s+)?(?:skills|competencies|technologies|tech\s+stack)(?:\s+(?:and|&)\s+\w+)?$/i,
    projects: /^(?:academic\s+|personal\s+|key\s+)?projects?$/i,
    other: /^(?:certifications?|achievements?|awards?|publications?|summary|profile|objective|about\s+me|professional\s+summary|career\s+objective|interests|hobbies|languages|extracurricular.*|positions?\s+of\s+responsibility|references?|declaration|links)$/i,
  };

  const TITLE = /\b(engineer|developer|scientist|intern|internship|analyst|manager|consultant|lead|associate|architect|designer|researcher|specialist|trainee|officer|head|director|programmer|administrator|executive|assistant|co-?founder|founder|fellow|apprentice|tester|sde|swe)\b/i;
  const COMPANY = /\b(inc|ltd|llp|llc|pvt|private|limited|corp|corporation|technologies|technology|solutions|systems|labs|consulting|services|bank|software|group|company|co\.)\b/i;
  const SCHOOL = /\b(university|institute|college|iit|nit|iiit|iim|academy|polytechnic)\b/i;
  const DEG_LONG = /\b(b\.?\s?tech|m\.?\s?tech|b\.?\s?sc|m\.?\s?sc|bca|mca|b\.?\s?com|m\.?\s?com|mba|pgdm|ph\.?\s?d|bachelors?|masters?|diploma)\b/i;
  const DEG_SHORT = /\b(B\.?\s?E|M\.?\s?E|B\.?\s?A|M\.?\s?A|B\.?\s?S|M\.?\s?S)\b\.?/;
  const DEG_FULL = /(bachelors?|masters?)(?:'s)?(?:\s+of\s+\w+(?:\s+(?!in\b|from\b|at\b)\w+)?)?/i;

  const DEGREE_NAMES = [
    [/^b\.?\s?tech$/i, 'Bachelor of Technology'], [/^m\.?\s?tech$/i, 'Master of Technology'],
    [/^b\.?\s?e\.?$/i, 'Bachelor of Engineering'], [/^m\.?\s?e\.?$/i, 'Master of Engineering'],
    [/^b\.?\s?sc$/i, 'Bachelor of Science'], [/^m\.?\s?sc$/i, 'Master of Science'],
    [/^b\.?\s?s\.?$/i, 'Bachelor of Science'], [/^m\.?\s?s\.?$/i, 'Master of Science'],
    [/^b\.?\s?a\.?$/i, 'Bachelor of Arts'], [/^m\.?\s?a\.?$/i, 'Master of Arts'],
    [/^bca$/i, 'Bachelor of Computer Applications'], [/^mca$/i, 'Master of Computer Applications'],
    [/^b\.?\s?com$/i, 'Bachelor of Commerce'], [/^m\.?\s?com$/i, 'Master of Commerce'],
    [/^ph\.?\s?d$/i, 'Doctor of Philosophy'], [/^mba$/i, 'MBA'], [/^pgdm$/i, 'PGDM'],
  ];

  const pad = (n) => String(n).padStart(2, '0');
  const titleCase = (s) => s.toLowerCase().replace(/\b[a-z]/g, (c) => c.toUpperCase());
  const stripBullet = (s) => s.replace(/^[\s•●▪■◦·*\-–—➢►○]+/, '').trim();

  function parseDate(s) {
    s = (s || '').trim();
    if (new RegExp('^' + PRESENT + '$', 'i').test(s)) return { present: true };
    const y = (s.match(/\d{4}/) || [])[0];
    const m = s.match(new RegExp('^(' + MON + ')', 'i'));
    if (m) return { m: pad(MONTHS[m[1].slice(0, 3).toLowerCase()]), y };
    const n = s.match(/^(\d{1,2})\s*[\/.-]\s*(\d{4})/);
    if (n) return { m: pad(+n[1]), y: n[2] };
    return { y };
  }

  function splitSections(lines) {
    const sections = { header: [] };
    let cur = 'header';
    for (const l of lines) {
      const clean = l.t.replace(/[:\-–_|]+$/, '').replace(/^[•●▪■]+/, '').trim();
      let hit = null;
      if (clean && clean.length <= 45) for (const k in HEADS) if (HEADS[k].test(clean)) { hit = k; break; }
      if (hit) { cur = hit; sections[cur] = sections[cur] || []; continue; }
      (sections[cur] = sections[cur] || []).push(l);
    }
    return sections;
  }

  function parseContact(headerLines, allText) {
    const out = {};
    const head = headerLines.map((l) => l.t).join('\n') || allText.split('\n').slice(0, 15).join('\n');
    const email = allText.match(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/);
    if (email) out.email = email[0];

    const re = /(\+\s?\d{1,3}[\s.-]?)?\d[\d\s().-]{8,16}\d/g;
    let m;
    while ((m = re.exec(head))) {
      const digits = m[0].replace(/\D/g, '');
      if (digits.length < 10 || digits.length > 13) continue;
      if (/^(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}/.test(m[0])) continue;
      if (m[0].trim().startsWith('+91') || (digits.length === 12 && digits.startsWith('91'))) {
        out.phone = digits.slice(-10); out.phoneCode = 'India (+91)'; out.country = 'India';
      } else out.phone = digits.length === 10 ? digits : digits.slice(-10);
      break;
    }

    const li = allText.match(/(?:https?:\/\/)?(?:www\.)?linkedin\.com\/in\/[A-Za-z0-9\-_%]+/i);
    if (li) out.linkedin = 'https://www.' + li[0].replace(/^https?:\/\/(www\.)?/i, '');
    const gh = allText.match(/github\.com\/([A-Za-z0-9-]+)/i);
    if (gh) out.github = 'https://github.com/' + gh[1];
    const urls = (head.match(/https?:\/\/[^\s|,]+/g) || []).filter((u) => !/linkedin|github|mailto/i.test(u));
    if (urls[0]) out.portfolio = urls[0];

    const lines = headerLines.slice(0, 8).map((l) => l.t);
    const stop = /resume|curriculum|vitae|\bcv\b|profile|summary/i;
    let name = lines.find((t) => {
      if (/[\d@/:]|http/.test(t) || stop.test(t)) return false;
      const w = t.split(/\s+/);
      return w.length >= 2 && w.length <= 4 && w.every((x) => /^[A-Za-z.'’-]+$/.test(x));
    });
    if (!name && lines[0] && lines[0].length < 40 && !/[\d@]/.test(lines[0])) name = lines[0];
    if (name) {
      if (name === name.toUpperCase()) name = titleCase(name);
      const p = name.split(/\s+/);
      out.firstName = p[0];
      if (p.length > 1) out.lastName = p[p.length - 1];
      if (p.length > 2) out.middleName = p.slice(1, -1).join(' ');
    }
    return out;
  }

  function parseSkills(lines) {
    const seen = new Set(), out = [];
    for (const l of lines) {
      let t = stripBullet(l.t);
      const c = t.indexOf(':');
      if (c > 0 && c <= 32) t = t.slice(c + 1);
      for (let s of t.split(/[,;|•·]/)) {
        s = s.trim().replace(/\.$/, '');
        if (!s || s.length > 35 || seen.has(s.toLowerCase())) continue;
        seen.add(s.toLowerCase()); out.push(s);
      }
    }
    return out.slice(0, 40).join(', ');
  }

  function parseExperience(L) {
    const dateIdx = [];
    L.forEach((l, i) => { if (RANGE.test(l.t)) dateIdx.push(i); });
    const heads = dateIdx.map((di, k) => {
      const prevDate = k > 0 ? dateIdx[k - 1] : -1;
      const prefix = [];
      let ps = di;
      for (let j = di - 1; j > prevDate && prefix.length < 2; j--) {
        const c = L[j];
        if (c.b || RANGE.test(c.t) || c.t.length > 90 || /\.$/.test(c.t) || c.t.split(/\s+/).length > 12) break;
        prefix.unshift(c.t); ps = j;
      }
      return { di, ps, prefix };
    });

    return heads.map((h, k) => {
      const line = L[h.di].t;
      const r = line.match(RANGE);
      const a = parseDate(r[1]), b = parseDate(r[2]);
      const rest = line.replace(RANGE, ' ').replace(/[()|,–—-]+\s*$/, '').replace(/^[\s|,–—-]+/, '').trim();
      const pieces = [...h.prefix, rest].filter(Boolean)
        .flatMap((s) => s.split(/\s*[|•·@]\s*|\s+[-–—]\s+|\s+at\s+/i)).map((s) => s.trim()).filter(Boolean);

      let title = '', company = '', location = '';
      for (const p of pieces) {
        if (!title && TITLE.test(p)) title = p;
        else if (!company && COMPANY.test(p.split(',')[0])) {
          const parts = p.split(',');
          company = parts[0].trim(); if (parts.length > 1) location = parts.slice(1).join(',').trim();
        } else if (/^[A-Z][\w .]+,\s*[A-Z][\w .]+$/.test(p) || /remote/i.test(p)) location = location || p;
        else if (!company) company = p;
      }
      if (!title) { const left = pieces.filter((p) => p !== company && p !== location); title = left[0] || ''; }

      const end = k + 1 < heads.length ? heads[k + 1].ps : L.length;
      const description = L.slice(h.di + 1, end).map((x) => stripBullet(x.t)).filter(Boolean).join('\n').slice(0, 2000);
      return {
        title, company, location,
        startMonth: a.m || '', startYear: a.y || '',
        endMonth: b.present ? '' : b.m || '', endYear: b.present ? '' : b.y || '',
        current: !!b.present, description,
      };
    }).filter((e) => e.title || e.company);
  }

  function normDegree(raw) {
    const t = raw.trim();
    for (const [re, name] of DEGREE_NAMES) if (re.test(t)) return name;
    return titleCase(t.replace(/\s+/g, ' '));
  }

  function parseEducation(L) {
    const entries = [];
    let cur = null;
    for (const l of L) {
      const text = stripBullet(l.t).replace(RANGE, ' ').trim();
      const long = text.match(DEG_LONG), short = !long && text.match(DEG_SHORT);
      const degMatch = long || short;
      const hasDeg = !!degMatch;
      const hasSch = SCHOOL.test(text);
      if (!cur || (hasDeg && cur.degree) || (hasSch && cur.school)) { cur = { years: [] }; entries.push(cur); }

      if (hasDeg && !cur.degree) {
        const full = text.match(DEG_FULL);
        const raw = full && full.index <= degMatch.index + 1 ? full[0] : degMatch[0];
        cur.degree = normDegree(raw);
        const rest = text.slice((full && full.index <= degMatch.index + 1 ? full.index + full[0].length : degMatch.index + degMatch[0].length));
        const f = rest.match(/^\s*(?:\(|in\b|,|-|–|:|\|)?\s*([A-Za-z][A-Za-z &/]{2,60}?)\s*(?:\)|\||,|$|\d)/i);
        if (f && !SCHOOL.test(f[1]) && !/^(from|at)\b/i.test(f[1])) cur.field = f[1].trim();
      }
      if (hasSch && !cur.school) {
        const piece = text.split(/\s*[|•·]\s*|\s+[-–—]\s+|,\s*/).find((p) => SCHOOL.test(p));
        if (piece) cur.school = piece.trim();
      }
      const g = l.t.match(/(?:cgpa|gpa)\s*[:\-]?\s*([\d.]+)/i);
      if (g && !cur.gpa) cur.gpa = g[1];
      (l.t.match(/\b(?:19|20)\d{2}\b/g) || []).forEach((y) => cur.years.push(y));
    }
    return entries.filter((e) => e.degree).map((e) => ({
      school: e.school || '', degree: e.degree, field: e.field || '', gpa: e.gpa || '',
      startYear: e.years.length > 1 ? e.years[0] : '', endYear: e.years.length ? e.years[e.years.length - 1] : '',
    }));
  }

  function parseResume(text) {
    const lines = text.replace(/\u00a0/g, ' ').split(/\r?\n/)
      .map((raw) => {
        const s = raw.replace(/\s+/g, ' ').trim();
        return { t: stripBullet(s), b: /^[•●▪■◦·*\-–—➢►○]/.test(s) };
      })
      .filter((l) => l.t);
    const sec = splitSections(lines);
    const profile = parseContact(sec.header || [], lines.map((l) => l.t).join('\n'));
    if (sec.skills) profile.skills = parseSkills(sec.skills);
    profile.experience = sec.experience ? parseExperience(sec.experience) : [];
    profile.education = sec.education ? parseEducation(sec.education) : [];
    return profile;
  }

  root.ResumeParser = { parseResume };
  if (typeof module !== 'undefined') module.exports = root.ResumeParser;
})(typeof self !== 'undefined' ? self : globalThis);
