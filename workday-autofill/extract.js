/* Resume file -> plain text. PDF via bundled pdf.js, DOCX via built-in unzip, TXT directly. */
(function (root) {
  async function inflateRaw(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  async function unzipMatching(buf, pred) {
    const u8 = new Uint8Array(buf);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let e = u8.length - 22;
    while (e >= 0 && dv.getUint32(e, true) !== 0x06054b50) e--;
    if (e < 0) throw new Error('This file is not a valid .docx');
    const count = dv.getUint16(e + 10, true);
    let p = dv.getUint32(e + 16, true);
    const out = {};
    for (let i = 0; i < count; i++) {
      if (dv.getUint32(p, true) !== 0x02014b50) break;
      const method = dv.getUint16(p + 10, true), csize = dv.getUint32(p + 20, true);
      const nlen = dv.getUint16(p + 28, true), elen = dv.getUint16(p + 30, true), clen = dv.getUint16(p + 32, true);
      const off = dv.getUint32(p + 42, true);
      const name = new TextDecoder().decode(u8.subarray(p + 46, p + 46 + nlen));
      if (pred(name)) {
        const start = off + 30 + dv.getUint16(off + 26, true) + dv.getUint16(off + 28, true);
        const data = u8.subarray(start, start + csize);
        out[name] = method === 0 ? data : await inflateRaw(data);
      }
      p += 46 + nlen + elen + clen;
    }
    return out;
  }

  const decodeXml = (s) => s
    .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(+n)).replace(/&amp;/g, '&');

  async function docxToText(buf) {
    const files = await unzipMatching(buf, (n) => /^word\/(document|header\d*)\.xml$/.test(n));
    const names = Object.keys(files).sort((a, b) => (a.includes('header') ? -1 : 1) - (b.includes('header') ? -1 : 1));
    if (!names.length) throw new Error('No text found in this .docx');
    return names.map((n) => decodeXml(
      new TextDecoder().decode(files[n])
        .replace(/<\/w:p>/g, '\n').replace(/<w:tab\/>/g, '\t').replace(/<w:br[^>]*\/>/g, '\n')
        .replace(/<\/w:tc>/g, '\t').replace(/<\/w:tr>/g, '\n').replace(/<[^>]+>/g, '')
    )).join('\n');
  }

  async function pdfToText(buf, pdfjs) {
    const doc = await pdfjs.getDocument({ data: new Uint8Array(buf) }).promise;
    const lines = [];
    for (let p = 1; p <= doc.numPages; p++) {
      const page = await doc.getPage(p);
      const tc = await page.getTextContent();
      let line = '', lastY = null, prevEnd = null;
      for (const it of tc.items) {
        if (typeof it.str !== 'string' || !it.transform) continue;
        const x = it.transform[4], y = it.transform[5], h = it.height || 10;
        if (lastY !== null && Math.abs(y - lastY) > Math.max(2.5, h * 0.4)) {
          if (line.trim()) lines.push(line.trim());
          line = ''; prevEnd = null;
        }
        if (prevEnd !== null && x - prevEnd > h * 0.2 && !/^\s/.test(it.str) && !/\s$/.test(line)) line += ' ';
        line += it.str;
        prevEnd = x + (it.width || 0); lastY = y;
        if (it.hasEOL) { if (line.trim()) lines.push(line.trim()); line = ''; prevEnd = null; lastY = null; }
      }
      if (line.trim()) lines.push(line.trim());
    }
    return lines.join('\n');
  }

  async function extractText(name, buf, loadPdfjs) {
    const ext = (name.split('.').pop() || '').toLowerCase();
    if (ext === 'pdf') return pdfToText(buf, await loadPdfjs());
    if (ext === 'docx') return docxToText(buf);
    if (ext === 'txt' || ext === 'md') return new TextDecoder().decode(buf);
    if (ext === 'doc') throw new Error('Old .doc files are not supported. Save it as .docx or PDF first.');
    throw new Error('Unsupported file type. Use PDF, DOCX or TXT.');
  }

  root.ResumeExtract = { extractText, pdfToText, docxToText };
  if (typeof module !== 'undefined') module.exports = root.ResumeExtract;
})(typeof self !== 'undefined' ? self : globalThis);
