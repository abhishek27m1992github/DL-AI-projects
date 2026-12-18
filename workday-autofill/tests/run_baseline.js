const status = document.getElementById('status');
const button = document.getElementById('run');
const downloadButton = document.getElementById('download');
const results = document.getElementById('results');
let latestResult;

function renderBenchmark(result) {
  results.replaceChildren();
  const table = document.createElement('table');
  const headings = ['Model', 'Success', 'Valid JSON', 'Avg latency', 'Est. paid cost'];
  const header = document.createElement('tr');
  headings.forEach((heading) => {
    const cell = document.createElement('th');
    cell.textContent = heading;
    header.appendChild(cell);
  });
  table.appendChild(header);

  result.rows.forEach((row) => {
    const tr = document.createElement('tr');
    const values = [
      row.model,
      `${row.successCount}/${row.caseCount}`,
      row.validJsonRate === null
        ? 'No model output'
        : `${(row.validJsonRate * 100).toFixed(0)}% (${row.validJsonCount}/${row.responseCount})`,
      `${(row.averageLatencyMs / 1000).toFixed(1)} s`,
      row.costComplete ? `$${row.costUsd.toFixed(6)}` : `Partial $${row.costUsd.toFixed(6)}`,
    ];
    values.forEach((value) => {
      const cell = document.createElement('td');
      cell.textContent = value;
      tr.appendChild(cell);
    });
    table.appendChild(tr);
  });
  results.appendChild(table);

  const note = document.createElement('p');
  note.textContent = `One identical synthetic resume per model · up to 3 attempts per model · ${new Date(result.ranAt).toLocaleString()}. Cost is estimated at Google's standard paid rates; partial means usage data was missing for one or more attempts.`;
  results.appendChild(note);
  result.rows.forEach((row) => {
    if (!row.errors.length) return;
    const error = document.createElement('p');
    error.className = 'error';
    error.textContent = `${row.model} failures: ${row.errors.join(' | ')}`;
    results.appendChild(error);
  });
}

function markdownReport(result) {
  const rows = result.rows.map((row) => {
    const validJson = row.validJsonRate === null
      ? 'No model output'
      : `${(row.validJsonRate * 100).toFixed(0)}% (${row.validJsonCount}/${row.responseCount})`;
    const cost = row.costComplete ? `$${row.costUsd.toFixed(6)}` : `Partial $${row.costUsd.toFixed(6)}`;
    return `| ${row.model} | ${row.successCount}/${row.caseCount} | ${validJson} | ${(row.averageLatencyMs / 1000).toFixed(1)} s | ${cost} |`;
  });
  return [
    '# Gemini model baseline results',
    '',
    `Run date: ${new Date(result.ranAt).toLocaleString()}`,
    '',
    '| Model | Success | Valid-JSON rate | Average latency | Estimated paid cost |',
    '|---|---:|---:|---:|---:|',
    ...rows,
    '',
    'The same single synthetic resume is sent to both models, with up to three attempts per model. Valid-JSON rate is measured across model responses. Cost is estimated from reported token usage at published standard paid rates; partial means usage data was missing for one or more attempts.',
    '',
  ].join('\n');
}

function downloadReport(result) {
  const file = new Blob([markdownReport(result)], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(file);
  const anchor = Object.assign(document.createElement('a'), {
    href: url,
    download: 'gemini-model-baseline.md',
  });
  anchor.click();
  URL.revokeObjectURL(url);
}

async function initialize() {
  if (!globalThis.chrome?.storage?.local) {
    status.textContent = 'Open this page from the installed extension URL so it can access the saved API key.';
    status.className = 'error';
    button.disabled = true;
    return;
  }
  const stored = await chrome.storage.local.get(['geminiKey', 'geminiBaselineResults']);
  if (!stored.geminiKey?.trim()) {
    status.textContent = 'Save a Gemini API key on the extension Resume tab before running the baseline.';
    status.className = 'error';
    button.disabled = true;
    return;
  }
  status.textContent = 'Ready. The saved API key will not be displayed.';
  if (stored.geminiBaselineResults) {
    latestResult = stored.geminiBaselineResults;
    renderBenchmark(latestResult);
    downloadButton.disabled = false;
  }
}

downloadButton.addEventListener('click', () => {
  if (latestResult) downloadReport(latestResult);
});

button.addEventListener('click', async () => {
  const stored = await chrome.storage.local.get('geminiKey');
  if (!stored.geminiKey?.trim()) {
    status.textContent = 'Save a Gemini API key on the extension Resume tab before running the baseline.';
    status.className = 'error';
    return;
  }
  if (!window.confirm('This sends the same synthetic resume to both Gemini models, with up to 3 attempts per model (up to 6 requests). Continue?')) return;

  button.disabled = true;
  status.className = '';
  try {
    const result = await GeminiBaseline.run({
      key: stored.geminiKey,
      onProgress: (message) => { status.textContent = message; },
    });
    await chrome.storage.local.set({ geminiBaselineResults: result });
    latestResult = result;
    renderBenchmark(result);
    downloadButton.disabled = false;
    status.textContent = 'Baseline complete. Results are saved in extension storage.';
  } catch (error) {
    status.textContent = error.message || 'Baseline failed.';
    status.className = 'error';
  } finally {
    button.disabled = false;
  }
});

initialize().catch((error) => {
  status.textContent = error.message || 'Could not load benchmark settings.';
  status.className = 'error';
  button.disabled = true;
});
