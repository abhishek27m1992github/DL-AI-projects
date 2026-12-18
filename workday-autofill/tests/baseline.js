(function (root) {
  const MODELS = ['gemini-3.5-flash-lite', 'gemini-3.8-flash'];
  const CASES = [
    {
      name: 'Synthetic resume',
      text: 'Avery Example, email avery@example.test, phone 415-555-0132. Based in Austin, Texas. Software Engineer at Northstar Labs, January 2022 to present. Skills: JavaScript, TypeScript, SQL. B.S. Computer Science, Example University, 2017 to 2021.',
    },
  ];

  function prices(model) {
    if (model === 'gemini-3.5-flash-lite') return { input: 0.3, output: 2.5 };
    if (model === 'gemini-3.8-flash') {
      const jan2027 = Date.now() >= Date.UTC(2027, 0, 1);
      return jan2027 ? { input: 1.5, output: 7.5 } : { input: 0.75, output: 3.75 };
    }
    return null;
  }

  function estimateCost(model, usage) {
    const rate = prices(model);
    const promptTokens = Number(usage?.promptTokenCount);
    const totalTokens = Number(usage?.totalTokenCount);
    if (!rate || !Number.isFinite(promptTokens) || !Number.isFinite(totalTokens)) return null;
    const outputTokens = Math.max(0, totalTokens - promptTokens);
    return (promptTokens * rate.input + outputTokens * rate.output) / 1_000_000;
  }

  async function run({ key, onProgress = () => {} }) {
    if (!key || !key.trim()) throw new Error('Save a Gemini API key in the extension before running the baseline.');
    const rows = [];

    for (const model of MODELS) {
      const row = {
        model,
        successCount: 0,
        caseCount: CASES.length,
        validJsonCount: 0,
        responseCount: 0,
        attempts: 0,
        latencyMs: 0,
        costUsd: 0,
        costComplete: true,
        errors: [],
      };

      for (let index = 0; index < CASES.length; index++) {
        const testCase = CASES[index];
        const started = performance.now();
        const attemptResults = [];
        onProgress(`Testing ${model} · ${index + 1}/${CASES.length}: ${testCase.name}`);
        try {
          await root.GeminiParser.parse({
            key,
            model,
            text: testCase.text,
            onAttempt: (result) => attemptResults.push(result),
          });
          row.successCount++;
        } catch (error) {
          row.errors.push(`${testCase.name}: ${error.message || String(error)}`);
        }
        row.latencyMs += performance.now() - started;

        for (const result of attemptResults) {
          row.attempts++;
          if (result.outputReceived) {
            row.responseCount++;
            if (result.validJSON) row.validJsonCount++;
          }
          const cost = result.usage ? estimateCost(model, result.usage) : null;
          if (cost === null) row.costComplete = false;
          else row.costUsd += cost;
        }
      }

      row.averageLatencyMs = row.latencyMs / CASES.length;
      row.validJsonRate = row.responseCount ? row.validJsonCount / row.responseCount : null;
      delete row.latencyMs;
      rows.push(row);
    }

    return { ranAt: new Date().toISOString(), rows };
  }

  root.GeminiBaseline = { run, MODELS, CASE_COUNT: CASES.length };
})(typeof self !== 'undefined' ? self : globalThis);
