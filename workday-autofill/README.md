# Workday Autofill

A Chrome extension (Manifest V3) that fills Workday job application forms from a profile you save once. Upload your resume and your details are read from it, you review and edit them, and one click fills the form on each company's Workday page.

It never clicks Next or Submit. You review every page yourself.

## Features

- **Saved profile:** name, contact details, address, links, skills, work experience, education, and your answers to common application questions.
- **Resume import:** upload a PDF, DOCX or TXT resume and the extension fills your profile from it.
  - **Gemini only:** enter your API key on the Resume tab. The extension sends the resume to Gemini, streams the response, validates it against a strict JSON schema, and makes up to three total attempts. Validation errors are included in each retry. There is no offline profile parser or fallback.
- **Resume upload:** the saved resume file is placed into the upload box on the form.
- **Fill on any Workday page:** a **Fill this page** button in the popup and a floating **Autofill** button on the page.
- **Custom answers:** scan the current Workday page to add new visible question labels to the Questions tab, then enter your answers. The extension never guesses answers for newly discovered questions. Saved rules work with text boxes, dropdowns, radio buttons and checkboxes.
- **Backup:** export and import your profile as JSON.

## Install (Chrome)

1. Clone or download this repository.
2. Open `chrome://extensions` and turn on **Developer mode**.
3. Click **Load unpacked** and select the `Workday-autofill` folder.

To update after pulling changes, click the reload icon on the extension card. Your saved data is kept as long as you reload from the same folder.

## Usage

1. Click the extension icon. The **Resume** tab opens first.
2. Enter your Gemini API key and choose a model on the Resume tab.
3. Upload your resume. Gemini extracts the details into the Basics and Experience tabs; Education appears at the bottom of Experience.
4. Check each section, add anything missing (city, state and postal code are not always on a resume), and edit mistakes.
5. On a Workday step with new questions, open the **Questions** tab and click **Read questions from this Workday page**. Review the discovered labels and fill in their answers.
6. Click **Fill this page**, review the results, click Next yourself, and repeat on each step.

### Gemini resume import

On the Resume tab, enter your API key from [Google AI Studio](https://aistudio.google.com), then upload a resume or click **Re-read saved resume with Gemini**. Gemini is required to extract resume details. The default model is `gemini-3.5-flash-lite`; you can enter another model ID.

The extension sends streaming requests directly to Google's Gemini API. DOCX and TXT contents are extracted in the browser before being sent; supported PDFs are sent directly. It validates every parsed response against the profile schema and retries up to three total attempts, including the validation error in retries. If Gemini is unavailable or all attempts fail, the extension reports the error and does not fall back to offline parsing.

The benchmark is a test tool, not part of the extension UI. To run it, first save a Gemini API key on the Resume tab, then open `chrome-extension://<extension-id>/tests/run_baseline.html` in Chrome, replacing `<extension-id>` with the ID shown on `chrome://extensions`. It sends the same synthetic resume to `gemini-3.5-flash-lite` and `gemini-3.8-flash`, with up to three attempts per model (up to six requests). It does not use your resume. Results show successful parses, valid-JSON rate, average latency (including retries), and estimated standard paid-tier cost. After the run, use **Download Markdown report** to generate the results table; the checked-in [baseline report template](tests/gemini-model-baseline.md) has no live measurements yet. Cost estimates use Google's response token usage and the published [Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite#pricing) and [Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash#pricing) rates; free-tier billing may differ. The Flash rate is scheduled to change in 2027, which the estimate accounts for.

## Privacy

- Your profile and resume are stored in Chrome's extension storage on your computer. They are not in this repository and are not synced to other devices.
- The Gemini API key and profile are stored in Chrome's local extension storage. The key is sent directly to Google in an HTTPS request header and is not included in the repository. Because extension code runs on your computer, use an API key with suitable restrictions and quotas. Resume contents are sent to Gemini for profile extraction; check [Google's current API terms](https://ai.google.dev/gemini-api/terms) for data handling.
- The exported profile JSON contains personal details (email, phone). Do not commit it or share it.
- Do not commit an API key.

## Limitations

- Workday forms differ between companies. The question scanner reads visible labels in standard Workday form-field containers on the current step; it cannot guarantee support for every custom control or hidden question. Fields that cannot be matched are reported as "check manually", and some dropdowns may need a manual click.
- Gemini is required for resume-to-profile extraction. Review all extracted information before using it.
- Old `.doc` files are not supported. Save as DOCX or PDF.
- Dropdown values must match Workday's wording (for example "Bachelor of Technology").
- Chrome on iPhone and iPad does not support extensions. Safari on Mac needs the extension converted with `xcrun safari-web-extension-converter`.

## Project structure

```
Workday-autofill/
├── manifest.json     Extension manifest (MV3) and permissions
├── content.js        Runs on Workday pages: fills fields, dropdowns, sections, resume upload
├── popup.html        Popup interface
├── popup.js          Profile editing, question scanner, Gemini resume import, fill button
├── extract.js        DOCX/TXT and large-PDF text extraction before Gemini requests
├── ai.js             Direct Gemini streaming, schema validation and retries
├── tests/            Local browser tests and the synthetic model benchmark
├── lib/              Bundled pdf.js (pdf.min.mjs, pdf.worker.min.mjs)
└── icons/            Extension icons
```

Open `tests/test_ai.html` and `tests/test_question_scan.html` in a browser to run the local mocked client and question-scanner tests. They do not make API requests. The live two-model benchmark is separate at `tests/run_baseline.html` and requires the extension's saved Gemini API key.

## Permissions

- `storage` and `unlimitedStorage`: save your profile and resume locally.
- `activeTab` and `scripting`: run the filler on the current page.
- Host access to `*.myworkdayjobs.com`, `*.myworkdaysite.com` and `*.workday.com`: fill Workday forms.
- Host access to `generativelanguage.googleapis.com`: used for optional direct Gemini API requests.

## Third-party software

The `lib/` folder contains [pdf.js](https://github.com/mozilla/pdf.js) by Mozilla, licensed under Apache 2.0.

## Status

Local Gemini-client tests cover streaming, structured request configuration, schema validation, retries, and transient API failures. Running the live baseline requires a Gemini API key stored in the extension. Fields on live Workday pages may need adjustments for individual company sites.

# Gemini model baseline results

Run date: 18/12/2026, 11:34:46

| Model | Success | Valid-JSON rate | Average latency | Estimated paid cost |
|---|---:|---:|---:|---:|
| gemini-3.5-flash-lite | 1/1 | 100% (1/1) | 3.6 s | Partial $0.000838 |
| gemini-3.8-flash | 1/1 | 100% (1/1) | 14.9 s | $0.002246 |

The same single synthetic resume is sent to both models, with up to three attempts per model. Valid-JSON rate is measured across model responses. Cost is estimated from reported token usage at published standard paid rates; partial means usage data was missing for one or more attempts.
