# Workday Autofill

A Chrome extension (Manifest V3) that fills Workday job application forms from a profile you save once. Upload your resume and your details are read from it, you review and edit them, and one click fills the form on each company's Workday page.

It never clicks Next or Submit. You review every page yourself.

## Features

- **Saved profile:** name, contact details, address, links, skills, work experience, education, and your answers to common application questions.
- **Resume import:** upload a PDF, DOCX or TXT resume and the extension fills your profile from it.
  - **Offline reader** (default): runs fully in your browser. Nothing is sent anywhere.
  - **Gemini reader** (optional): add a Gemini API key and the resume is read by Google's Gemini API. This handles tricky layouts and scanned PDFs better.
- **Resume upload:** the saved resume file is placed into the upload box on the form.
- **Fill on any Workday page:** a **Fill this page** button in the popup and a floating **Autofill** button on the page.
- **Custom answers:** a question containing your keyword gets your answer, for example "authorized to work" gets "Yes". Works with text boxes, dropdowns, radio buttons and checkboxes.
- **Backup:** export and import your profile as JSON.

## Install (Chrome)

1. Clone or download this repository.
2. Open `chrome://extensions` and turn on **Developer mode**.
3. Click **Load unpacked** and select the `Workday-autofill` folder.

To update after pulling changes, click the reload icon on the extension card. Your saved data is kept as long as you reload from the same folder.

## Usage

1. Click the extension icon and open the **Resume** tab.
2. Upload your resume. Your details fill the Basics, Experience and Education tabs.
3. Check each tab, add anything missing (city, state and postal code are not always on a resume), and edit mistakes.
4. Open a Workday application page and click **Fill this page**.
5. Review the page, click Next yourself, and repeat on each step.

### Using Gemini (optional)

1. Create an API key at [aistudio.google.com](https://aistudio.google.com).
2. Paste it into **Gemini API key** on the Resume tab.
3. Upload your resume again, or click **Re-read saved resume with Gemini**.

The model name box defaults to `gemini-3.5-flash-lite`. Google retires models often, so if you see "model not found", replace it with a current model name from the Gemini API docs. If Gemini fails for any reason, the offline reader is used instead.

## Privacy

- Your profile, resume and API key are stored in Chrome's extension storage on your computer. They are not in this repository and are not synced to other devices.
- With a Gemini key saved, your resume is sent to Google whenever Gemini is used. Check Google's current terms for how data from the API is handled.
- The exported profile JSON contains personal details (email, phone). Do not commit it or share it.
- Do not commit an API key.

## Limitations

- Workday forms differ between companies. Fields that cannot be matched are reported as "check manually", and some dropdowns may need a manual click.
- The offline reader is heuristic. Two-column or heavily designed resumes can come out jumbled, and scanned PDFs cannot be read offline. Always review the result.
- Old `.doc` files are not supported. Save as DOCX or PDF.
- Dropdown values must match Workday's wording (for example "Bachelor of Technology").
- Chrome on iPhone and iPad does not support extensions. Safari on Mac needs the extension converted with `xcrun safari-web-extension-converter`.

## Project structure

```
Workday-autofill/
├── manifest.json     Extension manifest (MV3) and permissions
├── content.js        Runs on Workday pages: fills fields, dropdowns, sections, resume upload
├── popup.html        Popup interface
├── popup.js          Profile editing, resume import, fill button
├── parser.js         Offline resume text to profile parser
├── extract.js        Resume file to text (PDF via pdf.js, DOCX unzip, TXT)
├── ai.js             Optional Gemini resume reader
├── lib/              Bundled pdf.js (pdf.min.mjs, pdf.worker.min.mjs)
└── icons/            Extension icons
```

## Permissions

- `storage` and `unlimitedStorage`: save your profile and resume locally.
- `activeTab` and `scripting`: run the filler on the current page.
- Host access to `*.myworkdayjobs.com`, `*.myworkdaysite.com` and `*.workday.com`: fill Workday forms.
- Host access to `generativelanguage.googleapis.com`: only used for the optional Gemini reader.

## Third-party software

The `lib/` folder contains [pdf.js](https://github.com/mozilla/pdf.js) by Mozilla, licensed under Apache 2.0.

## Status

Tested with sample PDF, DOCX and TXT resumes and a simulated Gemini response. Fields on live Workday pages may need adjustments for individual company sites.
