# Workday Autofill

A Chrome extension (Manifest V3) that fills Workday job application forms from a profile you save once. Upload your resume and your details are read from it, you review and edit them, and one click fills the form on each company's Workday page.

It never clicks Next or Submit. You review every page yourself.

## Features

- **Saved profile:** name, contact details, address, links, skills, work experience, education, and your answers to common application questions.
- **Resume import:** upload a PDF, DOCX or TXT resume and the extension fills your profile from it.
  - **Offline reader** (default): runs fully in your browser. Nothing is sent anywhere.
  - **Gemini reader** (optional): enter your API key on the Resume tab. The local Python service sends the resume to Gemini Flash, streams the result, and validates it against a strict schema. Invalid JSON is retried once with the validation error.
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

1. Click the extension icon. The **Resume** tab opens first.
2. Upload your resume. Your details fill the Basics, Experience and Education tabs.
3. Check each tab, add anything missing (city, state and postal code are not always on a resume), and edit mistakes.
4. Open a Workday application page and click **Fill this page**.
5. Review the page, click Next yourself, and repeat on each step.

### Using Gemini (optional)

1. Install Python 3.10 or newer.
2. In the `workday-autofill` folder, create and activate a virtual environment, then install the service dependencies:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Start the local service with `python server.py`.
4. Reload the extension in `chrome://extensions`. On the Resume tab, enter your API key from [Google AI Studio](https://aistudio.google.com), select **Use Gemini automatically when uploading**, or click **Re-read saved resume with Gemini**.

The model field defaults to `gemini-3.8-flash`. The key is saved in Chrome's local extension storage and sent to the Python service only for a Gemini request; the service binds to localhost and does not persist the key. The extension streams the generated JSON in the Resume tab. If Gemini or the local service fails, the offline reader is used instead.

## Privacy

- Your profile and resume are stored in Chrome's extension storage on your computer. They are not in this repository and are not synced to other devices.
- The Gemini API key is stored in Chrome's local extension storage and sent to the local Python service only when Gemini is used. Resume data passes through the local service to Google. Check Google's current terms for how data from the API is handled.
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
├── ai.js             Streams requests to the local Python service
├── server.py         Local Gemini API, streaming and schema validation
├── requirements.txt  Python service dependencies
├── tests/            Python service schema and retry tests
├── lib/              Bundled pdf.js (pdf.min.mjs, pdf.worker.min.mjs)
└── icons/            Extension icons
```

Run the Python service tests with `python -m unittest discover -s tests -v`.

## Permissions

- `storage` and `unlimitedStorage`: save your profile and resume locally.
- `activeTab` and `scripting`: run the filler on the current page.
- Host access to `*.myworkdayjobs.com`, `*.myworkdaysite.com` and `*.workday.com`: fill Workday forms.
- Host access to `127.0.0.1:8000`: only used for the optional local Python Gemini service.

## Third-party software

The `lib/` folder contains [pdf.js](https://github.com/mozilla/pdf.js) by Mozilla, licensed under Apache 2.0.

## Status

Python schema, retry, and local API tests pass. A live Gemini request requires a configured API key. Fields on live Workday pages may need adjustments for individual company sites.
