# Resume Parser Using OpenRouter

A small educational Streamlit application that extracts structured candidate data from TXT and PDF resumes. It demonstrates direct LLM API usage, JSON Schema, Pydantic 2 validation, Structured Outputs, and function calling without an agent framework.

## Project structure

```text
resume-parser/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── sample_resumes/
│   ├── experienced_resume.txt
│   └── fresher_resume.txt
└── parsed_resumes/
    └── .gitkeep
```

## Setup

Python 3.11 or newer is required. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## OpenRouter API key and environment

Create an account at [OpenRouter](https://openrouter.ai/), open the **Keys** page, and create an API key. Treat the key as a secret and never commit it.

Copy the example environment file:

```bash
cp .env.example .env
```

On Windows, copy `.env.example` manually and rename the copy to `.env`. Then replace the placeholder value:

```env
OPENROUTER_API_KEY=your-real-key
OPENROUTER_MODEL=openrouter/free
APP_URL=http://localhost:8501
```

`OPENROUTER_MODEL` is configurable. The default `openrouter/free` value lets OpenRouter select an available free model that supports the requested parameters.

The free router's available endpoints change over time. If OpenRouter reports
that no endpoint can handle the requested parameters, select a specific model
whose supported parameters include `structured_outputs`, `tools`, and
`tool_choice`. For example, this free model supported both modes when the
project was last tested:

```env
OPENROUTER_MODEL=nvidia/nemotron-3-super-120b-a12b:free
```

Model availability and capabilities can still change, so check the OpenRouter
models page if that model becomes unavailable.

## Run the application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in a browser.

## Try the sample resumes

1. Upload `sample_resumes/experienced_resume.txt`.
2. Select **Structured Output** and click **Parse Resume**.
3. Upload it again, select **Function Calling**, and parse it. A validated JSON file will appear under `parsed_resumes/`.
4. Repeat both modes with `sample_resumes/fresher_resume.txt`. Its short internship may produce approximately `0.25` years of professional experience or `null`; its education dates should not be counted as work experience.

An example response is:

```json
{
  "name": "Candidate Name",
  "skills": ["Python", "Azure", "Docker"],
  "total_experience_years": 4.5,
  "experience": [
    {
      "company": "Example Technologies",
      "job_title": "Software Engineer",
      "start_date": "January 2022",
      "end_date": null,
      "description": "Developed APIs and cloud applications."
    }
  ]
}
```

## How the two modes work

### Structured Outputs

The application sends a JSON Schema with the LLM request. The model returns candidate information matching that structure. The application decodes the JSON and Pydantic validates the result before displaying it.

### Function Calling

The application describes a local `save_parsed_resume` function to the LLM. The LLM returns the function name and structured arguments. The Python application checks that exactly the expected function was requested, validates its arguments with Pydantic, generates a safe UUID filename, and executes the function locally.

The request forces `save_parsed_resume` with `tool_choice`, and the application rejects responses containing zero, multiple, or differently named tool calls. It intentionally omits the optional `parallel_tool_calls` parameter because free OpenRouter endpoints may support tools without advertising that parameter; combining it with strict provider-parameter routing can otherwise leave no eligible endpoint.

**The LLM does not execute the Python function itself.**

The key difference is that Structured Outputs returns schema-constrained JSON for the application to display, while Function Calling asks the application to perform a named local action with schema-constrained arguments. Both modes use the same JSON Schema and Pydantic model.

## Known limitations

- Image-only scanned PDFs are not supported.
- LLM output may be structurally valid but still contain extraction mistakes.
- Free OpenRouter models can change depending on availability.
- Different models may calculate total experience differently.
- Local JSON storage is for assignment demonstration only.
- Uploaded resumes may contain personal information and should be handled carefully.
- PDF layout and multi-column text extraction depend on `pypdf` and may be imperfect.
