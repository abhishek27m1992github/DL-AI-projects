# DL-AI-projects

A collection of diverse AI projects covering machine learning, deep learning, computer vision, NLP, and model deployment. Each project is organized with clear structure, documentation, and reproducible code.

## Projects

| Project | Description |
|---|---|
| [mnist](mnist/) | Handwritten digit classification on the MNIST dataset. |
| [Workday-autofill](Workday-autofill/) | Chrome extension that fills Workday job application forms from a saved profile, with resume reading (offline or with Gemini). |
| [multi_step_ai_topic_research](multi_step_ai_topic_research/) | Gemini research agent that searches current-month Hacker News discussions using multi-step tools, with a plain-LLM baseline and saved run logs. |

## Repository layout

```
DL-AI-projects/
├── README.md              This file
├── mnist/                 MNIST digit classification
├── Workday-autofill/      Chrome extension (Manifest V3)
├── multi_step_ai_topic_research/  Multi-step Hacker News research agent
└── scripts/
    └── update_readme_badges.py
```

## Tools

`scripts/update_readme_badges.py` adds a build-status badge to a project's README for every workflow in `.github/workflows` named like `<project>-ci.yml`. Run it from the repository root:

```
python scripts/update_readme_badges.py
```

## Getting started

```
git clone git@github.com:abhishek27m1992github/DL-AI-projects.git
cd DL-AI-projects
```

Each project folder has its own README with setup and usage steps.
