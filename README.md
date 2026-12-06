# NexCode AI

### Autonomous AI Software Engineering & Code Reliability Platform

NexCode AI is an AI-powered software engineering platform designed to help developers analyze codebases, identify bugs and security issues, validate code changes, and improve software reliability.

The project focuses on combining intelligent code analysis, automated validation, execution isolation, and software quality engineering into one platform.

> **Project status:** Active development
> **Current focus:** Code analysis, validation orchestration, execution safety, and automated testing.

---

## Core Objectives

- Analyze software repositories and understand project structure.
- Detect potential bugs and security vulnerabilities.
- Validate code changes through automated test execution.
- Support controlled execution in disposable validation workspaces.
- Improve software reliability through structured validation and reporting.
- Build a modular foundation for AI-assisted software engineering.

## Architecture

The project is organized into independent modules:

| Module          | Responsibility                                             |
| --------------- | ---------------------------------------------------------- |
| `agents/`       | Agent-based engineering workflows                          |
| `analyzers/`    | Code analysis components                                   |
| `backend/`      | Backend application components                             |
| `evaluation/`   | Evaluation and quality measurement                         |
| `github/`       | GitHub-related integration components                      |
| `intelligence/` | Bug detection, security analysis, and intelligence engines |
| `repair/`       | Code repair components                                     |
| `sandbox/`      | Execution isolation components                             |
| `testing/`      | Testing and validation support                             |

Additional validation and execution components:

- `intelligence/bug_engine/` — bug detection.
- `intelligence/security_engine/` — security analysis.
- `intelligence/execution_engine/` — controlled test execution.
- `intelligence/validation_engine/` — validation orchestration.

## Current Capabilities

### 1. Bug Detection

Identifies potential code defects through the bug analysis engine.

### 2. Security Analysis

Provides security-focused code analysis through a dedicated detection engine.

### 3. Automated Validation

Runs baseline and patched-code validation workflows and evaluates test outcomes.

### 4. Controlled Execution

Uses disposable validation workspaces and pinned workspace descriptors to reduce workspace substitution and mutation risks.

### 5. Execution Safety

Includes process management, timeout handling, output capture, and execution-state checks.

### 6. macOS Seatbelt Integration

The current macOS validation path includes an additional Seatbelt sandbox profile.

Current tested restrictions:

- Default-deny policy.
- Writes permitted inside the disposable validation workspace.
- Explicit write denial for the workspace's `.git` entry.
- No network permissions granted by the current profile.
- `/dev/null` write permission for compatibility with test execution.

**Important security limitations:**

- The current profile allows unrestricted file reads.
- Apple's `sandbox-exec` is deprecated.
- This integration is defense in depth, not a complete security or confidentiality boundary.
- Not every execution path is guaranteed to use this sandbox.
- The implementation must not be considered production-grade isolation.

## Technology Stack

The project uses Python and a modular software engineering architecture.

| Technology     | Purpose                                    |
| -------------- | ------------------------------------------ |
| Python         | Core implementation                        |
| Pytest         | Automated testing                          |
| macOS Seatbelt | Additional execution restrictions on macOS |
| Git            | Version control                            |
| GitHub         | Repository hosting and collaboration       |

## Project Structure

```text
NexCode-AI/
│
├── agents/
├── analyzers/
├── backend/
├── evaluation/
├── github/
├── intelligence/
│   ├── bug_engine/
│   ├── execution_engine/
│   ├── security_engine/
│   └── validation_engine/
│
├── repair/
├── sandbox/
├── testing/
├── tests/
│   └── unit/
│
├── .env.example
├── .gitignore
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.13 or compatible Python environment
- Git
- VS Code or another Python IDE
- macOS for the currently tested Seatbelt integration

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/NexCode-AI.git
cd NexCode-AI
```

### Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install project dependencies according to the project's `pyproject.toml` configuration.

## Running Tests

Run the complete test suite:

```bash
python -m pytest tests -q
```

Run unit tests:

```bash
python -m pytest tests/unit -q
```

## Current Test Results

Latest confirmed full-suite result:

| Metric         |       Result |
| -------------- | -----------: |
| Passed         |          554 |
| Skipped        |            2 |
| Failed         |            0 |
| Execution time | 9.37 seconds |

These results reflect the test suite at the time of the recorded run.

## Development Roadmap

The project is under active development. Planned engineering directions include:

- Advanced repository understanding.
- More intelligent bug and vulnerability detection.
- AI-assisted code repair.
- Multi-agent software engineering workflows.
- Expanded automated test generation and validation.
- Stronger cross-platform execution isolation.
- Improved code reliability evaluation.
- Deployment-ready application architecture.

## Security Notice

NexCode AI is a development project. Its current sandbox implementation has known limitations and should not be used as the sole security boundary for untrusted code.

Do not execute untrusted repositories on a production machine using this implementation without additional isolation and security controls.

## Author

**Prathvi Naik**

BCA Graduate | Python Developer | Aspiring AI/ML Engineer

- GitHub: [PrathviNaik23](https://github.com/PrathviNaik23)
- LinkedIn: [Prathvi Naik](https://www.linkedin.com/in/prathvi-naik-96737/)

---

<p align="center">
  <strong>NexCode AI</strong><br>
  Building more reliable software with intelligent engineering.
</p>
