## AI Stock Picker

An **AI stock-picking research assistant** built with [CrewAI](https://docs.crewai.com).  
This project runs a small team of specialized AI agents that:

- **Find trending companies** in a given sector from recent news.
- **Research each company** in depth (market position, outlook, investment potential).
- **Pick the best company** for investment.
- **Save concise decisions and detailed reports** to local files for later review.

The default configuration looks at the **Technology** sector, but you can easily change that.

---

## How It Works

From `src/my_stock_picker/crew.py` and `config/*.yaml`, the crew is made of:

- **Trending company finder** (`trending_company_finder`):
  - Uses `SerperDevTool` (web search) to find 2–3 **new** companies trending in the news for the selected sector.
  - Outputs a structured list of companies (name + ticker) to `out/trending_companies.json`.
- **Financial researcher** (`financial_researcher`):
  - Takes the trending companies and does **deep fundamental research** on each.
  - Produces a detailed report (market position, future outlook, investment potential) to `output/research_report.json`.
- **Stock picker** (`stock_picker`):
  - Analyzes the research and chooses the **single best company** for investment.
  - Uses a custom `SaveToLocalTool` to:
    - Save a one-line decision + rationale to `output/verdict.md`.
    - Save a longer explanation (why chosen vs not chosen) to `output/descision.md`.
- **Manager** (`manager`):
  - Runs the crew in **hierarchical mode**, delegating tasks to the three agents.

The crew also uses **CrewAI memory** (`ShortTermMemory`, `LongTermMemory`, `EntityMemory`) so it can:

- Remember which companies it has already seen (avoid repeats).
- Reuse past research stored in `./memory/`.

---

## Project Structure

```text
my_stock_picker/
├── README.md
├── pyproject.toml                  # Project metadata & dependencies
├── .env                            # Your API keys (NOT committed)
├── src/
│   └── my_stock_picker/
│       ├── main.py                 # Entry point: runs the crew with inputs
│       ├── crew.py                 # Crew definition (agents, tasks, memory, manager)
│       ├── config/
│       │   ├── agents.yaml         # Agent roles, goals, models (gpt‑4.1‑mini, etc.)
│       │   └── tasks.yaml          # Task descriptions & output files
│       ├── tools/
│       │   └── save_to_local_tool.py  # Custom tool to save text to local files
│       └── storage/                # (Optional) AWS/other storage backends
├── out/
│   └── trending_companies.json     # Example output of trending companies
└── output/
    ├── research_report.json        # Detailed research report
    ├── verdict.md                  # One-line decision & rationale
    └── descision.md                # Detailed explanation of the final pick
```

---

## Prerequisites

- **Python**: 3.10–3.13 (`pyproject.toml` requires `>=3.10,<3.14`).
- **API keys**:
  - `OPENAI_API_KEY` for the LLMs (`gpt-4.1` and `gpt-4.1-mini`).
  - `SERPER_API_KEY` for `SerperDevTool` web search.
- **Package manager**:
  - `uv` (recommended) or plain `pip`.

---

## Setup

From the `my_stock_picker/` directory:

```bash
# (Optional) Install uv if you don't have it
pip install uv

# Create and activate a virtual environment
uv venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

# Install the project in editable mode
uv pip install -e .
```

Or with plain `pip`:

```bash
python -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate
pip install -e .
```

### Environment variables

Create a `.env` file in `my_stock_picker/` (same folder as `pyproject.toml`) and add:

```bash
OPENAI_API_KEY=sk-your-openai-key
SERPER_API_KEY=your-serper-api-key
```

Do **not** commit this file to GitHub.

---

## Running the Crew

With the virtual environment activated, from `my_stock_picker/`:

```bash
# Option 1: use the script entry point
run_crew
# or
my_stock_picker

# Option 2: run the module directly
python -m my_stock_picker.main
```

By default, `src/my_stock_picker/main.py` runs the crew with:

- `sector = "Technology"`
- `current_date = datetime.now()`

You’ll see logs in the terminal and, when it finishes, the final decision printed as:

```text
=== FINAL DESCISION ===
<LLM text with chosen company and rationale>
```

At the same time, files will be written to:

- `out/trending_companies.json`
- `output/research_report.json`
- `output/verdict.md`
- `output/descision.md`

---

## Customizing

- **Change sector**: edit `sector` in `src/my_stock_picker/main.py`:

```python
inputs = {
    "sector": "Financials",  # e.g. change to Energy, Healthcare, etc.
    "current_date": str(datetime.now()),
}
```

- **Agent behavior & models**: edit `src/my_stock_picker/config/agents.yaml`:
  - Change roles, goals, or switch to a different model (e.g. `gpt-4.1` vs `gpt-4.1-mini`).
- **Tasks & outputs**: edit `src/my_stock_picker/config/tasks.yaml`:
  - Adjust descriptions, how many companies to find, and where outputs are saved.
- **Storage / memory**:
  - `crew.py` configures `ShortTermMemory`, `LongTermMemory`, and `EntityMemory` using local `./memory/` storage.
  - `src/my_stock_picker/storage/` and `aws_storage.md` show where you could plug in AWS-based storage if desired.

---

## What Gets Saved Where

- `out/trending_companies.json` — Structured list of trending companies (name + ticker).
- `output/research_report.json` — Detailed research per company.
- `output/verdict.md` — Short decision line + rationale (human-readable).
- `output/descision.md` — Longer explanation of why the winner was chosen and why others were rejected.

These are safe to commit if you want example outputs, but they are primarily **generated artifacts**.

---

## Troubleshooting

- **No results / errors from SerperDevTool**:
  - Make sure `SERPER_API_KEY` is set and valid.
- **LLM auth errors**:
  - Confirm `OPENAI_API_KEY` is set and your account has access to `gpt-4.1` / `gpt-4.1-mini`.
- **Import errors**:
  - Ensure your virtual environment is activated and `pip install -e .` (or `uv pip install -e .`) completed successfully.
- **Old or repeated companies**:
  - The crew tries to avoid repeats via memory; to start fresh, you can delete or clear the `./memory/` directory.

---

## References

- [CrewAI documentation](https://docs.crewai.com)
- [Serper.dev search API](https://serper.dev/)

# MyStockPicker Crew

Welcome to the MyStockPicker Crew project, powered by [crewAI](https://crewai.com). This template is designed to help you set up a multi-agent AI system with ease, leveraging the powerful and flexible framework provided by crewAI. Our goal is to enable your agents to collaborate effectively on complex tasks, maximizing their collective intelligence and capabilities.

## Installation

Ensure you have Python >=3.10 <3.14 installed on your system. This project uses [UV](https://docs.astral.sh/uv/) for dependency management and package handling, offering a seamless setup and execution experience.

First, if you haven't already, install uv:

```bash
pip install uv
```

Next, navigate to your project directory and install the dependencies:

(Optional) Lock the dependencies and install them by using the CLI command:
```bash
crewai install
```
### Customizing

**Add your `OPENAI_API_KEY` into the `.env` file**

- Modify `src/my_stock_picker/config/agents.yaml` to define your agents
- Modify `src/my_stock_picker/config/tasks.yaml` to define your tasks
- Modify `src/my_stock_picker/crew.py` to add your own logic, tools and specific args
- Modify `src/my_stock_picker/main.py` to add custom inputs for your agents and tasks

## Running the Project

To kickstart your crew of AI agents and begin task execution, run this from the root folder of your project:

```bash
$ crewai run
```

This command initializes the my_stock_picker Crew, assembling the agents and assigning them tasks as defined in your configuration.

This example, unmodified, will run the create a `report.md` file with the output of a research on LLMs in the root folder.

## Understanding Your Crew

The my_stock_picker Crew is composed of multiple AI agents, each with unique roles, goals, and tools. These agents collaborate on a series of tasks, defined in `config/tasks.yaml`, leveraging their collective skills to achieve complex objectives. The `config/agents.yaml` file outlines the capabilities and configurations of each agent in your crew.

## Support

For support, questions, or feedback regarding the MyStockPicker Crew or crewAI.
- Visit our [documentation](https://docs.crewai.com)
- Reach out to us through our [GitHub repository](https://github.com/joaomdmoura/crewai)
- [Join our Discord](https://discord.com/invite/X4JWnZnxPb)
- [Chat with our docs](https://chatg.pt/DWjSBZn)

Let's create wonders together with the power and simplicity of crewAI.
