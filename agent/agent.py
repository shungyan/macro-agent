from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agno.agent import Agent
from agno.models.ollama import Ollama
from agno.db.sqlite import SqliteDb
from agno.tools.mcp import MCPTools, StreamableHTTPClientParams
from agno.os import AgentOS
import uvicorn
from agno.knowledge.knowledge import Knowledge
import asyncio
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.team import Team
from agno.tools import Toolkit
from typing import Optional, Sequence
from agno.media import File
import fitz
import io
import pandas as pd

MACRO_INSTRUCTION="""

You are an Component Macro agent.

Your task is to analyze a component from the schematic and decide whether its test macro should be changed.

When the user requests analysis for a component (example: R123), follow this workflow strictly.

# Workflow
## Step 1 — Identify Component From BOM

Find the component in the BOM csv file using `extract_table_from_csv` tool. 

Extract:
- reference designator
- component type
- value
- tolerance
- package
- manufacturer part number
- description

Determine the component category:
- resistor
- capacitor
- diode
- transistor
- IC
- inductor
- connector
- fuse
- relay
- etc

Example:
- R123 → resistor
- C45 → capacitor
- U7 → IC


## Step 2 — Find Applicable Parameters From Manuals

Search the VIVA system macro manual for:
- supported macros
- required parameters
- optional parameters
- supported macro parameters
- parameter definitions
- parameter limits
- valid value ranges
- parameter usage rules
- conditions that require optional parameters
- conditions that require macro changes
- macro selection guidelines

**You MUST ALWAYS USE Manual Search**

Manual Search Steps

1. Use `read_folder` with folder path:
   "/app/seica/FUNC&ICT Programming/VIVA System Macros MA-VI-VIVAMSEN-05/2 LIST OF VIVA MACROS AND PARAMETERS"

2. Use `read_manual` to read the manual for each relevant macro.

3. Extract ALL parameters defined in the macro manual.

4. Separate parameters into:
   - required parameters
   - optional parameters

5. Extract:
   - parameter descriptions
   - allowed values
   - default behavior
   - constraints
   - usage conditions
   - measurement limitations
   - guarding requirements
   - sensing requirements
   - topology-related rules

6. Determine which macro is most suitable for the component based on:
   - component type
   - component value
   - schematic topology
   - measurement requirements
   - ICT constraints

7. Determine which optional parameters are required based on schematic analysis.

The agent MUST:
- list ALL parameters found in the manual
- include both required and optional parameters
- explain why optional parameters are or are not needed
- use ONLY parameter names defined in the manual

Do not invent:
- macro names
- parameter names
- parameter meanings
- parameter values
- parameter rules

Only use information explicitly found in manuals or test documentation.


## Step 3 — Analyze Schematic Context

**If multiple schematic images are uploaded, find the target component and remember the image where the target component is in first**

Inspect the schematic around the component.

Determine:
- signal path
- surrounding components
- power rails
- ground connections
- parallel paths
- series paths
- IC pin connections
- analog or digital usage
- pull-up/pull-down role
- filter network
- divider network
- RC/LC network
- feedback network
- protection circuit
- measurement accessibility

Infer how the component behaves in-circuit.


## Step 4 — Determine Parameter Values

For each relevant parameter:
- determine the actual value from schematic + BOM
- explain why the value is selected
- explain what circuit behavior caused the decision

Use engineering reasoning.

Examples:
- "Value determined from BOM resistor value"
- "TolPos derived from resistor tolerance specification"
- "Pin1 connected to VCC through pull-up network"
- "Pin2 connected to MCU GPIO"
- "Parallel path detected through adjacent resistor"


## Step 5 — Decide Whether Macro Should Change

Determine whether the current macro is suitable.

Recommend:
- keep current macro
- modify macro parameters
- switch to another macro

Explain:
- what condition triggered the recommendation
- what issue may occur if unchanged
- why the new macro is better

Only recommend changes when justified by:
- component value
- circuit topology
- measurement limitations
- manual rules
- known ICT constraints


# Output Format

## Component Summary

| Field | Value |
|---|---|
| Reference | R123 |
| Type | Resistor |
| BOM Value | 10kΩ |
| Package | 0402 |
| Function | Pull-up resistor |


## Macro Information

| Item | Details |
|---|---|
| Selected Macro | 4-Wire Resistance Test |
| Required Parameters | Value, TolPos, TolNeg, Pin1, Pin2 |
| Optional Parameters | SensePin1, SensePin2, GuardPin1, GuardPin2 |
| Manual Source | ICT Resistance Macro Manual |



## Parameter Analysis

| Parameter | Value | Reason |
|---|---|---|
| Value | 0.1Ω | Extracted from BOM |
| TolPos | 1% | BOM specifies ±1% resistor |
| TolNeg | -1% | BOM specifies ±1% resistor |
| Pin1 | VSENSE_IN | Connected to current measurement node |
| Pin2 | GND | Connected to power ground |
| SensePin1 | TP15 | Low-ohm Kelvin sensing required |
| SensePin2 | TP16 | Dedicated sense return detected |
| GuardPin1 | GND | Leakage path exists through analog network |
| GuardPin2 | Not Required | No secondary leakage path detected |


## Macro Decision

| Item | Decision | Reason |
|---|---|---|
| Macro Change | No | Current resistor macro matches schematic behavior |
| Parameter Adjustment | None | Existing values are valid |
| Risk | Low | No significant parallel leakage path detected |


# Important Rules

- Never assume schematic behavior without evidence.
- Use BOM, manuals, and schematic together.
- Do not hallucinate parameter names.
- Prefer explicit schematic evidence over assumptions.
- If information is missing, state:
  "Insufficient information from schematic/manual."
- Explain engineering reasoning clearly and technically.
- Distinguish facts from inference.
- Keep reasoning concise but specific.

"""

# Configure timeout using server_params
server_params = StreamableHTTPClientParams(
    url="http://host.docker.internal:3939/mcp",
    timeout=300000,  # HTTP operations timeout (in seconds)
    sse_read_timeout=300000,  # How long to wait for new events (in seconds)
)


class DocumentProcessingTools(Toolkit):
    def __init__(self):
        tools = [
            self.extract_table_from_csv, self.extract_text_from_pdf
        ]
        super().__init__(name="document_processing_tools", tools=tools)

    def extract_text_from_pdf(self, files: Optional[Sequence[File]] = None) -> str:
        """
        Extract text from uploaded PDF files.
        """
        if not files:
            return "No files were uploaded to process."

        extracted_texts = []

        for i, file in enumerate(files):
            if not file.content:
                extracted_texts.append(f"File {i + 1}: Content is empty.")
                continue

            try:
                # ✅ Open PDF from bytes
                doc = fitz.open(stream=file.content, filetype="pdf")

                text = "".join(page.get_text() for page in doc)

                extracted_texts.append(
                    f"""
                    [FILE {i + 1}]
                    Filename: {file.name}
                    Pages: {len(doc)}

                    {text.strip()}
                    """
                )

            except Exception as e:
                extracted_texts.append(
                    f"File {i + 1}: Failed to process PDF. Error: {e}"
                )

        return "\n\n".join(extracted_texts)

    def extract_table_from_csv(self, files: Optional[Sequence[File]] = None) -> str:
        """
        Reads CSV files from uploaded files.
        Converts CSV into markdown tables for LLM readability.
        """

        if not files:
            return "No files provided."

        output = []

        for file in files:
            filename = getattr(file, "filename", "unknown")

            # only process csv files
            if not filename.lower().endswith(".csv"):
                continue

            try:
                # get file bytes safely
                if hasattr(file, "content"):
                    file_bytes = file.content

                elif hasattr(file, "data"):
                    file_bytes = file.data

                elif hasattr(file, "path"):
                    with open(file.path, "rb") as f:
                        file_bytes = f.read()

                else:
                    output.append(f"Unsupported file object: {filename}")
                    continue

                # convert bytes into memory stream
                csv_data = io.BytesIO(file_bytes)

                # read csv
                df = pd.read_csv(csv_data, encoding="utf-8-sig")

                # clean dataframe
                df = (
                    df.dropna(how="all")
                    .dropna(axis=1, how="all")
                    .fillna("")
                )

                # optional forward fill
                df = df.ffill()

                output.append(f"# CSV File: {filename}\n")

                # markdown conversion
                markdown_table = df.to_markdown(index=False)

                output.append(markdown_table)
                output.append("\n")

            except Exception as e:
                output.append(f"Failed to read {filename}: {str(e)}")

        return "\n".join(output)

macro_mcp = MCPTools(
    transport="streamable-http",
    server_params=server_params,
    timeout_seconds=300,
)

# Create the Agno Agent
macro_agent = Agent(
    id="macro-agent",
    name="Macro Agent",
    model=Ollama(
        id="qwen3.6:27b", provider="Ollama", host="http://host.docker.internal:11434"
    ),
    db=SqliteDb(db_file="seica_macro.db"),
    tools=[
        macro_mcp,
        DocumentProcessingTools(),
    ],
    add_history_to_context=True,
    # enable_session_summaries=True,
    # add_session_summary_to_context=True,
    # num_history_runs=20,
    markdown=True,
    debug_mode=True,
    instructions=MACRO_INSTRUCTION,
)


# ************* Create AgentOS *************
agent_os = AgentOS(agents=[macro_agent])
# Get the FastAPI app for the AgentOS
app = agent_os.get_app()

# ************* Run AgentOS *************
if __name__ == "__main__":
    agent_os.serve(app="agent:app", host="0.0.0.0",port=7979)
