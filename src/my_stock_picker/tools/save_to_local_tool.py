from pathlib import Path

from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type


class SaveToLocalToolInput(BaseModel):
    """Input schema for SaveToLocalTool."""
    content: str = Field(..., description="The string content to save to the file.")
    filepath: str = Field(..., description="Path to the output file (e.g. 'output.txt' or 'data/results.txt').")


class SaveToLocalTool(BaseTool):
    name: str = "Save to local file"
    description: str = (
        "Saves the given string content to a local file at the specified path. "
        "Useful for persisting agent output, reports, or any text to disk."
    )
    args_schema: Type[BaseModel] = SaveToLocalToolInput

    def _run(self, content: str, filepath: str) -> str:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Saved {len(content)} characters to {path.absolute()}"
