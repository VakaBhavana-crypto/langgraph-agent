import io
import os
import sys
import traceback
import uuid
from typing import Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# 1. LLM INITIALIZATION
# ==========================================
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise EnvironmentError(
        "GOOGLE_API_KEY environment variable is not set. "
        "Set it in your Render service's Environment settings."
    )

llm_flash = ChatGoogleGenerativeAI(
    model=os.environ.get("GOOGLE_MODEL", "gemini-1.5-flash"),
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
)
llm = llm_flash


# ==========================================
# 2. TOOLS
# ==========================================
@tool
def run_python_code(code: str) -> str:
    """Execute python code and return the standard output or error trace."""
    if not isinstance(code, str):
        code = str(code)
    clean_code = code.replace("```python", "").replace("```", "").strip()

    old_stdout = sys.stdout
    new_stdout = io.StringIO()
    sys.stdout = new_stdout

    try:
        local_scope = {}
        exec(clean_code, {}, local_scope)
        result = new_stdout.getvalue()
    except Exception:
        result = f"Execution Error:\n{traceback.format_exc()}"
    finally:
        sys.stdout = old_stdout

    return result.strip() if result.strip() else "Success (no terminal output)"


@tool
def generate_test_cases(task_description: str) -> str:
    """Generate specific test scenarios for a given coding task."""
    prompt = (
        f"You are a Senior QA Engineer. Generate 3 to 5 highly specific test scenarios "
        f"for the following coding task: '{task_description}'.\n"
        f"Include standard cases and edge cases. Return them as a numbered list."
    )
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def _extract_text(content) -> str:
    """Safely parse Gemini's content format (str or list-of-dict)."""
    if isinstance(content, list):
        return content[0].get("text", "") if isinstance(content[0], dict) else str(content[0])
    return str(content)


# ==========================================
# 3. TASK LOGIC (replaces the developer/tester graph nodes)
# ==========================================
def run_developer(task: str) -> str:
    dev_prompt = (
        f"Write a clean Python script to solve this: {task}. "
        f"Only return the code, no explanation or markdown formatting."
    )
    response = llm_flash.invoke(dev_prompt)
    return _extract_text(response.content)


def run_tester(task: str, code: str) -> str:
    test_cases = generate_test_cases.invoke(task)
    cases_str = _extract_text(test_cases)
    execution_result = run_python_code.invoke({"code": code})
    return (
        f"### EXECUTION OUTPUT:\n{execution_result}\n\n"
        f"### TEST SCENARIOS EVALUATED:\n{cases_str}"
    )


# ==========================================
# 4. IN-MEMORY TASK STORE
# ==========================================
# NOTE: this resets whenever the service restarts/redeploys. Swap for a real
# database (Postgres, Redis, etc.) if you need results to survive restarts
# or to scale beyond a single instance.
TASKS: Dict[str, dict] = {}


# ==========================================
# 5. FASTAPI APP
# ==========================================
app = FastAPI(title="Developer-Tester-Manager Crew API")


class RunTaskRequest(BaseModel):
    task: str


class RunTaskResponse(BaseModel):
    task_id: str
    code: str
    report: str


class DecisionRequest(BaseModel):
    task_id: str
    command: str  # "store" or "another"


class DecisionResponse(BaseModel):
    task_id: str
    status: str
    message: str


@app.post("/run-task", response_model=RunTaskResponse)
def run_task(req: RunTaskRequest):
    """Runs the developer -> tester pipeline for a coding task and returns the report."""
    if not req.task.strip():
        raise HTTPException(status_code=400, detail="task must not be empty")

    code = run_developer(req.task)
    report = run_tester(req.task, code)

    task_id = str(uuid.uuid4())
    TASKS[task_id] = {
        "task": req.task,
        "code": code,
        "report": report,
        "status": "pending_decision",
    }

    return RunTaskResponse(task_id=task_id, code=code, report=report)


@app.post("/decision", response_model=DecisionResponse)
def decision(req: DecisionRequest):
    """Applies the manager's decision ('store' or 'another') to a previously run task."""
    task = TASKS.get(req.task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task_id not found")

    command = req.command.lower().strip()
    if command == "store":
        task["status"] = "archived"
        return DecisionResponse(
            task_id=req.task_id,
            status="archived",
            message="Task stored successfully.",
        )
    elif command == "another":
        task["status"] = "discarded"
        return DecisionResponse(
            task_id=req.task_id,
            status="discarded",
            message="Ready for another task. POST to /run-task to continue.",
        )
    else:
        raise HTTPException(status_code=400, detail="command must be 'store' or 'another'")


@app.get("/tasks/{task_id}")
def get_task(task_id: str):
    task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task_id not found")
    return task


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
