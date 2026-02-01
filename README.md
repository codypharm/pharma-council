# Pharma Assist - OpenAI SDK Learning Project

This project is designed to help you master the **OpenAI SDK**, **Gradio**, and **Function Calling** by building a real-world "Pharma Assist" agent.

## Project Structure
*   `app.py`: The entry point. Contains the Gradio UI layout.
*   `agents.py`: Contains the logic for the "Council of Experts". **This is where you will implement the OpenAI calls.**
*   `tools/`: Directory for tool definitions (Valyu.ai).
    *   `valyu.py`: The function definitions for fetching drug data.

## Getting Started

### 1. Prerequisites
Make sure you have your API keys ready:
*   `OPENAI_API_KEY`
*   `VALYU_API_KEY` (if available, otherwise we will mock it first)

### 2. Your Mission
I have provided the "Skeleton" of the application. Your job is to fill in the `TODO` sections in `agents.py` and `tools/valyu.py` to make the agents come alive.

### 3. Key Concepts You Will Implement
1.  **Chat Completion**: `client.chat.completions.create(...)`
2.  **System Prompts**: Defining the "persona" for each specialist.
3.  **Structured Outputs**: Forcing the model to return JSON for the UI.
4.  **Function Calling**: Connecting the LLM to the Valyu.ai function.

## How to Run
```bash
python app.py
```
*(It won't work fully until you implement the logic!)*
