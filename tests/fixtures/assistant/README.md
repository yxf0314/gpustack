# Assistant natural-language cases

`natural_language.yaml` records the user turns, exact request settings, and expected business outcomes. The evaluation runner passes each turn through the assistant SSE route and uses the returned message as history for the next turn. It checks the response cards, tool execution order, request budget, observed platform calls, and evidence with deterministic assertions.

Run the offline tests with `uv run pytest tests/routes/test_assistant.py tests/server/test_assistant_evals.py`. The route tests use scripted provider responses to verify protocol and runtime behavior.

To evaluate a live model, configure these variables for an isolated test account and run `uv run pytest tests/server/test_assistant_evals.py -k live`.

| Variable | Value |
| --- | --- |
| `GPUSTACK_ASSISTANT_EVAL_LIVE` | `1` |
| `GPUSTACK_ASSISTANT_EVAL_PROVIDER` | `openai` (default), `claude`, or `gemini` |
| `GPUSTACK_ASSISTANT_EVAL_MODEL` | Exact model ID |
| `GPUSTACK_ASSISTANT_EVAL_API_KEY` | Dedicated test API key |
| `GPUSTACK_ASSISTANT_EVAL_BASE_URL` | Optional model endpoint for OpenAI-compatible and Claude providers |

Live runs send synthetic chat and tool context to the selected model. GPUStack resource reads and compatibility checks run in process against fixtures. The fixture records and rejects requests outside its explicit list of assistant, evaluation, and read endpoints before route dispatch. Use pytest case IDs and the failed invariant names to compare runs with the same dataset and settings.

The benchmark clarification turn requires selectable goal and dataset questions before any confirmation card. Its patterns in `question_groups` match the visible question prompts and option labels, with at most three question groups and two to four options per group. This accepts both planner IDs and generic IDs. The follow-up still requires planning before proposing and checks the exact workload.
