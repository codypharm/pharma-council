import gradio as gr
import asyncio
import json
from typing import List, Tuple

# ── Imports ────────────────────────────────────────────────────────────────────────────
from agents import Runner
from pharma_agents import triage_agent , heavy_agent

from schemas import Drug, PatientProfile, PrescriptionInput, FinalVerdict

# ── Formatting functions ───────────────────────────────────────────────────────────────

def format_verdict(v: FinalVerdict) -> str:
    icons = {
        "GREEN":  "✅ SAFE TO DISPENSE",
        "YELLOW": "⚠️ CAUTION",
        "RED":    "🚫 DO NOT DISPENSE"
    }
    colors = {"GREEN": "green", "YELLOW": "#d97706", "RED": "crimson"}

    icon  = icons.get(v.status, "❓")
    color = colors.get(v.status, "gray")

    lines = [
        f"# {icon}",
        f"**Status:** <span style='color:{color}; font-weight:bold;'>{v.status}</span>\n",
        f"**Summary**  \n{v.summary.strip() if hasattr(v, 'summary') else '—'}"
    ]

    if hasattr(v, 'required_actions') and v.required_actions:
        lines.append("\n**Required Actions**")
        lines.extend(f"- {action.strip()}" for action in v.required_actions)

    return "\n".join(lines)


def format_key_findings(v: FinalVerdict) -> str:
    """Format key findings as markdown (adjust keys according to your FinalVerdict schema)"""
    lines = ["# Key Findings"]

    # Example – adjust field names to match your FinalVerdict model
    findings_map = {
        "Interactions": getattr(v, "interactions", "—"),
        "Allergies":    getattr(v, "allergies", "—"),
        "Dosage":       getattr(v, "dosage", "—"),
        "Contraindications": getattr(v, "contraindications", "—"),
    }

    for category, text in findings_map.items():
        if text and text != "—":
            lines.append(f"### {category}")
            lines.append(text.strip() if isinstance(text, str) else str(text))

    if len(lines) == 1:
        lines.append("No detailed findings returned.")

    return "\n".join(lines)


def format_complete_output(verdict: FinalVerdict) -> Tuple[str, str, str]:
    verdict_md  = format_verdict(verdict)
    findings_md = format_key_findings(verdict)

    raw_json = json.dumps(
        verdict.model_dump() if hasattr(verdict, "model_dump") else vars(verdict),
        indent=2
    )

    return verdict_md, findings_md, raw_json


# ── Utility ────────────────────────────────────────────────────────────────────────────

def safe_json(obj) -> str:
    if hasattr(obj, "model_dump_json"):
        return obj.model_dump_json(indent=2)
    if hasattr(obj, "dict"):
        return json.dumps(obj.dict(), indent=2)
    return json.dumps(obj, indent=2, default=str)


# ── Core analysis logic ────────────────────────────────────────────────────────────────

async def analyse_prescription(
    patient: PatientProfile,
    drugs: List[Drug]
) -> Tuple[str, str, str]:
    # Prepare input for HeavyAgent (JSON strings)
    patient_json = safe_json(patient)
    drugs_json   = safe_json(drugs)

    input_str = f"""
    Patient profile (JSON): {patient_json}
    Prescription drugs (JSON): {drugs_json}
    """

    print("Starting HeavyAgent safety review...")
    try:
        result = await Runner.run(heavy_agent, input_str, max_turns=12)
        print(f"HeavyAgent completed after {getattr(result, 'turns', '?')} turns")

        verdict: FinalVerdict = result.final_output
        return format_complete_output(verdict)

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        err = f"**Analysis failed**\n\n{str(e)}\n\n```python\n{tb[-800:]}```"
        return err, err, err


# ── Input parsing & main handler ──────────────────────────────────────────────────────

async def run_analysis(
    age: float | int | None,
    weight: float | None,
    allergies_raw: str,
    conditions_raw: str,
    drugs_raw: str
) -> Tuple[str, str, str]:
    try:
        age    = int(age)    if age is not None else 40
        weight = float(weight) if weight is not None else 70.0

        allergies  = [a.strip() for a in allergies_raw.split(",")  if a.strip()]
        conditions = [c.strip() for c in conditions_raw.split(",") if c.strip()]

        drug_lines = [line.strip() for line in drugs_raw.split("\n") if line.strip()]
        drugs_raw_list = drug_lines  # keep raw lines for triage if needed

        drugs = []
        for line in drug_lines:
            parts = line.split(maxsplit=2)
            if len(parts) < 2: continue
            drugs.append(Drug(
                name=parts[0].strip(),
                dosage=parts[1].strip(),
                frequency=parts[2].strip() if len(parts) > 2 else "—"
            ))

        if not drugs:
            err = "**Error**: Please enter at least one medication."
            return err, err, err

        # ── Triage step: clean / normalize input ───────────────────────────────
        triage_input = f"""
        Patient age: {age}, weight: {weight} kg
        Allergies: {', '.join(allergies)}
        Conditions: {', '.join(conditions)}
        Prescription lines:
        {'\n'.join(drugs_raw_list)}
        """

        print("Running triage agent...")
        triage_result = await Runner.run(triage_agent, triage_input)
        structured: PrescriptionInput = triage_result.final_output

        # Use structured output from triage
        patient = structured.patient
        drugs   = structured.drugs

        # Now run the heavy safety review
        return await analyse_prescription(patient, drugs)

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        err_msg = f"**Processing error**\n\n{str(e)}\n\n```python\n{tb[-800:]}```"
        return err_msg, err_msg, err_msg


# ── Test cases (unchanged) ────────────────────────────────────────────────────────────

def load_test_case_1():
    return (
        42,
        68.0,
        "penicillin, shellfish",
        "hypertension, type 2 diabetes",
        "Amoxicillin 500mg\nMetformin 850mg\nRamipril 10mg"
    )

def load_test_case_2():
    return (
        78,
        59.5,
        "aspirin, codeine",
        "atrial fibrillation, CKD stage 3, history of GI bleed",
        "Apixaban 5mg 12-hourly\nParacetamol 1g QID prn\nIbuprofen 400mg TDS"
    )

def load_test_case_3():
    return (
        31,
        88.0,
        "",
        "epilepsy, depression",
        "Carbamazepine 400mg BD\nSertraline 100mg daily\nParacetamol 1g QID prn"
    )


def clear_form():
    return (
        48, "", "", "", "",
        "Waiting for prescription data...",
        "Waiting for prescription data...",
        "{}"
    )

# ── Gradio UI ──────────────────────────────────────────────────────────────────────────

with gr.Blocks() as demo:

    gr.Markdown("""
    # Prescription Safety Review

    Enter patient details and medications → triage + heavy safety agent.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Patient")
            age_in       = gr.Number(label="Age (years)", value=48, minimum=0, maximum=120)
            weight_in    = gr.Number(label="Weight (kg)", value=72.5, minimum=10, maximum=300)
            allergies_in = gr.Textbox(label="Allergies (comma separated)", lines=2,
                                      placeholder="penicillin, sulfa, latex")
            conditions_in = gr.Textbox(label="Medical conditions", lines=3,
                                       placeholder="type 2 diabetes, hypertension, CKD stage 3")

        with gr.Column(scale=1):
            gr.Markdown("### Medications")
            drugs_in = gr.Textbox(
                label="One medication per line (name dosage frequency)",
                lines=9,
                max_lines=14,
                placeholder="Amoxicillin 500mg 8-hourly\nWarfarin 5mg daily\n..."
            )

    with gr.Row():
        gr.Markdown("**Quick test cases:**")
        btn_test1 = gr.Button("Case 1 – Middle-aged, common drugs", size="sm")
        btn_test2 = gr.Button("Case 2 – Elderly + high risk", size="sm")
        btn_test3 = gr.Button("Case 3 – Young adult + psych drugs", size="sm")

    with gr.Row():
        btn_analyze = gr.Button("Run Safety Check", variant="primary", scale=2)
        btn_clear   = gr.Button("Clear All", variant="secondary")

    with gr.Tabs():
        with gr.TabItem("Final Verdict", elem_id="verdict-tab"):
            result_verdict = gr.Markdown(
                value="Waiting for input...",
                line_breaks=True,
                height=520
            )

        with gr.TabItem("Detailed Findings"):
            result_findings = gr.Markdown(
                value="Waiting for analysis...",
                line_breaks=True,
                height=520
            )

        with gr.TabItem("Raw JSON"):
            result_json = gr.Code(
                value="{}",
                language="json",
                lines=24,
                interactive=False
            )

    # ── Event handlers ────────────────────────────────────────────────────────────────

    btn_analyze.click(
        fn=run_analysis,
        inputs=[age_in, weight_in, allergies_in, conditions_in, drugs_in],
        outputs=[result_verdict, result_findings, result_json]
    )

    btn_test1.click(
        fn=load_test_case_1,
        outputs=[age_in, weight_in, allergies_in, conditions_in, drugs_in]
    )

    btn_test2.click(
        fn=load_test_case_2,
        outputs=[age_in, weight_in, allergies_in, conditions_in, drugs_in]
    )

    btn_test3.click(
        fn=load_test_case_3,
        outputs=[age_in, weight_in, allergies_in, conditions_in, drugs_in]
    )

    btn_clear.click(
        fn=clear_form,
        outputs=[age_in, weight_in, allergies_in, conditions_in, drugs_in,
                 result_verdict, result_findings, result_json]
    )

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]
        )
        # server_name="0.0.0.0", server_port=7865, debug=True
    )