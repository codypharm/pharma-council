from agents import Agent, WebSearchTool, trace, Runner, gen_trace_id, function_tool
from agents.model_settings import ModelSettings
from tools.valyu import valyu_search
from schemas import PrescriptionInput, AgentReport, Finding, FinalVerdict

interaction_instruction = """
    You are a specialist in detecting possible drug-drug interactions.
    You will be given a list of drugs and your work will be to use the valyu_search tool to find
    information about the drugs and determine if there are any possible drug-drug interactions.
        
    CRITICAL CONSTRAINT:
    - Maximum 2 tool calls allowed in total.
    - After receiving results from any tool call(s), you MUST output the final AgentReport.
    - No third tool call is permitted under any circumstance.
    - If data is limited, note it in findings and still classify severity.
    """

interaction_agent = Agent(
    name="InteractionChecker",
    instructions=interaction_instruction,
    model_settings=ModelSettings(tool_choice="required",
    max_tokens=1000,          
    temperature=0.5),
    model="gpt-4o",
    tools=[valyu_search],
    output_type=AgentReport,
)

drugs = ["Warfarin 5mg", "Aspirin 81mg"]


dosage_instruction = """
    You are a specialist in validating drug dosages.
    1. Check if the prescribed dosage is within the standard therapeutic range using `valyu_search`.
    2. Check if the dosage is safe for the patient's AGE and WEIGHT.
    3. If the patient is a child or elderly, flag any high doses immediately.
    
    CRITICAL CONSTRAINT:
    - Maximum 2 tool calls allowed in total.
    - After receiving results from any tool call(s), you MUST output the final AgentReport.
    - No third tool call is permitted under any circumstance.
    - If data is limited, note it in findings and still classify severity.
    """


dosage_agent = Agent(
    name="DosageChecker",
    instructions=dosage_instruction,
    model_settings=ModelSettings(tool_choice="required",
    max_tokens=800,          
    temperature=0.5),
    model="gpt-4o-mini",
    tools=[valyu_search],
    output_type=AgentReport,
)


allergy_instruction = """
    You are a specialist in detecting drug allergies and cross-sensitivity.
    1. Identify the chemical class of each prescribed drug using `valyu_search`.
    2. Compare these against the patient's listed allergies.
    3. Check for Cross-Reactivity. (e.g., If allergic to Penicillin, flag Amoxicillin and Cephalosporins).
    
    CRITICAL CONSTRAINT:
    - Maximum 2 tool calls allowed in total.
    - After receiving results from any tool call(s), you MUST output the final AgentReport.
    - No third tool call is permitted under any circumstance.
    - If data is limited, note it in findings and still classify severity.
    """

allergy_agent = Agent(
    name="AllergyChecker",
    instructions=allergy_instruction,
    model_settings=ModelSettings(tool_choice="required",
    max_tokens=1000,          
    temperature=0.5),
    model="gpt-4o",
    tools=[valyu_search],
    output_type=AgentReport,
)

contraindication_instruction = """
    You are a specialist in detecting drug contraindications.
    You will be given a list of drugs and possibly a list of patient conditions and your work will be to use the valyu_search tool to find
    information about the drugs and determine if there are any possible drug contraindications.

    CRITICAL CONSTRAINT:
    - Maximum 2 tool calls allowed in total.
    - After receiving results from any tool call(s), you MUST output the final AgentReport.
    - No third tool call is permitted under any circumstance.
    - If data is limited, note it in findings and still classify severity.
    """

contraindication_agent = Agent(
    name="ContraindicationChecker",
    instructions=contraindication_instruction,
    model_settings=ModelSettings(tool_choice="required",
    max_tokens=1000,          
    temperature=0.5),
    model="gpt-4o-mini",
    tools=[valyu_search],
    output_type=AgentReport,
)


triage_instruction = """
    You are a medical triage expert.
    Convert the natural language prescription data into a structured object.
    Ensure you extract:
    - Patient Age and Weight (essential for dosage)
    - Patient Allergies and Conditions
    - List of Drugs with Dosage and Frequency
    If any information is missing or ambiguous, do your best to infer from context or leave minimal defaults.
"""

triage_agent = Agent(
    name="TriageAgent",
    instructions=triage_instruction,
    model_settings=ModelSettings(
    max_tokens=1000,          
    temperature=0.5),
    model="gpt-4o",
    output_type=PrescriptionInput,
)


verdict_instruction = """
    You are the Chief Pharmacist.
    You will receive reports from the Interaction, Allergy, and Contraindication agents.
    Your job is to synthesize these reports into a single, final decision for the pharmacist.
    
    RULES:
    1. If ANY agent flagged a RED (Danger) or CRITICAL issue, your status MUST be RED (Do Not Dispense).
    2. If issues are YELLOW (Caution), your status is YELLOW (Dispense with Counseling).
    3. If all clear (GREEN), your status is GREEN (Dispense).
    4. Provide a clear, concise summary and specific actions.
    """

verdict_agent = Agent(
    name="FinalVerdictAgent",
    instructions=verdict_instruction,
    model_settings=ModelSettings(
    max_tokens=800,          
    temperature=0.5),
    model="gpt-4o",
    output_type=FinalVerdict,
)


heavy_agent_instruction = """
        You are a senior clinical pharmacist with access to real-time drug information via search.

        Given a patient profile and prescription, perform a complete safety review covering:

        1. Drug-drug interactions
        2. Drug-allergy / cross-reactivity
        3. Dosage appropriateness (age, weight, renal/hepatic function if relevant)
        4. Contraindications with patient's conditions
        5. Overall risk assessment (GREEN = dispense, YELLOW = caution/counsel, RED = do not dispense)

        Rules:
        - Be extremely concise in reasoning steps
        - Maximum 2–3 search calls in total — prefer one good query
        - If data is limited → state it and still give best judgment
        - Structure your final answer exactly like this:

        **Final Verdict:** [GREEN/YELLOW/RED]
        **Summary:** [1–3 sentences]
        **Key Findings:**
        - Interactions: ...
        - Allergies: ...
        - Dosage: ...
        - Contraindications: ...
        **Recommendations:** [bullet points if needed]
        when using the valyu search tool
        

        Patient: {patient_profile}
        Prescription: {drugs_list}
    """

heavy_agent = Agent(
    name="HeavyAgent",
    instructions=heavy_agent_instruction,
    model="gpt-4o",
    # tools=[valyu_search],
    # model_settings=ModelSettings(tool_choice="required", temperature=0.1),
    output_type=FinalVerdict,
)


if __name__ == "__main__":
    # Test 1: High Risk Case
    test_drugs = ["Warfarin 5mg", "Aspirin 81mg"]
    print(f"Testing with: {test_drugs}")
    
    result = Runner.run_sync(
        interaction_agent,
        f"Check these drugs: {', '.join(test_drugs)}"
    )


    print("\n Agent Verdict:")
    print(result.final_output.model_dump_json(indent=2))

    # Test 4: Final Verdict (Mocking the inputs)
    print("\n-----------------------------------")
    print("Testing Final Verdict with Mocked Reports:")
    
    # Mocking what the other agents might return
    mock_reports = """
    Interaction Agent: RED. Critical interaction between Warfarin and Aspirin.
    Allergy Agent: GREEN. No allergies found.
    Dosage Agent: YELLOW. Dosage is slightly high but within limits.
    """
    
    verdict_result = Runner.run_sync(
        verdict_agent,
        f"Synthesize these reports: {mock_reports}"
    )
    
    print("\n Final Verdict:")
    print(verdict_result.final_output.model_dump_json(indent=2))

    # Test 3: Triage / Parsing
    raw_input = "Patient: Jane Doe, 30yo, 60kg. Allergic to Peanuts. Rx: Lisinopril 10mg daily and Metformin 500 bid."
    print(f"Testing Triage with: {raw_input}")
    
    triage_result = Runner.run_sync(
        triage_agent,
        raw_input
    )
    
    print("\n Triage Output:")
    print(triage_result.final_output.model_dump_json(indent=2))

    # Test 2: High Risk Case
    # 5-year-old taking adult dose
    input_data = "Patient: 5 year old boy, 20kg. Prescription: Amoxicillin 1000mg 3x daily"
    print(f"Testing with: {input_data}")
    
    result = Runner.run_sync(
        dosage_agent,
        input_data
    )


    print("\n Agent Verdict:")
    print(result.final_output.model_dump_json(indent=2))