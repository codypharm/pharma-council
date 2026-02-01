import asyncio
from agents import Runner
from pharma_agents import triage_agent, interaction_agent, allergy_agent, dosage_agent, contraindication_agent, verdict_agent

async def analyse_prescription(raw_prescription: str):
    """Analyze a raw prescription string using the Pharma Agents."""
    
    print(f"🚀 Starting Analysis for: {raw_text[:50]}...")

    triage_result = await Runner.run(
        triage_agent,
        raw_prescription
    )

    prescription = triage_result.final_output

    #Convert object to string to pass to the specialists
    context_str = prescription.model_dump_json(indent=2)

    print(f" Triage Complete. Data: {context_str[:200]}...")

    # run all agents async
    results =  await asyncio.gather(
        Runner.run(interaction_agent, context_str),
        Runner.run(allergy_agent, context_str),
        Runner.run(dosage_agent, context_str),
        Runner.run(contraindication_agent, context_str),
    )

    # Unpack the results
    int_rep = results[0].final_output
    dos_rep = results[1].final_output
    all_rep = results[2].final_output
    con_rep = results[3].final_output
    print("Specialists Complete.")

    # Combine reports for the final verdict
    final_input = f"""Here are the specialist reports:

    Interaction Agent: {int_rep.model_dump_json(indent=2)}
    Dosage Agent: {dos_rep.model_dump_json(indent=2)}
    Allergy Agent: {all_rep.model_dump_json(indent=2)}
    Contraindication Agent: {con_rep.model_dump_json(indent=2)}
    """

    verdict_result = await Runner.run(verdict_agent, f"Synthesize these reports: {final_input}")
    final_verdict = verdict_result.final_output
    print("Verdict Reached.")
    return prescription, int_rep, dos_rep, all_rep, con_rep, final_verdict

    