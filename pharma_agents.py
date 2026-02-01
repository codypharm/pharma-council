from agents import Agent, WebSearchTool, trace, Runner, gen_trace_id, function_tool
from agents.model_settings import ModelSettings
from tools.valyu import valyu_search
from schemas import PrescriptionInput, AgentReport, Finding

interaction_instruction = """
    You are a specialist in detecting possible drug-drug interactions.
    You will be given a list of drugs and your work will be to use the valyu_search tool to find
    information about the drugs and determine if there are any possible drug-drug interactions.
    """

interaction_agent = Agent(
    name="InteractionChecker",
    instructions=interaction_instruction,
    model_settings=ModelSettings(tool_choice="required"),
    model="gpt-4o",
    tools=[valyu_search],
    output_type=AgentReport,
)

drugs = ["Warfarin 5mg", "Aspirin 81mg"]






if __name__ == "__main__":
    # Test 1: High Risk Case
    test_drugs = ["Warfarin 5mg", "Aspirin 81mg"]
    print(f"🧪 Testing with: {test_drugs}")
    
    result = Runner.run_sync(
        interaction_agent,
        f"Check these drugs: {', '.join(test_drugs)}"
    )


    print("\n📝 Agent Verdict:")
    print(result.final_output.model_dump_json(indent=2))