import agentops
import sys

from src.flow import SynbioFlow


if __name__ == "__main__":
    agentops.init()

    user_query = " ".join(sys.argv[1:]).strip() or (
        "Help me design a metabolic pathway for synthesizing Vitamin A."
    )
    flow = SynbioFlow(user_query, user_name="")
    result = flow.kickoff()

    print(result)
