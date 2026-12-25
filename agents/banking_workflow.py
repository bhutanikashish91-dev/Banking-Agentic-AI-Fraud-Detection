
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class BankingState(TypedDict):

    customer_income: float
    loan_amount: float
    credit_score: int

    risk_result: str
    research_result: str
    final_report: str


def credit_risk_agent(state):

    ratio = (
        state["loan_amount"] /
        max(state["customer_income"], 1)
    )

    if ratio > 5:

        risk = "HIGH"

    elif ratio > 2:

        risk = "MEDIUM"

    else:

        risk = "LOW"

    return {
        "risk_result": risk
    }


def research_agent(state):

    result = (
        "Review creditworthiness, "
        "repayment capacity and applicable "
        "lending policy documents."
    )

    return {
        "research_result": result
    }


def decision_support_agent(state):

    report = f"""
    BANKING RISK ASSESSMENT

    Credit Risk: {state['risk_result']}

    Research Findings:
    {state['research_result']}

    Credit Score: {state['credit_score']}

    Loan Amount: {state['loan_amount']}

    Customer Income: {state['customer_income']}

    Final Status: Requires human review.
    """

    return {
        "final_report": report
    }


workflow = StateGraph(BankingState)

workflow.add_node(
    "credit_risk",
    credit_risk_agent
)

workflow.add_node(
    "research",
    research_agent
)

workflow.add_node(
    "decision",
    decision_support_agent
)

workflow.add_edge(START, "credit_risk")

workflow.add_edge("credit_risk", "research")

workflow.add_edge("research", "decision")

workflow.add_edge("decision", END)

banking_app = workflow.compile()


if __name__ == "__main__":

    result = banking_app.invoke({

        "customer_income": 60000,

        "loan_amount": 200000,

        "credit_score": 720,

        "risk_result": "",

        "research_result": "",

        "final_report": ""

    })

    print(result["final_report"])
