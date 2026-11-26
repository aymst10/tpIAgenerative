"""Partie B : état, nœud, arête conditionnelle et boucle LangGraph."""

from __future__ import annotations

from typing import Literal, TypedDict

from langchain.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph


class SimpleGraphState(TypedDict):
    messages: list
    counter: int


def graph_node(state: SimpleGraphState) -> SimpleGraphState:
    query = state["messages"][-1].content
    reponse = AIMessage(content=f"Agent Response to query : [{query}], Output : {query.upper()[::-1]}")
    return {"messages": state["messages"] + [reponse], "counter": 10}


def graphe_inverse():
    workflow = StateGraph(SimpleGraphState)
    workflow.add_node("node", graph_node)
    workflow.add_edge(START, "node")
    workflow.add_edge("node", END)
    return workflow.compile()


class EmployeeState(TypedDict):
    name: str
    age: int
    salary: float
    decision: Literal["standard_hr", "forced_hr"]
    result: str


def analyze_employee(state: EmployeeState) -> EmployeeState:
    if state["age"] <= 30 and state["salary"] <= 40000:
        state["decision"] = "standard_hr"
    else:
        state["decision"] = "forced_hr"
    return state


def standard_hr_process(state: EmployeeState) -> EmployeeState:
    state["result"] = f"Demande de {state['name']} envoyée au traitement RH standard"
    return state


def forced_hr_validation(state: EmployeeState) -> EmployeeState:
    state["result"] = f"Demande de {state['name']} envoyée à la validation RH forcée"
    return state


def router_rh(state: EmployeeState) -> str:
    return state["decision"]


def graphe_rh():
    wf = StateGraph(EmployeeState)
    wf.add_node("analyze", analyze_employee)
    wf.add_node("standard", standard_hr_process)
    wf.add_node("forced", forced_hr_validation)
    wf.add_edge(START, "analyze")
    wf.add_conditional_edges("analyze", router_rh, {"standard_hr": "standard", "forced_hr": "forced"})
    wf.add_edge("standard", END)
    wf.add_edge("forced", END)
    return wf.compile()


class AdministrativeFileState(TypedDict):
    name: str
    remaining_documents: int
    reminders: int
    status: Literal["incomplete", "complete", "validated"]


def verify_employee_file(state: AdministrativeFileState) -> AdministrativeFileState:
    state["status"] = "incomplete" if state["remaining_documents"] > 0 else "complete"
    return state


def notify_employee(state: AdministrativeFileState) -> AdministrativeFileState:
    state["reminders"] += 1
    if state["remaining_documents"] > 0:
        state["remaining_documents"] -= 1
    return state


def validate_file(state: AdministrativeFileState) -> AdministrativeFileState:
    state["status"] = "validated"
    return state


def router_dossier(state: AdministrativeFileState) -> Literal["notify", "validate"]:
    return "notify" if state["status"] == "incomplete" else "validate"


def graphe_dossier():
    workflow = StateGraph(AdministrativeFileState)
    workflow.add_node("file_verification", verify_employee_file)
    workflow.add_node("employee_notification", notify_employee)
    workflow.add_node("file_validation", validate_file)
    workflow.set_entry_point("file_verification")
    workflow.add_conditional_edges(
        "file_verification",
        router_dossier,
        {"notify": "employee_notification", "validate": "file_validation"},
    )
    workflow.add_edge("employee_notification", "file_verification")
    workflow.add_edge("file_validation", END)
    return workflow.compile()


def executer() -> dict:
    inverse = graphe_inverse().invoke({"messages": [HumanMessage("Mohamed")], "counter": 0})
    mohamed = graphe_rh().invoke({"name": "Mohamed", "age": 23, "salary": 20000})
    yassine = graphe_rh().invoke({"name": "Yassine", "age": 55, "salary": 65000})
    dossier = graphe_dossier().invoke({"name": "Mohamed", "remaining_documents": 4, "reminders": 0})
    return {
        "inverse": inverse["messages"][-1].content,
        "rh_jeune": mohamed["decision"],
        "rh_senior": yassine["decision"],
        "dossier": dossier["status"],
        "relances": dossier["reminders"],
    }


if __name__ == "__main__":
    print(executer())
