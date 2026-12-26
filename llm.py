from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph,START,END #dummy nodes
from typing import TypedDict
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

response = llm.invoke("Explain RAG in simple terms in ai")

print(response.content)

#define states
class BMIState(TypedDict):
    weight_kg: float
    height: float
    bmi: float

#define graph
graph = StateGraph(BMIState)


def calculate_bmi_func(state: BMIState) -> BMIState:
    weight = state["weight_kg"]
    height = state["height"]
    bmi = weight / (height ** 2)
    state["bmi"] = bmi
    return state
#add nodes
graph.add_node("calculate_bmi",calculate_bmi_func)

#add edges
graph.add_edge(START,"calculate_bmi")
graph.add_edge("calculate_bmi",END)



#compile graph
wf=graph.compile()


#execute graph
final_state=wf.invoke({"weight_kg": 70, "height": 1.75 }) # runnable ban gya hai 

print(final_state)