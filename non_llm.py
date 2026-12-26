from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph,START,END #dummy nodes
from typing import TypedDict
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

#response = llm.invoke("Explain RAG in simple terms in ai")

#print(response.content)

#define states
class BMIState(TypedDict):
    weight_kg: float
    height: float
    bmi: float
    category: str

#define graph
graph = StateGraph(BMIState)


def calculate_bmi_func(state: BMIState) -> BMIState:
    weight = state["weight_kg"]
    height = state["height"]
    bmi = weight / (height ** 2)
    state["bmi"] = bmi
    return state

def isfit_func(state:BMIState)-> BMIState:
    bmi=state['bmi']
    if bmi<18.5:
        state["category"]="Underweight"
        print("Underweight")
    elif bmi<25:
        state["category"]="Normal weight"
        print("Normal weight")
    else:
        state["category"]="Overweight"
        print("Overweight")
    return state

#add nodes
graph.add_node("calculate_bmi",calculate_bmi_func)
graph.add_node("isfit",isfit_func)

#add edges
graph.add_edge(START,"calculate_bmi")
graph.add_edge("calculate_bmi","isfit")
graph.add_edge("isfit",END)



#compile graph
wf=graph.compile()


#execute graph
final_state=wf.invoke({"weight_kg": 70, "height": 1.75 }) # runnable ban gya hai 

print(final_state)
#print graph

png_data = wf.get_graph().draw_mermaid_png()

with open("bmi_graph.png", "wb") as f:
    f.write(png_data)