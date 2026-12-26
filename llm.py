from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph,START,END #dummy nodes
from typing import TypedDict
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

#create state
class LLMState(TypedDict):
    ques:str
    ans:str

def quesans(state:LLMState)->LLMState:
    ques=state['ques']
    prmpt=f'answer the following question: {ques}'
    res=llm.invoke(prmpt)
    state['ans']=res.content
    return state


    

graph=StateGraph(LLMState)

graph.add_node("llmc",quesans)

graph.add_edge(START,"llmc")
graph.add_edge("llmc",END)

llm_wf=graph.compile()
final_state=llm_wf.invoke({"ques":"whats capital of india"})



print(final_state)
#print graph

png_data = llm_wf.get_graph().draw_mermaid_png()

with open("llm_graph.png", "wb") as f:
    f.write(png_data)