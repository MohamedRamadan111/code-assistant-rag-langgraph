import logging
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END

from app.rag.router import IntentRouter
from app.rag.retrieval.hybrid_retriever import HybridRetriever
from app.rag.vector_store import VectorStore
from app.rag.memory import SessionMemory
from app.rag.system_prompt import build_prompt
from app.rag.llm_client import codegen_llm
from app.rag.self_learning import SelfLearningRAG

logger = logging.getLogger(__name__)

class GraphState(TypedDict):
    query: str
    intent: str
    context: str
    response: str

class LangGraphCodeGenPipeline:
    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id
        self.memory = SessionMemory(session_id=self.session_id)
        self.vector_store = VectorStore()
        self._hybrid_retriever = HybridRetriever(self.vector_store)
        self._router = IntentRouter()
        self.self_learning = SelfLearningRAG(self._hybrid_retriever)
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(GraphState)

        
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("other_intents", self._other_intents_node)

        
        workflow.add_edge(START, "classify")
        
        workflow.add_conditional_edges(
            "classify",
            self._decide_retrieval_path,
            {
                "needs_retrieval": "retrieve",
                "direct_response": "generate_response",
                "other": "other_intents"
            }
        )

        workflow.add_edge("retrieve", "generate_response")
        workflow.add_edge("generate_response", END)
        workflow.add_edge("other_intents", END)

        return workflow.compile()

    def _classify_node(self, state: GraphState) -> dict:
        intent = self._router.classify(state["query"])
        logger.info(f"Intent classified as: {intent}")
        return {"intent": intent}

    def _decide_retrieval_path(self, state: GraphState) -> str:
        intent = state["intent"]
        if intent == "Other":
            return "other"
        if self._router.needs_retrieval(intent):
            return "needs_retrieval"
        return "direct_response"

    def _retrieve_node(self, state: GraphState) -> dict:
        logger.info("Executing Retrieval Node")
        result = self._self_learning.run_learning_loop(state["query"])
        
        if result.is_known and result.documents:
            context = "\n\n".join([d.page_content for d in result.documents])
        else:
            docs = self._hybrid_retriever.retrieve(state["query"])
            context = "\n\n".join([d.page_content for d in docs])
            
        return {"context": context}

    def _invoke_llm(self, state: GraphState, intent: str) -> str:
        history = self.memory.get_messages()
        prompt = build_prompt(intent)
        chain = prompt | codegen_llm
        
        response = chain.invoke({
            "chat_history": history,
            "context": state.get("context", ""),
            "query": state["query"],
        })
        return response.content

    def _generate_response_node(self, state: GraphState) -> dict:
        logger.info(f"Executing {state['intent']} Node")
        response = self._invoke_llm(state, state["intent"])
        return {"response": response}

    def _other_intents_node(self, state: GraphState) -> dict:
        logger.info("Executing Other Intents Node")
        response = self._invoke_llm(state, "Other")
        return {"response": response}

    def answer(self, query: str) -> dict:
        initial_state = {
            "query": query,
            "intent": "",
            "context": "",
            "response": ""
        }
        result = self.graph.invoke(initial_state)
        
        
        self.memory.save_turn(user=query, ai=result["response"])
        
        return {
            "mode": result["intent"],
            "final_response": result["response"]
        }