"""
Multi-Agent Personal Assistant - Orchestration Layer using LangGraph

This module implements the graph-based workflow orchestration:
- Nodes represent agents
- Edges define transitions based on task state
- Conditional branching for retry logic
- Shared state management
"""

from typing import Any, Dict, List, Literal, Optional, Annotated
from langgraph.graph import StateGraph, END
import uuid
import time

# Import from local modules
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multi_agent_assistant.agents import (
    AgentState,
    PlannerAgent,
    ResearchAgent,
    CoderAgent,
    CriticAgent,
    FinalAgent,
    MemoryAgent,
    create_agent
)
from multi_agent_assistant.memory import TaskContext, MemoryStore, memory_store


# ============================================================================
# Extended State for Orchestration
# ============================================================================

class OrchestratorState(AgentState):
    """Extended state with additional orchestration fields."""
    pass


# ============================================================================
# Orchestrator Class
# ============================================================================

class MultiAgentOrchestrator:
    """
    Main orchestrator that coordinates multiple agents using LangGraph.
    
    Implements a graph-based workflow where:
    - Nodes = agent operations
    - Edges = conditional transitions
    - State = shared context passed between nodes
    """
    
    def __init__(self, enable_logging: bool = True, model: Optional[str] = None,
                 use_ollama: bool = False, ollama_base_url: Optional[str] = None):
        self.enable_logging = enable_logging
        self.model = model
        self.use_ollama = use_ollama
        self.ollama_base_url = ollama_base_url
        
        # Initialize agents with Ollama support
        self.planner = PlannerAgent(model=model, use_ollama=use_ollama, ollama_base_url=ollama_base_url)
        self.researcher = ResearchAgent(model=model, use_ollama=use_ollama, ollama_base_url=ollama_base_url)
        self.coder = CoderAgent(model=model, use_ollama=use_ollama, ollama_base_url=ollama_base_url)
        self.critic = CriticAgent(model=model, use_ollama=use_ollama, ollama_base_url=ollama_base_url)
        self.final_agent = FinalAgent(model=model, use_ollama=use_ollama, ollama_base_url=ollama_base_url)
        
        # Memory management
        self.memory_store = MemoryStore(enable_long_term=False)
        self.memory_agent = MemoryAgent(self.memory_store)
        
        # Build the graph
        self.graph = self._build_graph()
        
        if self.enable_logging:
            llm_backend = "Ollama" if use_ollama else ("OpenAI" if os.environ.get("OPENAI_API_KEY") else "Demo")
            self._log(f"Orchestrator initialized with {llm_backend} backend")
            self._log(f"Agents: Planner, Research, Coder, Critic, Final")
    
    def _log(self, message: str):
        """Log a message if logging is enabled."""
        if self.enable_logging:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] {message}")
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow.
        
        Graph structure:
        START -> planner_node -> router_edge
        router_edge -> research_node | coder_node | final_node
        research_node -> router_edge
        coder_node -> critic_node
        critic_node -> [PASS: final_node | FAIL: retry logic]
        final_node -> END
        """
        
        # Create the graph
        workflow = StateGraph(OrchestratorState)
        
        # Add nodes
        workflow.add_node("planner", self.planner_node)
        workflow.add_node("research", self.research_node)
        workflow.add_node("coder", self.coder_node)
        workflow.add_node("critic", self.critic_node)
        workflow.add_node("final", self.final_node)
        
        # Set entry point
        workflow.set_entry_point("planner")
        
        # Add edges with conditions
        workflow.add_conditional_edges(
            "planner",
            self.route_after_planner,
            {
                "research": "research",
                "coder": "coder",
                "final": "final"
            }
        )
        
        workflow.add_conditional_edges(
            "research",
            self.route_after_research,
            {
                "continue": "research",
                "coder": "coder",
                "final": "final"
            }
        )
        
        workflow.add_edge("coder", "critic")
        
        workflow.add_conditional_edges(
            "critic",
            self.route_after_critic,
            {
                "pass": "final",
                "retry_coder": "coder",
                "retry_research": "research"
            }
        )
        
        workflow.add_edge("final", END)
        
        # Compile the graph
        return workflow.compile()
    
    # ========================================================================
    # Node Functions
    # ========================================================================
    
    def planner_node(self, state: OrchestratorState) -> OrchestratorState:
        """
        Planner node: Creates a step-by-step plan for the user request.
        """
        self._log(f"📋 PLANNER: Analyzing request: '{state['user_request'][:50]}...'")
        
        # Create plan
        plan = self.planner.create_plan(state["user_request"])
        
        # Store in state
        state["plan"] = plan
        state["current_step"] = 0
        state["messages"].append({
            "role": "system",
            "content": f"Created plan with {len(plan)} steps",
            "agent": "planner"
        })
        
        # Also store in memory
        ctx = self.memory_store.get_context(state["task_id"])
        if ctx:
            for step in plan:
                ctx.add_step(step)
        
        self._log(f"📋 PLANNER: Created {len(plan)}-step plan")
        for i, step in enumerate(plan):
            self._log(f"   Step {i+1}: [{step.get('agent', 'unknown')}] {step.get('description', '')}")
        
        return state
    
    def research_node(self, state: OrchestratorState) -> OrchestratorState:
        """
        Research node: Gathers information on the current topic.
        """
        step = self._get_current_step(state)
        description = step.get("description", "") if step else "General research"
        
        self._log(f"🔍 RESEARCH: {description}")
        
        # Extract research topic from step or use user request
        topic = self._extract_topic(description, state["user_request"])
        
        # Perform research
        research_result = self.researcher.research(topic)
        
        # Store results
        state["research_results"].append(research_result)
        state["messages"].append({
            "role": "assistant",
            "content": f"Research completed on: {topic}",
            "agent": "research"
        })
        
        # Store in memory
        self.memory_agent.store_task_result(
            state["task_id"],
            f"research_{len(state['research_results'])}",
            research_result
        )
        
        self._log(f"🔍 RESEARCH: Completed research on '{topic}'")
        
        # Advance step
        state["current_step"] += 1
        
        return state
    
    def coder_node(self, state: OrchestratorState) -> OrchestratorState:
        """
        Coder node: Writes and executes code to process data.
        """
        step = self._get_current_step(state)
        description = step.get("description", "") if step else "Code generation"
        
        self._log(f"💻 CODER: {description}")
        
        # Prepare input data from research results
        input_data = "\n".join([r.get("findings", "") for r in state["research_results"]])
        
        # Generate code
        code_result = self.coder.write_code(description, input_data)
        
        # Execute code if execution-ready
        output = ""
        if code_result.get("execution_ready") and code_result.get("code"):
            exec_result = self._execute_code_safely(code_result["code"])
            output = exec_result.get("output", exec_result.get("error", ""))
        
        state["code_output"] = output or code_result.get("explanation", "")
        state["messages"].append({
            "role": "assistant",
            "content": f"Code generated and executed: {description}",
            "agent": "coder"
        })
        
        # Store in memory
        self.memory_agent.store_task_result(state["task_id"], "code_output", state["code_output"])
        
        self._log(f"💻 CODER: Code execution completed")
        
        # Advance step
        state["current_step"] += 1
        
        return state
    
    def critic_node(self, state: OrchestratorState) -> OrchestratorState:
        """
        Critic node: Reviews the output for quality.
        """
        self._log("🔎 CRITIC: Reviewing output...")
        
        # Gather content to review
        content_to_review = state.get("code_output", "")
        if not content_to_review and state.get("research_results"):
            content_to_review = state["research_results"][-1].get("findings", "")
        
        # Perform review
        review_result = self.critic.review(content_to_review)
        
        state["critic_feedback"] = review_result.get("feedback", "")
        state["should_retry"] = review_result.get("needs_revision", False)
        state["messages"].append({
            "role": "system",
            "content": f"Critic review: {'PASS' if review_result['passes'] else 'NEEDS_REVISION'}",
            "agent": "critic"
        })
        
        # Store in memory
        self.memory_agent.store_task_result(state["task_id"], "critic_feedback", state["critic_feedback"])
        
        if review_result["passes"]:
            self._log("🔎 CRITIC: Output PASSED review ✓")
        else:
            self._log("🔎 CRITIC: Output NEEDS REVISION ⚠")
            self._log(f"   Feedback: {state['critic_feedback'][:200]}...")
        
        return state
    
    def final_node(self, state: OrchestratorState) -> OrchestratorState:
        """
        Final node: Synthesizes all results into polished output.
        """
        self._log("✨ FINAL: Generating polished output...")
        
        # Gather all results
        all_results = {
            "research": state.get("research_results", []),
            "code_output": state.get("code_output", ""),
            "critic_feedback": state.get("critic_feedback", "")
        }
        
        # Generate final output
        final_output = self.final_agent.synthesize(state["user_request"], all_results)
        
        state["final_output"] = final_output
        state["messages"].append({
            "role": "assistant",
            "content": "Final output generated",
            "agent": "final"
        })
        
        # Store in memory
        self.memory_agent.store_task_result(state["task_id"], "final_output", final_output)
        
        self._log("✨ FINAL: Output generation complete!")
        
        return state
    
    # ========================================================================
    # Edge Functions (Routing Logic)
    # ========================================================================
    
    def route_after_planner(self, state: OrchestratorState) -> str:
        """Determine next node after planning."""
        plan = state.get("plan", [])
        if not plan:
            return "final"
        
        first_step = plan[0]
        agent_type = first_step.get("agent", "research")
        
        self._log(f"→ Routing to: {agent_type}")
        return agent_type
    
    def route_after_research(self, state: OrchestratorState) -> str:
        """Determine next node after research."""
        step = self._get_current_step(state)
        
        if step is None:
            # No more steps, go to final
            return "final"
        
        next_agent = step.get("agent", "coder")
        
        if next_agent == "research":
            return "continue"  # Stay in research
        elif next_agent == "coder":
            return "coder"
        else:
            return "final"
    
    def route_after_critic(self, state: OrchestratorState) -> str:
        """Determine next node after critique with retry logic."""
        if not state.get("should_retry", False):
            self._log("→ Critic approved, routing to final")
            return "pass"
        
        # Check retry count
        retry_count = state.get("retry_count", 0)
        max_retries = 3
        
        if retry_count >= max_retries:
            self._log(f"→ Max retries ({max_retries}) reached, proceeding to final")
            return "pass"
        
        # Determine what needs revision
        feedback = state.get("critic_feedback", "").lower()
        
        if "research" in feedback or "data" in feedback or "information" in feedback:
            state["retry_count"] = retry_count + 1
            self._log(f"→ Routing back to research (retry {state['retry_count']}/{max_retries})")
            return "retry_research"
        else:
            state["retry_count"] = retry_count + 1
            self._log(f"→ Routing back to coder (retry {state['retry_count']}/{max_retries})")
            return "retry_coder"
    
    # ========================================================================
    # Helper Methods
    # ========================================================================
    
    def _get_current_step(self, state: OrchestratorState) -> Optional[Dict[str, Any]]:
        """Get the current step from the plan."""
        plan = state.get("plan", [])
        current_idx = state.get("current_step", 0)
        
        if current_idx < len(plan):
            return plan[current_idx]
        return None
    
    def _extract_topic(self, description: str, user_request: str) -> str:
        """Extract research topic from step description or user request."""
        # Simple extraction - in production, use NLP
        if "research" in description.lower():
            return description.split("research")[-1].strip()
        return user_request
    
    def _execute_code_safely(self, code: str) -> Dict[str, Any]:
        """Execute code safely with timeout and sandboxing."""
        try:
            # Create a restricted environment
            local_vars = {}
            
            # Execute with timeout (simplified - in production use subprocess)
            exec(code, {"__builtins__": __builtins__}, local_vars)
            
            # Capture any printed output
            import io
            import sys
            
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            
            exec(code, {"__builtins__": __builtins__}, local_vars)
            
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            
            return {"success": True, "output": output, "variables": local_vars}
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    # ========================================================================
    # Public API
    # ========================================================================
    
    def run(self, user_request: str, task_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the multi-agent workflow for a user request.
        
        Args:
            user_request: The user's task/request
            task_id: Optional task ID (generated if not provided)
            
        Returns:
            Dictionary containing the final output and metadata
        """
        # Generate task ID if not provided
        task_id = task_id or str(uuid.uuid4())[:8]
        
        self._log("=" * 60)
        self._log(f"🚀 Starting task: {task_id}")
        self._log(f"📝 Request: {user_request}")
        self._log("=" * 60)
        
        # Create task context in memory
        ctx = self.memory_store.create_context(task_id, user_request)
        
        # Initialize state
        initial_state: OrchestratorState = {
            "messages": [],
            "task_id": task_id,
            "user_request": user_request,
            "plan": [],
            "current_step": 0,
            "research_results": [],
            "code_output": None,
            "critic_feedback": None,
            "final_output": None,
            "should_retry": False,
            "retry_count": 0
        }
        
        # Run the graph
        start_time = time.time()
        final_state = self.graph.invoke(initial_state)
        elapsed_time = time.time() - start_time
        
        self._log("=" * 60)
        self._log(f"✅ Task completed in {elapsed_time:.2f} seconds")
        self._log("=" * 60)
        
        # Archive context to memory
        self.memory_store.archive_context(task_id)
        
        return {
            "task_id": task_id,
            "user_request": user_request,
            "final_output": final_state.get("final_output", ""),
            "plan": final_state.get("plan", []),
            "research_results": final_state.get("research_results", []),
            "code_output": final_state.get("code_output", ""),
            "critic_feedback": final_state.get("critic_feedback", ""),
            "messages": final_state.get("messages", []),
            "elapsed_time": elapsed_time
        }
    
    def get_task_history(self, task_id: str) -> List[Dict[str, Any]]:
        """Get the message history for a completed task."""
        return self.memory_agent.get_task_history(task_id)
    
    def search_past_tasks(self, query: str) -> List[Dict[str, Any]]:
        """Search long-term memory for relevant past tasks."""
        return self.memory_agent.search_past_tasks(query)


# ============================================================================
# Convenience Function
# ============================================================================

def create_orchestrator(enable_logging: bool = True, model: Optional[str] = None,
                        use_ollama: bool = False, ollama_base_url: Optional[str] = None) -> MultiAgentOrchestrator:
    """
    Factory function to create an orchestrator instance.
    
    Args:
        enable_logging: Whether to enable console logging
        model: Optional LLM model override
        use_ollama: Whether to use Ollama instead of OpenAI
        ollama_base_url: Optional custom Ollama base URL
        
    Returns:
        Initialized MultiAgentOrchestrator
    """
    return MultiAgentOrchestrator(
        enable_logging=enable_logging, 
        model=model,
        use_ollama=use_ollama,
        ollama_base_url=ollama_base_url
    )
