# Multi-Agent Personal Assistant

A modular, scalable multi-agent system built with **LangGraph** that enables specialized AI agents to collaborate on complex, multi-step tasks.

## 🎯 Overview

This system implements a graph-based orchestration where multiple specialized agents work together:

- **Planner Agent**: Breaks down user requests into actionable steps
- **Research Agent**: Gathers and summarizes external information  
- **Coder Agent**: Writes and executes Python code for data processing
- **Critic Agent**: Reviews outputs and provides quality feedback
- **Final Agent**: Synthesizes all results into polished output

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      User Request                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│   PLANNER AGENT → Creates step-by-step plan                     │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
    ┌─────────────────┐ ┌───────────┐ ┌─────────────┐
    │ RESEARCH AGENT  │ │ CODER     │ │ FINAL       │
    │ - Web search    │ │ AGENT     │ │ AGENT       │
    │ - Summarize     │ │ - Code    │ │ - Synthesize│
    └─────────────────┘ │   gen     │ └─────────────┘
              │         └───────────┘       ▲
              │               │             │
              │               ▼             │
              │         ┌───────────┐       │
              │         │ CRITIC    │       │
              │         │ AGENT     │───────┘
              │         │ - Review  │  (if approved)
              │         │ - Retry?  │
              └────────>└───────────┘
                        (retry loop if needed)
```

## 📁 Project Structure

```
multi_agent_assistant/
├── agents/
│   └── __init__.py      # Agent definitions (Planner, Research, Coder, Critic, Final)
├── tools/
│   └── __init__.py      # Reusable tools (WebSearch, CodeExecutor, FileIO)
├── memory/
│   └── __init__.py      # Memory system (TaskContext, VectorMemory, MemoryStore)
├── orchestration/
│   └── __init__.py      # LangGraph workflow orchestration
├── run.py               # Main entry point / CLI
└── README.md            # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Required packages (install with pip)

### Installation

```bash
pip install langgraph langchain langchain-openai langchain-community pydantic requests
```

### Basic Usage

```bash
# Run with default example task
python multi_agent_assistant/run.py

# Run with custom task
python multi_agent_assistant/run.py --task "Your task description here"

# Run with OpenAI API (requires OPENAI_API_KEY)
export OPENAI_API_KEY="your-api-key"
python multi_agent_assistant/run.py --task "Research the best laptops under $1000"

# Quiet mode (minimal logging)
python multi_agent_assistant/run.py -q --task "Your task"
```

## 🧪 Example Execution

### Input Task
```
"Research the best budget webcams, compare them, and generate a buying guide."
```

### Execution Flow

1. **Planner** analyzes the request and creates a 5-step plan:
   - Step 1: Research best budget webcams (research agent)
   - Step 2: Gather pricing and feature data (research agent)
   - Step 3: Create comparison table (coder agent)
   - Step 4: Review accuracy of comparison (critic agent)
   - Step 5: Generate final buying guide (final agent)

2. **Research Agent** gathers information about budget webcams

3. **Coder Agent** processes the research data and creates comparison tables

4. **Critic Agent** reviews the output for accuracy and completeness

5. **Final Agent** synthesizes everything into a polished buying guide

### Sample Output

The system produces a comprehensive buying guide including:
- Executive summary
- Top recommendations with ratings
- Comparison tables
- Key buying considerations
- Final verdict

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key for LLM calls | None (demo mode) |

### Command Line Options

| Option | Description |
|--------|-------------|
| `--task, -t` | Task description to execute |
| `--quiet, -q` | Disable detailed logging |
| `--model, -m` | Specify LLM model (e.g., gpt-4o-mini) |

## 🧠 Memory System

The system includes a sophisticated memory architecture:

### Short-Term Memory (TaskContext)
- Stores current task state
- Maintains conversation history
- Tracks intermediate results
- Manages step progression

### Long-Term Memory (VectorMemory) - Optional
- Persists completed tasks
- Enables semantic search across past work
- Supports FAISS/Chroma integration

### Memory Store
- Central management of active contexts
- Archives completed tasks
- Provides search capabilities

## 🔄 Orchestration Details

### Graph Structure (LangGraph)

```python
workflow = StateGraph(OrchestratorState)

# Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("research", research_node)
workflow.add_node("coder", coder_node)
workflow.add_node("critic", critic_node)
workflow.add_node("final", final_node)

# Edges with conditional routing
workflow.add_conditional_edges("planner", route_after_planner, {...})
workflow.add_conditional_edges("critic", route_after_critic, {...})
```

### Retry Logic

The Critic agent can trigger retries:
- If content needs improvement, routes back to appropriate agent
- Maximum 3 retries before proceeding
- Smart routing based on feedback type (research vs. code issues)

## 🛠️ Extending the System

### Adding New Agents

```python
from multi_agent_assistant.agents import BaseAgent

class CustomAgent(BaseAgent):
    SYSTEM_PROMPT = "Your custom system prompt here"
    
    def custom_method(self, input_data):
        response = self.invoke(input_data)
        return {"result": response}
    
    def _demo_response(self, context: str) -> str:
        return "Demo response for testing"
```

### Adding New Tools

```python
from multi_agent_assistant.tools import WebSearchTool, CodeExecutionTool

class CustomTool:
    def __init__(self, config=None):
        self.config = config
    
    def execute(self, *args, **kwargs):
        # Tool implementation
        pass
```

### Custom Workflows

Modify `orchestration/__init__.py` to create custom graph structures:

```python
def _build_custom_graph(self):
    workflow = StateGraph(OrchestratorState)
    
    # Add your custom nodes and edges
    workflow.add_node("custom_node", self.custom_handler)
    workflow.add_edge("start", "custom_node")
    
    return workflow.compile()
```

## 📊 Scaling Suggestions

### For Production Use

1. **Add Real API Integrations**
   - Replace demo search with Serper/Bing API
   - Add proper error handling and rate limiting

2. **Enable Long-Term Memory**
   ```python
   orchestrator = MultiAgentOrchestrator(
       enable_long_term=True,
       persistence_path="/path/to/memory.json"
   )
   ```

3. **Add Vector Database**
   - Integrate FAISS or Chroma for semantic search
   - Enable embeddings for better retrieval

4. **Implement Streaming**
   - Use LangGraph's streaming capabilities
   - Provide real-time progress updates

5. **Add Authentication & Authorization**
   - Secure API endpoints
   - Implement user-specific contexts

6. **Monitoring & Logging**
   - Add structured logging (JSON format)
   - Integrate with observability platforms
   - Track agent performance metrics

7. **Horizontal Scaling**
   - Deploy agents as microservices
   - Use message queues for task distribution
   - Implement load balancing

## 🧪 Testing

Run the example:

```bash
cd /workspace
python multi_agent_assistant/run.py
```

Expected output shows the full multi-agent collaboration with logged steps and final output.

## 📝 License

MIT License - See LICENSE file for details.

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional agent types
- More tool integrations
- UI/CLI enhancements
- Performance optimizations

---

Built with ❤️ using LangGraph and LangChain
