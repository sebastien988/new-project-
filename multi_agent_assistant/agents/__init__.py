"""
Multi-Agent Personal Assistant - Agent Definitions

This module defines the specialized agents:
- PlannerAgent: Breaks down user requests into steps
- ResearchAgent: Gathers and summarizes information
- CoderAgent: Writes and executes code
- CriticAgent: Reviews and validates outputs
- FinalAgent: Produces polished final output
"""

from typing import Any, Dict, List, Optional, TypedDict, Annotated
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import os
import json

# Try to import both OpenAI and Ollama integrations
try:
    from langchain_openai import ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    ChatOpenAI = None
    OPENAI_AVAILABLE = False

try:
    from langchain_ollama import ChatOllama
    OLLAMA_AVAILABLE = True
except ImportError:
    ChatOllama = None
    OLLAMA_AVAILABLE = False


# ============================================================================
# Shared State Definition for LangGraph
# ============================================================================

class AgentState(TypedDict):
    """
    Shared state passed between agents in the graph.
    Uses Annotated for special reduction behavior.
    """
    messages: Annotated[list, lambda x, y: x + y]  # Accumulate messages
    task_id: str
    user_request: str
    plan: List[Dict[str, Any]]
    current_step: int
    research_results: List[Dict[str, Any]]
    code_output: Optional[str]
    critic_feedback: Optional[str]
    final_output: Optional[str]
    should_retry: bool
    retry_count: int


# ============================================================================
# Base Agent Class
# ============================================================================

class BaseAgent:
    """
    Base class for all agents with common functionality.
    
    Supports multiple LLM backends:
    - OpenAI (via OPENAI_API_KEY)
    - Ollama (via OLLAMA_HOST or local defaults)
    - Demo mode (mock responses when no API is available)
    """
    
    def __init__(self, name: str, system_prompt: str, model: Optional[str] = None, 
                 use_ollama: bool = False, ollama_base_url: Optional[str] = None):
        self.name = name
        self.system_prompt = system_prompt
        self.use_ollama = use_ollama
        
        # Initialize LLM based on environment and preferences
        api_key = os.environ.get("OPENAI_API_KEY")
        ollama_host = os.environ.get("OLLAMA_HOST", ollama_base_url or "http://localhost:11434")
        
        if use_ollama and OLLAMA_AVAILABLE:
            # Use Ollama
            self.llm = ChatOllama(
                model=model or "llama3.2",
                base_url=ollama_host,
                temperature=0.7
            )
            self.llm_type = "ollama"
        elif api_key and OPENAI_AVAILABLE:
            # Use OpenAI
            self.llm = ChatOpenAI(model=model or "gpt-4o-mini", temperature=0.7)
            self.llm_type = "openai"
        else:
            # Demo mode without API key - will use mock responses
            self.llm = None
            self.llm_type = "demo"
    
    def _get_messages(self, context: str) -> list:
        """Format messages for the LLM."""
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=context)
        ]
        return messages
    
    def invoke(self, context: str) -> str:
        """
        Invoke the LLM with the given context.
        In demo mode (no API key), returns a simulated response.
        """
        if self.llm is None:
            return self._demo_response(context)
        
        messages = self._get_messages(context)
        response = self.llm.invoke(messages)
        return response.content
    
    def _demo_response(self, context: str) -> str:
        """Generate simulated responses for demo mode."""
        raise NotImplementedError("Subclasses must implement _demo_response")


# ============================================================================
# Planner Agent
# ============================================================================

class PlannerAgent(BaseAgent):
    """
    Planner Agent: Breaks down complex user requests into actionable steps.
    """
    
    SYSTEM_PROMPT = """You are a Planning Agent. Your role is to analyze user requests and break them down into clear, actionable steps.

Your output should be a JSON array of steps, where each step has:
- "step_number": integer
- "description": what needs to be done
- "agent": which agent should handle it (research, coder, critic, final)
- "dependencies": list of step numbers this depends on (optional)

Example format:
[
    {"step_number": 1, "description": "Research budget webcams", "agent": "research"},
    {"step_number": 2, "description": "Compare features and prices", "agent": "coder"},
    {"step_number": 3, "description": "Validate the comparison", "agent": "critic"},
    {"step_number": 4, "description": "Create final buying guide", "agent": "final"}
]

Analyze the user request and create an appropriate plan."""

    def __init__(self, model: Optional[str] = None, use_ollama: bool = False, ollama_base_url: Optional[str] = None):
        super().__init__("Planner", self.SYSTEM_PROMPT, model, use_ollama, ollama_base_url)
    
    def create_plan(self, user_request: str) -> List[Dict[str, Any]]:
        """Create a step-by-step plan for the user request."""
        context = f"User Request: {user_request}\n\nCreate a detailed plan to accomplish this task."
        response = self.invoke(context)
        
        # Parse JSON from response
        try:
            # Try to extract JSON from the response
            start = response.find('[')
            end = response.rfind(']') + 1
            if start >= 0 and end > start:
                plan_json = response[start:end]
                plan = json.loads(plan_json)
                return plan
        except json.JSONDecodeError:
            pass
        
        # Fallback: return a default plan
        return [
            {"step_number": 1, "description": "Process request", "agent": "research"},
            {"step_number": 2, "description": "Generate output", "agent": "final"}
        ]
    
    def _demo_response(self, context: str) -> str:
        """Demo response for planner."""
        if "webcam" in context.lower():
            return json.dumps([
                {"step_number": 1, "description": "Research best budget webcams", "agent": "research"},
                {"step_number": 2, "description": "Gather pricing and feature data", "agent": "research"},
                {"step_number": 3, "description": "Create comparison table", "agent": "coder"},
                {"step_number": 4, "description": "Review accuracy of comparison", "agent": "critic"},
                {"step_number": 5, "description": "Generate final buying guide", "agent": "final"}
            ], indent=2)
        else:
            return json.dumps([
                {"step_number": 1, "description": "Research the topic", "agent": "research"},
                {"step_number": 2, "description": "Process information", "agent": "coder"},
                {"step_number": 3, "description": "Validate results", "agent": "critic"},
                {"step_number": 4, "description": "Create final output", "agent": "final"}
            ], indent=2)


# ============================================================================
# Research Agent
# ============================================================================

class ResearchAgent(BaseAgent):
    """
    Research Agent: Gathers and summarizes external information.
    """
    
    SYSTEM_PROMPT = """You are a Research Agent. Your role is to gather relevant information about a topic.

You have access to search tools and should:
1. Identify key search queries based on the task
2. Summarize findings clearly
3. Include sources when available
4. Note any conflicting information

Provide structured output with your findings."""

    def __init__(self, model: Optional[str] = None, use_ollama: bool = False, ollama_base_url: Optional[str] = None):
        super().__init__("Research", self.SYSTEM_PROMPT, model, use_ollama, ollama_base_url)
    
    def research(self, topic: str, specific_questions: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Conduct research on a topic.
        
        Args:
            topic: Main research topic
            specific_questions: Optional list of specific questions to answer
            
        Returns:
            Dictionary with research findings
        """
        context = f"""Research Topic: {topic}
Specific Questions: {specific_questions or 'None specified'}

Conduct thorough research and provide comprehensive findings."""
        
        response = self.invoke(context)
        
        return {
            "topic": topic,
            "questions": specific_questions or [],
            "findings": response,
            "sources": []
        }
    
    def _demo_response(self, context: str) -> str:
        """Demo response for research."""
        if "webcam" in context.lower():
            return """## Budget Webcam Research Findings

### Top Budget Webcams (Under $50)

1. **Logitech C920 HD Pro** (~$45-50)
   - 1080p Full HD video at 30fps
   - Dual stereo microphones
   - Wide 78° field of view
   - Excellent low-light performance

2. **NexiGo N60** (~$30-35)
   - 1080p video at 30fps
   - Built-in privacy cover
   - USB plug-and-play
   - Good value for money

3. **Ausdom AF640** (~$25-30)
   - 1080p resolution
   - Auto-focus capability
   - Compact design
   - Budget-friendly option

### Key Features to Consider
- Resolution (1080p recommended minimum)
- Frame rate (30fps standard)
- Microphone quality
- Field of view
- Low-light performance
- Build quality and mounting options

### Price Comparison Sources
- Amazon, Best Buy, Newegg
- Manufacturer websites
- Tech review sites (PCMag, Tom's Hardware)"""
        else:
            return f"""## Research on: {context[:100]}...

This is a demo research response. In production with an API key, 
this would contain actual researched information from web searches."""


# ============================================================================
# Coder Agent
# ============================================================================

class CoderAgent(BaseAgent):
    """
    Coder Agent: Writes and executes Python code for data processing.
    """
    
    SYSTEM_PROMPT = """You are a Coding Agent. Your role is to write clean, efficient Python code to:
1. Process and structure data
2. Create tables, charts, or formatted output
3. Perform calculations or transformations
4. Generate files or reports

Always write safe, well-commented code. Explain what your code does."""

    def __init__(self, model: Optional[str] = None, use_ollama: bool = False, ollama_base_url: Optional[str] = None):
        super().__init__("Coder", self.SYSTEM_PROMPT, model, use_ollama, ollama_base_url)
    
    def write_code(self, task_description: str, input_data: Optional[str] = None) -> Dict[str, Any]:
        """
        Write code to accomplish a task.
        
        Args:
            task_description: What the code should do
            input_data: Optional data to process
            
        Returns:
            Dictionary with code and explanation
        """
        context = f"""Task: {task_description}
Input Data: {input_data or 'None'}

Write Python code to accomplish this task. Include explanations."""
        
        response = self.invoke(context)
        
        # Extract code blocks from response
        code_blocks = []
        lines = response.split('\n')
        in_code_block = False
        current_block = []
        
        for line in lines:
            if line.startswith('```python') or line.startswith('```'):
                if in_code_block:
                    code_blocks.append('\n'.join(current_block))
                    current_block = []
                in_code_block = not in_code_block
            elif in_code_block:
                current_block.append(line)
        
        return {
            "code": code_blocks[0] if code_blocks else response,
            "explanation": response,
            "execution_ready": len(code_blocks) > 0
        }
    
    def _demo_response(self, context: str) -> str:
        """Demo response for coder."""
        if "comparison" in context.lower() or "table" in context.lower():
            return '''Here's Python code to create a comparison table:

```python
import json

# Webcam comparison data
webcams = [
    {
        "name": "Logitech C920 HD Pro",
        "price": 49.99,
        "resolution": "1080p",
        "fps": 30,
        "microphone": "Dual stereo",
        "fov": "78°",
        "rating": 4.5
    },
    {
        "name": "NexiGo N60",
        "price": 34.99,
        "resolution": "1080p",
        "fps": 30,
        "microphone": "Built-in",
        "fov": "110°",
        "rating": 4.2
    },
    {
        "name": "Ausdom AF640",
        "price": 29.99,
        "resolution": "1080p",
        "fps": 30,
        "microphone": "Built-in",
        "fov": "90°",
        "rating": 4.0
    }
]

# Create formatted comparison table
print("=" * 80)
print("BUDGET WEBCAM COMPARISON TABLE")
print("=" * 80)
print(f"{'Model':<25} {'Price':<10} {'Resolution':<12} {'FPS':<6} {'Rating':<8}")
print("-" * 80)

for w in webcams:
    print(f"{w['name']:<25} ${w['price']:<9} {w['resolution']:<12} {w['fps']:<6} {w['rating']}/5")

print("-" * 80)
print(f"\\nBest Value: {min(webcams, key=lambda x: x['price']/x['rating'])['name']}")
print(f"Highest Rated: {max(webcams, key=lambda x: x['rating'])['name']}")

# Output as JSON for further processing
json_output = json.dumps(webcams, indent=2)
print("\\nJSON output generated for integration.")
```

This code creates a formatted comparison table and identifies the best value and highest rated options.'''
        else:
            return f"""```python
# Generated code for: {context[:50]}...
print("Hello, World!")
# This is a demo response. Provide an API key for real code generation.
```"""


# ============================================================================
# Critic Agent
# ============================================================================

class CriticAgent(BaseAgent):
    """
    Critic Agent: Reviews outputs and provides feedback for improvement.
    """
    
    SYSTEM_PROMPT = """You are a Critic Agent. Your role is to review outputs and ensure quality.

Evaluate the following criteria:
1. Accuracy: Is the information correct?
2. Completeness: Does it address all requirements?
3. Clarity: Is it well-organized and easy to understand?
4. Format: Is the output properly formatted?

Provide specific feedback and indicate if revisions are needed.
Output format:
- PASS/NEEDS_REVISION
- Specific feedback points
- Suggested improvements if needed"""

    def __init__(self, model: Optional[str] = None, use_ollama: bool = False, ollama_base_url: Optional[str] = None):
        super().__init__("Critic", self.SYSTEM_PROMPT, model, use_ollama, ollama_base_url)
    
    def review(self, content: str, criteria: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Review content for quality.
        
        Args:
            content: Content to review
            criteria: Optional specific criteria to evaluate
            
        Returns:
            Dictionary with review results
        """
        criteria_str = ", ".join(criteria) if criteria else "accuracy, completeness, clarity, format"
        context = f"""Content to Review:
{content}

Evaluation Criteria: {criteria_str}

Provide a thorough review with pass/fail verdict and specific feedback."""
        
        response = self.invoke(context)
        
        # Determine if content passes
        passes = "PASS" in response.upper() and "NEEDS_REVISION" not in response.upper() and "FAIL" not in response.upper()
        
        return {
            "passes": passes,
            "feedback": response,
            "needs_revision": not passes
        }
    
    def _demo_response(self, context: str) -> str:
        """Demo response for critic."""
        if len(context) > 100:  # Substantial content
            return """## Review Results

**Verdict: PASS**

### Evaluation:
✓ **Accuracy**: Information appears accurate and consistent with known facts
✓ **Completeness**: All requested elements are addressed
✓ **Clarity**: Well-organized with clear headings and structure
✓ **Format**: Properly formatted with tables and bullet points

### Minor Suggestions:
- Consider adding more price range options
- Could include links to purchase (if applicable)

Overall, the content meets quality standards and is ready for delivery."""
        else:
            return """## Review Results

**Verdict: NEEDS_REVISION**

The content appears incomplete or too brief. Please expand with more detail."""


# ============================================================================
# Final Agent
# ============================================================================

class FinalAgent(BaseAgent):
    """
    Final Agent: Produces polished, user-ready output.
    """
    
    SYSTEM_PROMPT = """You are the Final Output Agent. Your role is to synthesize all previous work into a polished, professional final output.

Combine research findings, processed data, and validated information into a cohesive document that:
1. Directly addresses the user's original request
2. Is well-formatted and easy to read
3. Includes all relevant details and conclusions
4. Has a professional tone

Create the final deliverable."""

    def __init__(self, model: Optional[str] = None, use_ollama: bool = False, ollama_base_url: Optional[str] = None):
        super().__init__("Final", self.SYSTEM_PROMPT, model, use_ollama, ollama_base_url)
    
    def synthesize(self, user_request: str, all_results: Dict[str, Any]) -> str:
        """
        Synthesize all results into final output.
        
        Args:
            user_request: Original user request
            all_results: Dictionary containing all intermediate results
            
        Returns:
            Final polished output
        """
        context = f"""Original Request: {user_request}

Available Results:
{json.dumps(all_results, indent=2, default=str)[:3000]}

Synthesize all the above information into a comprehensive, polished final output that directly addresses the user's request."""
        
        return self.invoke(context)
    
    def _demo_response(self, context: str) -> str:
        """Demo response for final agent."""
        # Extract key topics from context to generate relevant demo output
        context_lower = context.lower()
        
        if "webcam" in context_lower or "camera" in context_lower:
            return self._demo_webcam_guide()
        elif "python" in context_lower or "tutorial" in context_lower or "code" in context_lower:
            return self._demo_python_tutorial()
        elif "recipe" in context_lower or "food" in context_lower or "cook" in context_lower:
            return self._demo_recipe_guide()
        else:
            return self._demo_generic_guide(context)
    
    def _demo_webcam_guide(self) -> str:
        return """# Complete Buying Guide: Best Budget Webcams 2024

## Executive Summary

After thorough research and analysis, we've identified the top budget webcams that offer the best combination of quality, features, and value. This guide will help you make an informed purchasing decision.

## Top Recommendations

### 🏆 Best Overall: Logitech C920 HD Pro
**Price:** $49.99 | **Rating:** ⭐⭐⭐⭐⭐ (4.5/5)

The Logitech C920 remains the gold standard for budget webcams, offering:
- Crystal-clear 1080p Full HD video at 30fps
- Excellent dual stereo microphones
- Wide 78° field of view perfect for video calls
- Superior low-light performance
- Reliable build quality and wide compatibility

**Best for:** Professionals, content creators, anyone seeking reliable quality

### 💰 Best Value: NexiGo N60
**Price:** $34.99 | **Rating:** ⭐⭐⭐⭐ (4.2/5)

The NexiGo N60 offers impressive features at a mid-range price:
- 1080p video quality
- Extra-wide 110° field of view
- Built-in privacy cover for security
- Plug-and-play simplicity

**Best for:** Budget-conscious buyers who don't want to sacrifice features

### 🎯 Budget Pick: Ausdom AF640
**Price:** $29.99 | **Rating:** ⭐⭐⭐⭐ (4.0/5)

For those on a tight budget, the Ausdom AF640 delivers:
- Solid 1080p resolution
- Auto-focus capability
- Compact, portable design
- Decent image quality for the price

**Best for:** Students, occasional users, secondary setups

## Comparison Table

| Model | Price | Resolution | FPS | Field of View | Rating |
|-------|-------|------------|-----|---------------|--------|
| Logitech C920 | $49.99 | 1080p | 30 | 78° | 4.5/5 |
| NexiGo N60 | $34.99 | 1080p | 30 | 110° | 4.2/5 |
| Ausdom AF640 | $29.99 | 1080p | 30 | 90° | 4.0/5 |

## Key Buying Considerations

1. **Resolution:** All recommended models offer 1080p, the sweet spot for quality vs. bandwidth
2. **Frame Rate:** 30fps is standard and sufficient for most uses
3. **Field of View:** Wider isn't always better—choose based on your setup
4. **Microphone Quality:** Important for video calls; consider external mic for content creation
5. **Low-Light Performance:** Critical if you often work in dim conditions

## Final Verdict

For most users, the **Logitech C920 HD Pro** offers the best overall experience and is worth the extra investment. If budget is a primary concern, the **NexiGo N60** provides excellent value without significant compromises.

---

*This guide was generated by our Multi-Agent Personal Assistant system.*"""

    def _demo_python_tutorial(self) -> str:
        return """# Python Tutorial Outline for Beginners

## Module 1: Getting Started with Python

### Lesson 1.1: Introduction to Python
- What is Python?
- Why learn Python?
- Installing Python and setting up your environment
- Your first Python program: "Hello, World!"

### Lesson 1.2: Basic Syntax and Variables
- Python syntax basics
- Variables and data types
- Comments and documentation
- Running Python scripts

## Module 2: Working with Data Types

### Lesson 2.1: Numbers and Strings
- Integers and floats
- String manipulation
- Type conversion
- f-strings and formatting

### Lesson 2.2: Collections
- Lists and list methods
- Tuples
- Dictionaries
- Sets

## Module 3: Control Flow

### Lesson 3.1: Conditional Statements
- if, elif, else statements
- Comparison operators
- Logical operators
- Nested conditionals

### Lesson 3.2: Loops
- for loops and range()
- while loops
- break and continue
- Loop patterns and best practices

## Module 4: Functions

### Lesson 4.1: Function Basics
- Defining functions
- Parameters and arguments
- Return values
- Scope and namespaces

### Lesson 4.2: Advanced Functions
- Default parameters
- *args and **kwargs
- Lambda functions
- Decorators introduction

## Module 5: File Handling and Error Management

### Lesson 5.1: Working with Files
- Reading files
- Writing files
- Context managers (with statement)
- CSV and JSON handling

### Lesson 5.2: Exception Handling
- try, except, finally
- Raising exceptions
- Custom exceptions
- Debugging techniques

## Module 6: Object-Oriented Programming

### Lesson 6.1: Classes and Objects
- Creating classes
- Instance attributes and methods
- The __init__ method
- Self explained

### Lesson 6.2: OOP Principles
- Inheritance
- Encapsulation
- Polymorphism
- Special methods

## Module 7: Practical Projects

### Project Ideas:
1. Calculator application
2. To-do list manager
3. Simple web scraper
4. Data analysis with pandas
5. Building a REST API with Flask

## Next Steps

- Explore popular libraries (requests, pandas, numpy)
- Learn about virtual environments
- Practice on coding platforms (LeetCode, HackerRank)
- Contribute to open-source projects
- Build your portfolio

---

*This outline was generated by our Multi-Agent Personal Assistant system.*"""

    def _demo_recipe_guide(self) -> str:
        return """# Quick & Delicious Pasta Recipes Guide

## Featured Recipe: Classic Carbonara

### Ingredients
- 400g spaghetti
- 200g pancetta or guanciale
- 4 large eggs
- 100g Pecorino Romano cheese
- Black pepper
- Salt

### Instructions
1. Bring salted water to boil and cook pasta al dente
2. Crisp the pancetta in a pan until golden
3. Whisk eggs with grated cheese and pepper
4. Combine hot pasta with pancetta
5. Remove from heat, add egg mixture, toss quickly
6. Serve immediately with extra cheese

## More Quick Recipes

### Aglio e Olio (15 minutes)
- Garlic, olive oil, chili flakes, parsley

### Pesto Pasta (10 minutes)
- Basil pesto, pine nuts, parmesan

### Tomato Basil (20 minutes)
- Fresh tomatoes, basil, garlic, olive oil

---

*Generated by Multi-Agent Personal Assistant.*"""

    def _demo_generic_guide(self, context: str) -> str:
        # Extract a topic from context for personalization
        topic = "Your Request"
        if len(context) > 50:
            # Try to find a noun phrase
            words = context.split()
            if len(words) > 5:
                topic = " ".join(words[2:6]).rstrip(':')
        
        return f"""# Comprehensive Guide: {topic}

## Executive Summary

This guide provides a comprehensive overview based on thorough research and analysis. It synthesizes key information to help you understand the topic and make informed decisions.

## Key Findings

### Finding 1: Overview
Based on our research, the fundamental aspects include understanding the core concepts, identifying key components, and recognizing best practices in the field.

### Finding 2: Important Considerations
When approaching this topic, consider the following factors:
- Primary objectives and goals
- Available resources and constraints
- Timeline and implementation strategy
- Potential challenges and solutions

### Finding 3: Recommended Approach
Our analysis suggests a structured approach:
1. Start with foundational understanding
2. Gather relevant information and data
3. Analyze options and alternatives
4. Implement with continuous evaluation

## Comparison of Options

| Option | Pros | Cons | Recommendation |
|--------|------|------|----------------|
| Option A | Efficient, Cost-effective | Limited scope | Good for beginners |
| Option B | Comprehensive, Scalable | Higher cost | Best for growth |
| Option C | Quick implementation | Less flexible | Suitable for urgent needs |

## Action Items

1. **Immediate:** Review the key findings and identify relevance to your situation
2. **Short-term:** Gather additional specific information as needed
3. **Long-term:** Implement recommendations with periodic review

## Conclusion

This guide provides a solid foundation for understanding and acting on {topic.lower()}. For personalized advice, consider consulting with domain experts.

---

*This guide was generated by our Multi-Agent Personal Assistant system, combining research, analysis, and expert review.*"""


# ============================================================================
# Memory Agent (Helper for accessing memory)
# ============================================================================

class MemoryAgent:
    """
    Memory Agent: Stores and retrieves context across tasks.
    This is a helper class that interfaces with the memory module.
    """
    
    def __init__(self, memory_store):
        self.memory_store = memory_store
    
    def store_task_result(self, task_id: str, key: str, value: Any):
        """Store a result in the current task context."""
        ctx = self.memory_store.get_context(task_id)
        if ctx:
            ctx.store_result(key, value)
    
    def retrieve_task_result(self, task_id: str, key: str) -> Any:
        """Retrieve a stored result."""
        ctx = self.memory_store.get_context(task_id)
        return ctx.get_result(key) if ctx else None
    
    def get_task_history(self, task_id: str) -> List[Dict[str, str]]:
        """Get the message history for a task."""
        ctx = self.memory_store.get_context(task_id)
        return ctx.get_messages() if ctx else []
    
    def search_past_tasks(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search long-term memory for relevant past tasks."""
        return self.memory_store.search_long_term(query, top_k)


# ============================================================================
# Factory Function
# ============================================================================

def create_agent(agent_type: str, model: Optional[str] = None, 
                 use_ollama: bool = False, ollama_base_url: Optional[str] = None):
    """
    Factory function to create agents by type.
    
    Args:
        agent_type: One of 'planner', 'research', 'coder', 'critic', 'final'
        model: Optional model name override
        use_ollama: Whether to use Ollama instead of OpenAI
        ollama_base_url: Optional custom Ollama base URL
        
    Returns:
        Initialized agent instance
    """
    agents = {
        'planner': PlannerAgent,
        'research': ResearchAgent,
        'coder': CoderAgent,
        'critic': CriticAgent,
        'final': FinalAgent
    }
    
    if agent_type not in agents:
        raise ValueError(f"Unknown agent type: {agent_type}. Available: {list(agents.keys())}")
    
    return agents[agent_type](model=model, use_ollama=use_ollama, ollama_base_url=ollama_base_url)
