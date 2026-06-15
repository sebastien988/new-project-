#!/usr/bin/env python3
"""
Multi-Agent Personal Assistant - Main Entry Point

This script demonstrates the multi-agent system in action.
Run this file to execute the example workflow.

Usage:
    python run.py [--task "your task description"] [--ollama] [--model llama3.2]

Examples:
    # Use OpenAI (requires OPENAI_API_KEY)
    export OPENAI_API_KEY="sk-..."
    python run.py --task "Research budget webcams"

    # Use Ollama (requires Ollama running locally)
    python run.py --task "Research budget webcams" --ollama

    # Use Ollama with custom model and host
    export OLLAMA_HOST="http://localhost:11434"
    python run.py --task "Research budget webcams" --ollama --model llama3.2
"""

import argparse
import sys
import os

# Ensure the workspace is in the path
sys.path.insert(0, '/workspace')

from multi_agent_assistant.orchestration import create_orchestrator


def print_banner():
    """Print application banner."""
    print("""
╔═══════════════════════════════════════════════════════════╗
║     Multi-Agent Personal Assistant                        ║
║     Powered by LangGraph Orchestration                    ║
╚═══════════════════════════════════════════════════════════╝
    """)


def print_result(result: dict):
    """Format and print the result."""
    print("\n" + "=" * 70)
    print("📄 FINAL OUTPUT")
    print("=" * 70)
    
    output = result.get("final_output", "No output generated")
    print(output)
    
    print("\n" + "=" * 70)
    print("📊 TASK METADATA")
    print("=" * 70)
    print(f"Task ID:      {result.get('task_id')}")
    print(f"Request:      {result.get('user_request')}")
    print(f"Plan Steps:   {len(result.get('plan', []))}")
    print(f"Time Elapsed: {result.get('elapsed_time', 0):.2f} seconds")
    print(f"Messages:     {len(result.get('messages', []))}")
    
    if result.get("critic_feedback"):
        print("\n🔎 CRITIC FEEDBACK:")
        print("-" * 40)
        print(result["critic_feedback"][:500])
        if len(result["critic_feedback"]) > 500:
            print("... (truncated)")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent Personal Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --task "Research budget webcams and create a buying guide"
  python run.py --task "Write a Python script to analyze CSV data"
  python run.py  # Uses default example task
        """
    )
    
    parser.add_argument(
        "--task", "-t",
        type=str,
        default=None,
        help="The task/request for the agents to complete"
    )
    
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Disable detailed logging"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="LLM model to use (requires OPENAI_API_KEY)"
    )
    
    args = parser.parse_args()
    
    # Default task if none provided
    default_task = "Research the best budget webcams, compare them, and generate a buying guide."
    user_request = args.task or default_task
    
    # Print banner
    print_banner()
    
    # Check for API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("⚠️  WARNING: OPENAI_API_KEY not set. Running in DEMO mode with simulated responses.")
        print("   Set OPENAI_API_KEY environment variable to use real LLM calls.\n")
    else:
        print(f"✅ OpenAI API key detected. Using model: {args.model or 'gpt-4o-mini'}\n")
    
    # Create orchestrator
    orchestrator = create_orchestrator(
        enable_logging=not args.quiet,
        model=args.model
    )
    
    # Run the task
    try:
        result = orchestrator.run(user_request)
        
        # Print result
        print_result(result)
        
        # Save output to file
        output_file = f"/workspace/output_{result['task_id']}.md"
        with open(output_file, 'w') as f:
            f.write(f"# Task Output: {result['user_request']}\n\n")
            f.write(result['final_output'])
        
        print(f"\n💾 Output saved to: {output_file}")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
