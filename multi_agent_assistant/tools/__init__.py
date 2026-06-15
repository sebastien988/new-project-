"""
Multi-Agent Personal Assistant - Tools Module

This module provides reusable tools for agents:
- Web search simulation
- Python code execution
- File I/O operations
"""

import requests
import json
import subprocess
import tempfile
import os
from typing import Any, Dict, Optional


class WebSearchTool:
    """
    Tool for performing web searches.
    In production, integrate with real APIs like Serper, Bing, or Google Custom Search.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        # Simulated search results for demo purposes
        self.demo_mode = api_key is None
    
    def search(self, query: str, num_results: int = 5) -> list[Dict[str, Any]]:
        """
        Perform a web search and return results.
        
        Args:
            query: Search query string
            num_results: Number of results to return
            
        Returns:
            List of search result dictionaries with title, url, snippet
        """
        if self.demo_mode:
            return self._demo_search(query, num_results)
        
        # Production: Use Serper API or similar
        try:
            headers = {
                "X-API-Key": self.api_key,
                "Content-Type": "application/json"
            }
            payload = {"q": query, "num": num_results}
            response = requests.post(
                "https://google.serper.dev/search",
                headers=headers,
                json=payload,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            
            results = []
            for item in data.get("organic", [])[:num_results]:
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "snippet": item.get("snippet", "")
                })
            return results
        except Exception as e:
            return [{"error": f"Search failed: {str(e)}"}]
    
    def _demo_search(self, query: str, num_results: int) -> list[Dict[str, Any]]:
        """Return simulated search results for demo/testing."""
        demo_results = {
            "budget webcams": [
                {"title": "Best Budget Webcams 2024", "url": "https://example.com/webcams1", 
                 "snippet": "Top affordable webcams under $50 with HD quality"},
                {"title": "Logitech C920 Review", "url": "https://example.com/logitech-c920",
                 "snippet": "The Logitech C920 offers 1080p video at an affordable price"},
                {"title": "Cheap Webcam Comparison", "url": "https://example.com/compare",
                 "snippet": "Compare prices and features of budget-friendly webcams"},
            ],
            "python tutorials": [
                {"title": "Python Official Docs", "url": "https://docs.python.org",
                 "snippet": "Official Python documentation and tutorials"},
                {"title": "Learn Python", "url": "https://learnpython.org",
                 "snippet": "Interactive Python tutorials for beginners"},
            ]
        }
        
        # Fuzzy match or return generic results
        for key, results in demo_results.items():
            if key in query.lower():
                return results[:num_results]
        
        # Generic fallback
        return [
            {"title": f"Result {i+1} for '{query}'", 
             "url": f"https://example.com/result{i}",
             "snippet": f"This is a demo result for query: {query}"}
            for i in range(num_results)
        ]


class CodeExecutionTool:
    """
    Tool for executing Python code safely.
    """
    
    def __init__(self, timeout: int = 30):
        self.timeout = timeout
    
    def execute(self, code: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Execute Python code and return the result.
        
        Args:
            code: Python code to execute
            context: Optional dictionary of variables to inject
            
        Returns:
            Dictionary with 'output', 'error', and 'success' keys
        """
        # Create a temporary file for safe execution
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            if context:
                # Add context variables at the beginning
                context_code = "\n".join([f"{k} = {repr(v)}" for k, v in context.items()])
                f.write(context_code + "\n\n")
            f.write(code)
            temp_path = f.name
        
        try:
            result = subprocess.run(
                ["python", temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout
            )
            
            return {
                "success": result.returncode == 0,
                "output": result.stdout,
                "error": result.stderr,
                "return_code": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "output": "",
                "error": f"Code execution timed out after {self.timeout} seconds"
            }
        finally:
            os.unlink(temp_path)


class FileIOTool:
    """
    Tool for file read/write operations.
    """
    
    def __init__(self, base_dir: str = "/workspace"):
        self.base_dir = base_dir
    
    def write_file(self, filename: str, content: str) -> Dict[str, Any]:
        """
        Write content to a file.
        
        Args:
            filename: Name of the file (relative to base_dir)
            content: Content to write
            
        Returns:
            Status dictionary
        """
        filepath = os.path.join(self.base_dir, filename)
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w') as f:
                f.write(content)
            return {"success": True, "path": filepath, "message": f"Written to {filepath}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def read_file(self, filename: str) -> Dict[str, Any]:
        """
        Read content from a file.
        
        Args:
            filename: Name of the file (relative to base_dir)
            
        Returns:
            Dictionary with content or error
        """
        filepath = os.path.join(self.base_dir, filename)
        try:
            with open(filepath, 'r') as f:
                content = f.read()
            return {"success": True, "content": content, "path": filepath}
        except Exception as e:
            return {"success": False, "error": str(e)}


# Singleton instances for easy access
web_search = WebSearchTool()
code_executor = CodeExecutionTool()
file_io = FileIOTool()
