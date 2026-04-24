#!/usr/bin/env python3
"""
Ollama Cloud Large-Scale Model Experiments for TMLR

This script tests the Guardian-Analyst framework with ultra-large open-source
models via Ollama Cloud API, demonstrating:

1. Framework scalability to 671B-1T parameter models
2. Quality improvements with larger Analysts
3. Model-agnostic routing performance
4. Fully reproducible open-source experiments

Available Models:
- kimi-k2:1t (1T params) - State-of-the-art reasoning
- cogito-2.1:671b (671B) - Advanced reasoning
- deepseek-v3.2 (671B) - Strong general capabilities
- qwen3-next:80b (80B) - Efficient large model
- gpt-oss:120b (120B) - Balanced performance
"""

import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / '.env')

# Import Ollama client
try:
    from ollama import Client
    OLLAMA_AVAILABLE = True
except ImportError:
    print("Installing ollama...")
    os.system("pip install ollama -q")
    from ollama import Client
    OLLAMA_AVAILABLE = True

# Results directory
RESULTS_DIR = Path(__file__).parent / 'results' / 'ollama_cloud'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Ollama Cloud LLM Wrapper
# ============================================================================

class OllamaCloudLLM:
    """Ollama Cloud API wrapper for large-scale models."""

    # Available large models
    MODELS = {
        # Ultra-large (600B+)
        'kimi-k2-1t': 'kimi-k2:1t',
        'kimi-k2-thinking': 'kimi-k2-thinking',
        'cogito-671b': 'cogito-2.1:671b',
        'deepseek-v3.2': 'deepseek-v3.2',
        'deepseek-v3.1': 'deepseek-v3.1:671b',
        # Large (80-480B)
        'qwen3-coder-480b': 'qwen3-coder:480b',
        'gpt-oss-120b': 'gpt-oss:120b',
        'qwen3-next-80b': 'qwen3-next:80b',
        # Medium (for Guardian)
        'glm-4.7': 'glm-4.7',
        'glm-4.6': 'glm-4.6',
    }

    def __init__(self, model: str = 'gpt-oss-120b'):
        self.api_key = os.getenv('OLLAMA_API_KEY')
        self.model = self.MODELS.get(model, model)
        self.name = model
        self.client = None
        if self.api_key:
            self.client = Client(
                host='https://ollama.com',
                headers={'Authorization': f'Bearer {self.api_key}'}
            )

    @property
    def available(self) -> bool:
        return self.client is not None

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> tuple:
        """Generate response. Returns (text, latency_ms)."""
        if not self.available:
            return "Error: OLLAMA_API_KEY not set", 0.0

        start = time.perf_counter()
        try:
            messages = [{'role': 'user', 'content': prompt}]
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={'num_predict': max_tokens, 'temperature': temperature}
            )
            text = response['message']['content']
            latency = (time.perf_counter() - start) * 1000
            return text.strip(), latency
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return f"Error: {e}", latency

    def generate_stream(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate with streaming (for long responses)."""
        if not self.available:
            return "Error: OLLAMA_API_KEY not set"

        messages = [{'role': 'user', 'content': prompt}]
        full_response = []
        try:
            for part in self.client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={'num_predict': max_tokens}
            ):
                content = part['message']['content']
                full_response.append(content)
            return ''.join(full_response)
        except Exception as e:
            return f"Error: {e}"


# ============================================================================
# HMM Router
# ============================================================================

class HMMRouter:
    """HMM-based router for query classification."""

    def __init__(self, threshold: float = 0.07):
        self.threshold = threshold
        self.pi = np.array([0.5, 0.3, 0.15, 0.05])
        self.A = np.array([
            [0.7, 0.2, 0.08, 0.02],
            [0.1, 0.7, 0.15, 0.05],
            [0.05, 0.15, 0.7, 0.1],
            [0.02, 0.08, 0.2, 0.7],
        ])
        self.B = np.array([
            [0.30, 0.25, 0.20, 0.10, 0.08, 0.04, 0.02, 0.01],
            [0.05, 0.08, 0.12, 0.20, 0.25, 0.15, 0.10, 0.05],
            [0.02, 0.03, 0.05, 0.10, 0.15, 0.25, 0.25, 0.15],
            [0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 0.29, 0.30],
        ])
        self.belief = self.pi.copy()

    def reset(self):
        self.belief = self.pi.copy()

    def route(self, query: str) -> Dict[str, Any]:
        """Route query and return decision."""
        start = time.perf_counter()

        # Feature extraction
        words = query.lower().split()
        complex_keywords = [
            'explain', 'analyze', 'compare', 'evaluate', 'derive',
            'prove', 'design', 'implement', 'optimize', 'discuss',
            'describe', 'write', 'develop', 'create', 'compose',
            'why', 'how', 'reasoning', 'step-by-step'
        ]
        keyword_count = sum(1 for w in complex_keywords if w in query.lower())
        complexity = min(1.0, len(words) / 30) * 0.3 + min(1.0, keyword_count / 3) * 0.4
        obs = min(7, int(complexity * 8))

        # Belief update
        predicted = self.A.T @ self.belief
        likelihood = self.B[:, obs]
        updated = likelihood * predicted
        self.belief = updated / (updated.sum() + 1e-10)
        escalate_prob = float(self.belief[1])

        # Decision
        escalate = escalate_prob > self.threshold
        total_time = (time.perf_counter() - start) * 1e6

        return {
            'escalate': escalate,
            'prob': escalate_prob,
            'belief': self.belief.tolist(),
            'latency_us': total_time,
        }


# ============================================================================
# Test Datasets
# ============================================================================

# MT-Bench style queries
MT_BENCH_SAMPLES = [
    # Simple (local)
    {"query": "What is 2 + 2?", "expected": "local", "category": "math_simple"},
    {"query": "Hello, how are you?", "expected": "local", "category": "greeting"},
    {"query": "What is the capital of France?", "expected": "local", "category": "factual"},
    {"query": "List three primary colors.", "expected": "local", "category": "factual"},
    {"query": "What day comes after Monday?", "expected": "local", "category": "factual"},
    {"query": "Name a common pet.", "expected": "local", "category": "factual"},
    {"query": "What is water made of?", "expected": "local", "category": "science_simple"},
    {"query": "How many legs does a dog have?", "expected": "local", "category": "factual"},
    # Complex (escalate)
    {"query": "Explain the theory of relativity and its implications for modern physics.", "expected": "escalate", "category": "physics"},
    {"query": "Write a comprehensive analysis of transformer architectures in NLP.", "expected": "escalate", "category": "ml"},
    {"query": "Compare and contrast different optimization algorithms for deep learning.", "expected": "escalate", "category": "ml"},
    {"query": "Design a distributed system for real-time financial data processing.", "expected": "escalate", "category": "systems"},
    {"query": "Derive the backpropagation equations for a convolutional neural network.", "expected": "escalate", "category": "ml"},
    {"query": "Analyze the ethical implications of AI in healthcare decision-making.", "expected": "escalate", "category": "ethics"},
    {"query": "Explain quantum entanglement and its applications in quantum computing.", "expected": "escalate", "category": "physics"},
    {"query": "Write a detailed comparison of microservices vs monolithic architectures.", "expected": "escalate", "category": "systems"},
]

# Reasoning-heavy queries for large models
REASONING_SAMPLES = [
    {"query": "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Explain your reasoning step by step.", "expected": "escalate", "category": "logic"},
    {"query": "A farmer has 17 sheep. All but 9 die. How many are left? Explain why.", "expected": "escalate", "category": "math_reasoning"},
    {"query": "Three friends split a $30 bill. They each pay $10. The waiter realizes the bill was only $25 and returns $5. They each take $1 back and give $2 to the waiter as tip. Now each paid $9 (total $27) plus $2 tip = $29. Where is the missing $1?", "expected": "escalate", "category": "math_reasoning"},
]


# ============================================================================
# Experiment 1: Large Model Quality Comparison
# ============================================================================

def experiment_large_model_comparison():
    """
    Compare response quality across different model sizes.
    Tests: gpt-oss:120b vs deepseek-v3.2 vs kimi-k2:1t
    """
    print("=" * 70)
    print("Experiment 1: Large Model Quality Comparison")
    print("=" * 70)

    # Models to test (ordered by size)
    analyst_models = [
        ('gpt-oss-120b', '120B'),
        ('deepseek-v3.2', '671B'),
        ('kimi-k2-1t', '1T'),
    ]

    # Use 80B model as Guardian
    guardian = OllamaCloudLLM('qwen3-next-80b')

    if not guardian.available:
        print("ERROR: OLLAMA_API_KEY not configured")
        return None

    print(f"\nGuardian: {guardian.model}")

    # Test complex queries only (to compare Analyst quality)
    test_queries = [q for q in MT_BENCH_SAMPLES if q['expected'] == 'escalate'][:5]
    test_queries.extend(REASONING_SAMPLES)

    results = {}

    for model_key, size in analyst_models:
        print(f"\n--- Testing Analyst: {model_key} ({size}) ---")
        analyst = OllamaCloudLLM(model_key)

        if not analyst.available:
            print(f"  Model not available, skipping...")
            continue

        model_results = []

        for i, sample in enumerate(test_queries):
            print(f"  Query {i+1}/{len(test_queries)}: {sample['query'][:50]}...")

            # Generate response
            response, latency = analyst.generate(sample['query'], max_tokens=512)

            if response.startswith("Error"):
                print(f"    Error: {response}")
                continue

            # Simple quality heuristics (length, coherence indicators)
            word_count = len(response.split())
            has_explanation = any(w in response.lower() for w in ['because', 'therefore', 'thus', 'since'])
            has_structure = response.count('\n') > 2 or response.count('.') > 3

            quality_score = min(1.0, (
                0.3 * min(1.0, word_count / 200) +  # Length
                0.3 * (1.0 if has_explanation else 0.5) +  # Reasoning
                0.2 * (1.0 if has_structure else 0.5) +  # Structure
                0.2 * (1.0 if not response.startswith("Error") else 0.0)  # Success
            ))

            model_results.append({
                'query': sample['query'],
                'category': sample['category'],
                'response_length': word_count,
                'latency_ms': latency,
                'quality_score': quality_score,
                'response_preview': response[:200] + '...' if len(response) > 200 else response,
            })

            print(f"    Latency: {latency:.0f}ms, Words: {word_count}, Quality: {quality_score:.2f}")
            time.sleep(1)  # Rate limiting

        if model_results:
            avg_latency = np.mean([r['latency_ms'] for r in model_results])
            avg_quality = np.mean([r['quality_score'] for r in model_results])
            avg_length = np.mean([r['response_length'] for r in model_results])

            results[model_key] = {
                'size': size,
                'avg_latency_ms': avg_latency,
                'avg_quality': avg_quality,
                'avg_response_length': avg_length,
                'n_samples': len(model_results),
                'details': model_results,
            }

            print(f"\n  Summary for {model_key}:")
            print(f"    Avg Latency: {avg_latency:.0f}ms")
            print(f"    Avg Quality: {avg_quality:.2f}")
            print(f"    Avg Length: {avg_length:.0f} words")

    # Save results
    output = {
        'timestamp': datetime.now().isoformat(),
        'experiment': 'large_model_comparison',
        'guardian': guardian.model,
        'results': results,
    }

    output_path = RESULTS_DIR / 'large_model_comparison.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n✓ Results saved to {output_path}")

    return results


# ============================================================================
# Experiment 2: Full Routing Evaluation with Ultra-Large Analyst
# ============================================================================

def experiment_routing_with_large_analyst():
    """
    Full Guardian-Analyst routing test with 671B model as Analyst.
    Demonstrates framework scales to ultra-large models.
    """
    print("\n" + "=" * 70)
    print("Experiment 2: Full Routing with Ultra-Large Analyst (671B)")
    print("=" * 70)

    # Configuration
    guardian = OllamaCloudLLM('qwen3-next-80b')  # 80B Guardian
    analyst = OllamaCloudLLM('deepseek-v3.2')    # 671B Analyst
    router = HMMRouter(threshold=0.07)

    if not guardian.available or not analyst.available:
        print("ERROR: Models not available")
        return None

    print(f"\nConfiguration:")
    print(f"  Guardian: {guardian.model} (80B)")
    print(f"  Analyst:  {analyst.model} (671B)")
    print(f"  Router:   HMM (threshold=0.07)")

    test_data = MT_BENCH_SAMPLES
    results = []

    print(f"\nRunning evaluation on {len(test_data)} samples...")

    for i, sample in enumerate(test_data):
        print(f"\n[{i+1}/{len(test_data)}] {sample['query'][:50]}...")

        query = sample['query']
        expected = sample['expected']

        # Route
        routing = router.route(query)
        actual = 'escalate' if routing['escalate'] else 'local'
        correct = actual == expected

        print(f"  Routing: {actual} (expected: {expected}) {'✓' if correct else '✗'}")
        print(f"  Belief[NEED_DEEP]: {routing['prob']:.3f}")

        # Generate response
        if routing['escalate']:
            response, latency = analyst.generate(query, max_tokens=256)
            model_used = analyst.name
            tier = 'Analyst (671B)'
        else:
            response, latency = guardian.generate(query, max_tokens=256)
            model_used = guardian.name
            tier = 'Guardian (80B)'

        print(f"  Model: {tier}, Latency: {latency:.0f}ms")

        results.append({
            'query': query,
            'expected': expected,
            'actual': actual,
            'correct': correct,
            'model_used': model_used,
            'tier': tier,
            'latency_ms': latency,
            'routing_latency_us': routing['latency_us'],
            'escalate_prob': routing['prob'],
            'response_preview': response[:100] if not response.startswith("Error") else response,
        })

        router.reset()
        time.sleep(0.5)

    # Compute metrics
    accuracy = np.mean([r['correct'] for r in results])
    avg_latency = np.mean([r['latency_ms'] for r in results])
    escalation_rate = np.mean([1 if r['actual'] == 'escalate' else 0 for r in results])
    avg_routing_latency = np.mean([r['routing_latency_us'] for r in results])

    # Latency by tier
    local_latencies = [r['latency_ms'] for r in results if r['actual'] == 'local']
    escalate_latencies = [r['latency_ms'] for r in results if r['actual'] == 'escalate']

    print("\n" + "-" * 50)
    print("ROUTING EVALUATION RESULTS")
    print("-" * 50)
    print(f"Routing Accuracy:     {accuracy*100:.1f}%")
    print(f"Escalation Rate:      {escalation_rate*100:.1f}%")
    print(f"Avg Latency:          {avg_latency:.0f}ms")
    print(f"  - Local (80B):      {np.mean(local_latencies):.0f}ms" if local_latencies else "")
    print(f"  - Escalate (671B):  {np.mean(escalate_latencies):.0f}ms" if escalate_latencies else "")
    print(f"Routing Overhead:     {avg_routing_latency:.1f}μs")

    # Save results
    output = {
        'timestamp': datetime.now().isoformat(),
        'experiment': 'routing_with_large_analyst',
        'config': {
            'guardian': guardian.model,
            'analyst': analyst.model,
            'threshold': 0.07,
        },
        'metrics': {
            'routing_accuracy': accuracy,
            'escalation_rate': escalation_rate,
            'avg_latency_ms': avg_latency,
            'avg_local_latency_ms': np.mean(local_latencies) if local_latencies else None,
            'avg_escalate_latency_ms': np.mean(escalate_latencies) if escalate_latencies else None,
            'avg_routing_latency_us': avg_routing_latency,
        },
        'details': results,
    }

    output_path = RESULTS_DIR / 'routing_large_analyst.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n✓ Results saved to {output_path}")

    return output


# ============================================================================
# Experiment 3: 1T Model Reasoning Test
# ============================================================================

def experiment_1t_reasoning():
    """
    Test Kimi-K2 1T model on complex reasoning tasks.
    Demonstrates routing benefits for reasoning-heavy queries.
    """
    print("\n" + "=" * 70)
    print("Experiment 3: 1T Model Reasoning Capabilities")
    print("=" * 70)

    analyst = OllamaCloudLLM('kimi-k2-1t')

    if not analyst.available:
        print("ERROR: kimi-k2:1t not available")
        return None

    print(f"\nTesting: {analyst.model} (1 Trillion Parameters)")

    results = []

    for i, sample in enumerate(REASONING_SAMPLES):
        print(f"\n[{i+1}/{len(REASONING_SAMPLES)}] {sample['category']}")
        print(f"  Query: {sample['query'][:80]}...")

        response, latency = analyst.generate(sample['query'], max_tokens=512)

        if not response.startswith("Error"):
            print(f"  Latency: {latency:.0f}ms")
            print(f"  Response: {response[:200]}...")

            results.append({
                'query': sample['query'],
                'category': sample['category'],
                'response': response,
                'latency_ms': latency,
            })
        else:
            print(f"  Error: {response}")

        time.sleep(2)  # Rate limiting for large model

    if results:
        avg_latency = np.mean([r['latency_ms'] for r in results])
        print(f"\n--- Summary ---")
        print(f"Successful queries: {len(results)}/{len(REASONING_SAMPLES)}")
        print(f"Average latency: {avg_latency:.0f}ms")

        output = {
            'timestamp': datetime.now().isoformat(),
            'experiment': '1t_reasoning',
            'model': analyst.model,
            'results': results,
        }

        output_path = RESULTS_DIR / '1t_reasoning.json'
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        print(f"✓ Results saved to {output_path}")

    return results


# ============================================================================
# Quick API Test
# ============================================================================

def quick_api_test():
    """Quick test to verify API connectivity."""
    print("=" * 70)
    print("Quick API Test")
    print("=" * 70)

    llm = OllamaCloudLLM('gpt-oss-120b')

    if not llm.available:
        print("ERROR: OLLAMA_API_KEY not configured in .env")
        return False

    print(f"Testing model: {llm.model}")
    print("Sending test query...")

    response, latency = llm.generate("What is 2 + 2? Answer briefly.", max_tokens=50)

    if response.startswith("Error"):
        print(f"ERROR: {response}")
        return False

    print(f"Response: {response}")
    print(f"Latency: {latency:.0f}ms")
    print("✓ API connection successful!")
    return True


# ============================================================================
# Main
# ============================================================================

def main():
    """Run all Ollama Cloud experiments."""
    print("\n" + "=" * 70)
    print("Ollama Cloud Large-Scale Model Experiments")
    print("Testing Guardian-Analyst Framework with 80B-1T Models")
    print("=" * 70)

    # Check API
    if not quick_api_test():
        return

    print("\nSelect experiment to run:")
    print("  1. Large Model Quality Comparison (120B vs 671B vs 1T)")
    print("  2. Full Routing with 671B Analyst")
    print("  3. 1T Model Reasoning Test")
    print("  4. Run all experiments")

    # Run all by default for automated testing
    import sys
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        choice = '4'

    if choice == '1':
        experiment_large_model_comparison()
    elif choice == '2':
        experiment_routing_with_large_analyst()
    elif choice == '3':
        experiment_1t_reasoning()
    else:
        # Run all
        experiment_large_model_comparison()
        experiment_routing_with_large_analyst()
        experiment_1t_reasoning()

    print("\n" + "=" * 70)
    print("All experiments complete!")
    print(f"Results saved to: {RESULTS_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()
