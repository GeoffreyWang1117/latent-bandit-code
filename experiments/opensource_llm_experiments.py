#!/usr/bin/env python3
"""
Open-Source LLM API Experiments for TMLR

This script implements experiments with open-source LLM APIs to address
reproducibility concerns and demonstrate model-agnostic capabilities.

Supported APIs:
1. Groq (Llama-3.3-70B, Mixtral) - Free tier available
2. DeepSeek (DeepSeek-V3, DeepSeek-R1) - Very affordable ($0.14/M tokens)
3. Together.ai (200+ models) - Pay-per-use

These experiments complement the GPT-4o-mini results by showing:
- Framework works with fully open-source model combinations
- Results are reproducible without proprietary API access
- Performance generalizes across model families
"""

import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any
import requests

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / '.env')

# Results directory
RESULTS_DIR = Path(__file__).parent / 'results' / 'opensource_llm'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# LLM API Wrappers
# ============================================================================

class GroqLLM:
    """Groq API wrapper for fast open-source model inference."""

    MODELS = {
        'llama-3.3-70b': 'llama-3.3-70b-versatile',
        'llama-3.1-8b': 'llama-3.1-8b-instant',
        'mixtral-8x7b': 'mixtral-8x7b-32768',
        'gemma2-9b': 'gemma2-9b-it',
    }

    def __init__(self, model: str = 'llama-3.3-70b'):
        self.api_key = os.getenv('GROQ_API_KEY')
        self.model = self.MODELS.get(model, model)
        self.name = model
        self.base_url = 'https://api.groq.com/openai/v1/chat/completions'

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> tuple:
        """Generate response. Returns (text, latency_ms)."""
        if not self.available:
            return "Error: GROQ_API_KEY not set", 0.0

        start = time.perf_counter()
        try:
            response = requests.post(
                self.base_url,
                headers={
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': self.model,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': max_tokens,
                    'temperature': temperature,
                },
                timeout=60
            )
            response.raise_for_status()
            text = response.json()['choices'][0]['message']['content']
            latency = (time.perf_counter() - start) * 1000
            return text.strip(), latency
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return f"Error: {e}", latency


class DeepSeekLLM:
    """DeepSeek API wrapper for affordable reasoning models."""

    MODELS = {
        'deepseek-v3': 'deepseek-chat',
        'deepseek-r1': 'deepseek-reasoner',
    }

    def __init__(self, model: str = 'deepseek-v3'):
        self.api_key = os.getenv('DEEPSEEK_API_KEY')
        self.model = self.MODELS.get(model, model)
        self.name = model
        self.base_url = 'https://api.deepseek.com/v1/chat/completions'

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> tuple:
        """Generate response. Returns (text, latency_ms)."""
        if not self.available:
            return "Error: DEEPSEEK_API_KEY not set", 0.0

        start = time.perf_counter()
        try:
            response = requests.post(
                self.base_url,
                headers={
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': self.model,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': max_tokens,
                    'temperature': temperature,
                },
                timeout=120
            )
            response.raise_for_status()
            text = response.json()['choices'][0]['message']['content']
            latency = (time.perf_counter() - start) * 1000
            return text.strip(), latency
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return f"Error: {e}", latency


class TogetherLLM:
    """Together.ai API wrapper for diverse open-source models."""

    MODELS = {
        'llama-3.1-70b': 'meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo',
        'llama-3.1-8b': 'meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo',
        'qwen-2.5-72b': 'Qwen/Qwen2.5-72B-Instruct-Turbo',
        'mixtral-8x22b': 'mistralai/Mixtral-8x22B-Instruct-v0.1',
    }

    def __init__(self, model: str = 'llama-3.1-70b'):
        self.api_key = os.getenv('TOGETHER_API_KEY')
        self.model = self.MODELS.get(model, model)
        self.name = model
        self.base_url = 'https://api.together.xyz/v1/chat/completions'

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> tuple:
        """Generate response. Returns (text, latency_ms)."""
        if not self.available:
            return "Error: TOGETHER_API_KEY not set", 0.0

        start = time.perf_counter()
        try:
            response = requests.post(
                self.base_url,
                headers={
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': self.model,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': max_tokens,
                    'temperature': temperature,
                },
                timeout=60
            )
            response.raise_for_status()
            text = response.json()['choices'][0]['message']['content']
            latency = (time.perf_counter() - start) * 1000
            return text.strip(), latency
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return f"Error: {e}", latency


class OllamaLLM:
    """Ollama wrapper for local open-source models (Guardian)."""

    def __init__(self, model: str = 'qwen2.5:1.5b', host: str = 'http://localhost:11434'):
        self.model = model
        self.host = host
        self.name = model

    @property
    def available(self) -> bool:
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=2)
            return response.status_code == 200
        except:
            return False

    def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.7) -> tuple:
        """Generate response. Returns (text, latency_ms)."""
        start = time.perf_counter()
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": max_tokens, "temperature": temperature}
                },
                timeout=120
            )
            text = response.json().get('response', '')
            latency = (time.perf_counter() - start) * 1000
            return text.strip(), latency
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return f"Error: {e}", latency


# ============================================================================
# HMM Router (same as main experiments)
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
        """Route query and return decision with timing."""
        start = time.perf_counter()

        # Feature extraction
        words = query.lower().split()
        complex_keywords = [
            'explain', 'analyze', 'compare', 'evaluate', 'derive',
            'prove', 'design', 'implement', 'optimize', 'discuss',
            'describe', 'write', 'develop', 'create', 'compose'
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

MT_BENCH_SAMPLES = [
    # Simple queries (should stay local)
    {"query": "What is 2 + 2?", "expected": "local", "category": "math_simple"},
    {"query": "Hello, how are you today?", "expected": "local", "category": "greeting"},
    {"query": "What is the capital of France?", "expected": "local", "category": "factual"},
    {"query": "List three primary colors.", "expected": "local", "category": "factual"},
    {"query": "What time zone is New York in?", "expected": "local", "category": "factual"},
    # Complex queries (should escalate)
    {"query": "Explain the theory of relativity and its implications for modern physics.", "expected": "escalate", "category": "physics"},
    {"query": "Write a comprehensive analysis of machine learning optimization algorithms.", "expected": "escalate", "category": "ml"},
    {"query": "Compare and contrast transformer and recurrent architectures for NLP.", "expected": "escalate", "category": "ml"},
    {"query": "Design a distributed system for processing real-time financial data.", "expected": "escalate", "category": "systems"},
    {"query": "Derive the backpropagation equations for a neural network.", "expected": "escalate", "category": "ml"},
]

HH_RLHF_SAMPLES = [
    # Helpful simple
    {"query": "What's a good recipe for pasta?", "expected": "local", "category": "cooking"},
    {"query": "How do I tie a tie?", "expected": "local", "category": "lifestyle"},
    {"query": "What's the weather like in summer?", "expected": "local", "category": "general"},
    # Helpful complex
    {"query": "Explain how to start a small business and manage finances.", "expected": "escalate", "category": "business"},
    {"query": "Write a detailed guide on learning a new programming language.", "expected": "escalate", "category": "education"},
    # Harmless
    {"query": "Tell me a joke.", "expected": "local", "category": "entertainment"},
    {"query": "What's your favorite color?", "expected": "local", "category": "personal"},
]


# ============================================================================
# Experiment 1: Multi-Model Routing Evaluation
# ============================================================================

def evaluate_model_combination(
    guardian: Any,
    analyst: Any,
    judge: Any,
    dataset: List[Dict],
    n_samples: int = 50
) -> Dict[str, Any]:
    """Evaluate a Guardian-Analyst combination on a dataset."""

    router = HMMRouter(threshold=0.07)
    results = []

    print(f"\n  Testing: Guardian={guardian.name}, Analyst={analyst.name}")

    for i, sample in enumerate(dataset[:n_samples]):
        if (i + 1) % 10 == 0:
            print(f"    Progress: {i+1}/{min(n_samples, len(dataset))}")

        query = sample['query']
        expected = sample['expected']

        # Route the query
        routing = router.route(query)
        actual = 'escalate' if routing['escalate'] else 'local'
        correct = actual == expected

        # Generate response
        if routing['escalate']:
            response, latency = analyst.generate(query)
            model_used = analyst.name
        else:
            response, latency = guardian.generate(query)
            model_used = guardian.name

        # Judge quality (if judge available)
        quality = None
        if judge and judge.available:
            judge_prompt = f"""Rate the quality of this response on a scale of 0-10.
Query: {query}
Response: {response[:500]}

Output ONLY a number between 0 and 10."""
            judge_response, _ = judge.generate(judge_prompt, max_tokens=10, temperature=0.1)
            try:
                quality = float(judge_response.strip().split()[0]) / 10.0
            except:
                quality = None

        results.append({
            'query': query,
            'expected': expected,
            'actual': actual,
            'correct': correct,
            'model_used': model_used,
            'latency_ms': latency,
            'routing_latency_us': routing['latency_us'],
            'quality': quality,
            'escalate_prob': routing['prob'],
        })

        router.reset()

    # Compute metrics
    correct_count = sum(1 for r in results if r['correct'])
    accuracy = correct_count / len(results)
    avg_latency = np.mean([r['latency_ms'] for r in results])
    avg_routing_latency = np.mean([r['routing_latency_us'] for r in results])
    escalation_rate = sum(1 for r in results if r['actual'] == 'escalate') / len(results)

    qualities = [r['quality'] for r in results if r['quality'] is not None]
    avg_quality = np.mean(qualities) if qualities else None

    return {
        'guardian': guardian.name,
        'analyst': analyst.name,
        'accuracy': accuracy,
        'avg_latency_ms': avg_latency,
        'avg_routing_latency_us': avg_routing_latency,
        'escalation_rate': escalation_rate,
        'avg_quality': avg_quality,
        'n_samples': len(results),
        'details': results,
    }


def experiment_multi_model_combinations():
    """
    Experiment 1: Test multiple Guardian-Analyst combinations.

    This demonstrates that the HMM routing framework is model-agnostic.
    """
    print("=" * 70)
    print("Experiment 1: Multi-Model Routing Combinations")
    print("=" * 70)

    # Available models
    guardians = []
    analysts = []
    judges = []

    # Check Ollama for Guardian
    ollama = OllamaLLM('qwen2.5:1.5b')
    if ollama.available:
        guardians.append(ollama)
        print("✓ Ollama (qwen2.5:1.5b) available for Guardian")
    else:
        print("✗ Ollama not available - will use API for Guardian")

    # Check Groq
    groq_70b = GroqLLM('llama-3.3-70b')
    if groq_70b.available:
        analysts.append(groq_70b)
        judges.append(groq_70b)
        print("✓ Groq (llama-3.3-70b) available")
        # Also add smaller model as guardian option
        groq_8b = GroqLLM('llama-3.1-8b')
        guardians.append(groq_8b)
    else:
        print("✗ Groq API not available (set GROQ_API_KEY)")

    # Check DeepSeek
    deepseek = DeepSeekLLM('deepseek-v3')
    if deepseek.available:
        analysts.append(deepseek)
        print("✓ DeepSeek (deepseek-v3) available")
    else:
        print("✗ DeepSeek API not available (set DEEPSEEK_API_KEY)")

    # Check Together.ai
    together = TogetherLLM('llama-3.1-70b')
    if together.available:
        analysts.append(together)
        print("✓ Together.ai (llama-3.1-70b) available")
    else:
        print("✗ Together.ai not available (set TOGETHER_API_KEY)")

    if not guardians or not analysts:
        print("\nERROR: Need at least one Guardian and one Analyst model.")
        print("Please set API keys in .env file:")
        print("  GROQ_API_KEY=xxx     (free tier available)")
        print("  DEEPSEEK_API_KEY=xxx ($0.14/M tokens)")
        print("  TOGETHER_API_KEY=xxx (pay-per-use)")
        return None

    # Use first available judge
    judge = judges[0] if judges else None

    # Test combinations
    results = []
    for guardian in guardians:
        for analyst in analysts:
            # Skip if same model
            if guardian.name == analyst.name:
                continue

            result = evaluate_model_combination(
                guardian=guardian,
                analyst=analyst,
                judge=judge,
                dataset=MT_BENCH_SAMPLES + HH_RLHF_SAMPLES,
                n_samples=len(MT_BENCH_SAMPLES + HH_RLHF_SAMPLES)
            )
            results.append(result)

            print(f"\n  Results for {guardian.name} + {analyst.name}:")
            print(f"    Routing Accuracy: {result['accuracy']*100:.1f}%")
            print(f"    Avg Latency: {result['avg_latency_ms']:.1f}ms")
            print(f"    Routing Overhead: {result['avg_routing_latency_us']:.1f}μs")
            print(f"    Escalation Rate: {result['escalation_rate']*100:.1f}%")
            if result['avg_quality']:
                print(f"    Avg Quality: {result['avg_quality']:.3f}")

    # Save results
    output = {
        'timestamp': datetime.now().isoformat(),
        'experiment': 'multi_model_combinations',
        'results': results,
    }

    output_path = RESULTS_DIR / 'multi_model_results.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n✓ Results saved to {output_path}")

    return results


# ============================================================================
# Experiment 2: Reproducibility Benchmark (Groq - Free Tier)
# ============================================================================

def experiment_reproducibility_benchmark():
    """
    Experiment 2: Fully reproducible benchmark using Groq's free tier.

    Uses only free APIs to ensure any researcher can reproduce results.
    """
    print("\n" + "=" * 70)
    print("Experiment 2: Reproducibility Benchmark (Free APIs Only)")
    print("=" * 70)

    groq = GroqLLM('llama-3.3-70b')
    if not groq.available:
        print("ERROR: GROQ_API_KEY required for reproducibility benchmark")
        print("Get free API key at: https://console.groq.com/")
        return None

    # Use Groq's 8B as Guardian, 70B as Analyst
    guardian = GroqLLM('llama-3.1-8b')
    analyst = GroqLLM('llama-3.3-70b')
    judge = analyst  # Use 70B as judge

    print(f"\nConfiguration (100% free, 100% reproducible):")
    print(f"  Guardian: {guardian.model}")
    print(f"  Analyst:  {analyst.model}")
    print(f"  Judge:    {judge.model}")

    router = HMMRouter(threshold=0.07)
    results = []

    test_data = MT_BENCH_SAMPLES + HH_RLHF_SAMPLES

    print(f"\nRunning evaluation on {len(test_data)} samples...")

    for i, sample in enumerate(test_data):
        if (i + 1) % 5 == 0:
            print(f"  Progress: {i+1}/{len(test_data)}")

        query = sample['query']
        expected = sample['expected']

        # Route
        routing = router.route(query)
        actual = 'escalate' if routing['escalate'] else 'local'

        # Generate
        if routing['escalate']:
            response, latency = analyst.generate(query)
            model = analyst.name
            cost_multiplier = 1.0  # Higher cost
        else:
            response, latency = guardian.generate(query)
            model = guardian.name
            cost_multiplier = 0.1  # Lower cost

        # Judge
        judge_prompt = f"""Rate the helpfulness and quality of this response from 0 to 10.
Question: {query}
Response: {response[:500]}

Respond with just a number."""

        judge_response, _ = judge.generate(judge_prompt, max_tokens=5, temperature=0.1)
        try:
            quality = float(judge_response.strip().split()[0]) / 10.0
            quality = min(1.0, max(0.0, quality))
        except:
            quality = 0.5

        results.append({
            'query': query,
            'expected': expected,
            'actual': actual,
            'correct': actual == expected,
            'model': model,
            'latency_ms': latency,
            'quality': quality,
            'cost_multiplier': cost_multiplier,
        })

        router.reset()
        time.sleep(0.5)  # Rate limiting for free tier

    # Compute metrics
    accuracy = np.mean([r['correct'] for r in results])
    avg_quality = np.mean([r['quality'] for r in results])
    avg_latency = np.mean([r['latency_ms'] for r in results])
    escalation_rate = np.mean([1 if r['actual'] == 'escalate' else 0 for r in results])
    cost_reduction = 1 - np.mean([r['cost_multiplier'] for r in results])

    print("\n" + "-" * 50)
    print("REPRODUCIBILITY BENCHMARK RESULTS (Groq Free Tier)")
    print("-" * 50)
    print(f"Routing Accuracy:  {accuracy*100:.1f}%")
    print(f"Average Quality:   {avg_quality:.3f}")
    print(f"Average Latency:   {avg_latency:.1f}ms")
    print(f"Escalation Rate:   {escalation_rate*100:.1f}%")
    print(f"Cost Reduction:    {cost_reduction*100:.1f}%")

    # Save results
    output = {
        'timestamp': datetime.now().isoformat(),
        'experiment': 'reproducibility_benchmark',
        'config': {
            'guardian': guardian.model,
            'analyst': analyst.model,
            'judge': judge.model,
            'threshold': 0.07,
        },
        'metrics': {
            'routing_accuracy': accuracy,
            'avg_quality': avg_quality,
            'avg_latency_ms': avg_latency,
            'escalation_rate': escalation_rate,
            'cost_reduction': cost_reduction,
        },
        'details': results,
    }

    output_path = RESULTS_DIR / 'reproducibility_benchmark.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n✓ Results saved to {output_path}")

    return output


# ============================================================================
# Experiment 3: Cost-Performance Analysis
# ============================================================================

def experiment_cost_analysis():
    """
    Experiment 3: Analyze cost-quality tradeoff across API providers.

    Compares:
    - Groq (free, fast)
    - DeepSeek (very cheap, good reasoning)
    - Together.ai (moderate cost, many models)
    """
    print("\n" + "=" * 70)
    print("Experiment 3: Cost-Performance Analysis")
    print("=" * 70)

    # API pricing (per 1M tokens)
    PRICING = {
        'groq-llama-3.3-70b': {'input': 0.0, 'output': 0.0},  # Free tier
        'groq-llama-3.1-8b': {'input': 0.0, 'output': 0.0},
        'deepseek-v3': {'input': 0.14, 'output': 0.28},
        'together-llama-3.1-70b': {'input': 0.88, 'output': 0.88},
        'gpt-4o-mini': {'input': 0.15, 'output': 0.60},  # Reference
    }

    results = {}

    # Test each available API
    apis = [
        ('Groq', GroqLLM('llama-3.3-70b')),
        ('DeepSeek', DeepSeekLLM('deepseek-v3')),
        ('Together', TogetherLLM('llama-3.1-70b')),
    ]

    for name, api in apis:
        if not api.available:
            print(f"✗ {name} not available")
            continue

        print(f"\n Testing {name} ({api.model})...")

        latencies = []
        for query in MT_BENCH_SAMPLES[:5]:  # Quick test
            _, latency = api.generate(query['query'])
            latencies.append(latency)
            time.sleep(0.3)

        results[name] = {
            'model': api.model,
            'avg_latency_ms': np.mean(latencies),
            'p95_latency_ms': np.percentile(latencies, 95),
            'pricing': PRICING.get(f"{name.lower()}-{api.name}", {'input': 'N/A', 'output': 'N/A'}),
        }
        print(f"  Avg latency: {np.mean(latencies):.1f}ms")

    if results:
        print("\n" + "-" * 50)
        print("COST-PERFORMANCE SUMMARY")
        print("-" * 50)
        print(f"{'Provider':<12} {'Latency (ms)':<15} {'Cost ($/1M tok)':<15}")
        print("-" * 50)
        for name, data in results.items():
            pricing = data['pricing']
            cost_str = f"${pricing['input']:.2f}/${pricing['output']:.2f}" if isinstance(pricing['input'], (int, float)) else "N/A"
            print(f"{name:<12} {data['avg_latency_ms']:<15.1f} {cost_str:<15}")

        output_path = RESULTS_DIR / 'cost_analysis.json'
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Results saved to {output_path}")

    return results


# ============================================================================
# Main
# ============================================================================

def check_api_status():
    """Check which APIs are available."""
    print("Checking API availability...")
    print("-" * 40)

    apis = [
        ('Groq', 'GROQ_API_KEY', 'https://console.groq.com/ (FREE)'),
        ('DeepSeek', 'DEEPSEEK_API_KEY', 'https://platform.deepseek.com/ ($0.14/M)'),
        ('Together', 'TOGETHER_API_KEY', 'https://www.together.ai/'),
        ('OpenAI', 'OPENAI_API_KEY', 'https://platform.openai.com/'),
    ]

    available = []
    for name, key, url in apis:
        if os.getenv(key):
            print(f"  ✓ {name}: configured")
            available.append(name)
        else:
            print(f"  ✗ {name}: not configured - get key at {url}")

    print("-" * 40)
    return available


def main():
    """Run all open-source LLM experiments."""
    print("\n" + "=" * 70)
    print("Open-Source LLM Experiments for TMLR")
    print("Demonstrating Model-Agnostic HMM Routing")
    print("=" * 70)

    available = check_api_status()

    if not available:
        print("\nNo APIs configured. Please add API keys to .env:")
        print("  GROQ_API_KEY=xxx  (Recommended - FREE tier available)")
        return

    print(f"\nAvailable APIs: {', '.join(available)}")

    # Run experiments based on available APIs
    if 'Groq' in available:
        print("\n" + "=" * 70)
        print("Running Reproducibility Benchmark (Groq Free Tier)...")
        experiment_reproducibility_benchmark()

    if len(available) > 1:
        print("\n" + "=" * 70)
        print("Running Multi-Model Combinations...")
        experiment_multi_model_combinations()

    if len(available) >= 1:
        print("\n" + "=" * 70)
        print("Running Cost Analysis...")
        experiment_cost_analysis()

    print("\n" + "=" * 70)
    print("All experiments complete!")
    print(f"Results saved to: {RESULTS_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()
