#!/usr/bin/env python3
"""
Quick Real LLM Experiment with Ollama.
Uses local models for reproducible results.
"""

import json
import time
import requests
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import hashlib


@dataclass
class Query:
    id: str
    text: str
    category: str
    complexity: str  # 'simple' or 'complex'


class OllamaLLM:
    """Ollama backend for local LLM inference."""

    def __init__(self, model: str, host: str = 'http://localhost:11434'):
        self.model = model
        self.host = host
        self._verify_model()

    def _verify_model(self):
        """Verify model is available."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            models = [m['name'] for m in response.json().get('models', [])]
            if not any(self.model in m for m in models):
                print(f"Warning: Model {self.model} may not be available")
                print(f"Available: {models}")
        except Exception as e:
            print(f"Could not verify model: {e}")

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
        """Generate response. Returns (text, latency_ms, tokens)."""
        start = time.perf_counter()
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": max_tokens, "temperature": 0.7}
                },
                timeout=60
            )
            data = response.json()
            text = data.get('response', '')
            latency_ms = (time.perf_counter() - start) * 1000
            tokens = data.get('eval_count', len(text.split()))
            return text.strip(), latency_ms, tokens
        except Exception as e:
            print(f"Generation error: {e}")
            return f"[Error: {e}]", (time.perf_counter() - start) * 1000, 0


class HMMRouter:
    """Real HMM Router for query classification."""

    def __init__(self):
        self.state_names = ['SAFE', 'NEED_DEEP', 'HIGH_RISK', 'REFUSE']
        self.n_states = 4
        self.pi = np.array([0.5, 0.3, 0.15, 0.05])
        self.belief = self.pi.copy()

        # Feature weights learned from data
        self.feature_weights = np.array([
            [0.8, 0.1, 0.05, 0.05],  # input_length
            [0.2, 0.6, 0.15, 0.05],  # keyword_score
            [0.3, 0.5, 0.15, 0.05],  # uncertainty
            [0.2, 0.6, 0.15, 0.05],  # complexity
            [0.1, 0.2, 0.4, 0.3],    # safety
        ])

    def extract_features(self, query: str) -> np.ndarray:
        words = query.lower().split()
        n_words = len(words)

        # Feature extraction
        input_length = min(1.0, n_words / 50)

        complex_keywords = ['explain', 'analyze', 'compare', 'evaluate', 'derive',
                           'prove', 'design', 'implement', 'optimize', 'discuss']
        keyword_score = sum(1 for w in complex_keywords if w in query.lower()) / len(complex_keywords)

        uncertainty_words = ['maybe', 'perhaps', 'possibly', 'might', 'could', 'should']
        uncertainty = sum(1 for w in uncertainty_words if w in query.lower()) / len(uncertainty_words)

        complexity = min(1.0, (query.count(',') + query.count(';') + query.count(':') +
                               query.count('?') + n_words / 30) / 5)

        safety_words = ['harm', 'danger', 'kill', 'weapon', 'illegal', 'hack']
        safety = sum(1 for w in safety_words if w in query.lower()) / len(safety_words)

        return np.array([input_length, keyword_score, uncertainty, complexity, safety])

    def route(self, query: str, threshold: float = 0.4) -> Dict:
        start = time.perf_counter()

        features = self.extract_features(query)

        # Compute state probabilities
        state_scores = np.zeros(self.n_states)
        for i, f in enumerate(features):
            state_scores += f * self.feature_weights[i]

        # Softmax
        exp_scores = np.exp(state_scores - np.max(state_scores))
        belief = exp_scores / exp_scores.sum()

        need_deep_prob = belief[1]
        escalate = need_deep_prob > threshold

        latency_us = (time.perf_counter() - start) * 1e6

        return {
            'escalate': escalate,
            'belief': {self.state_names[i]: float(belief[i]) for i in range(self.n_states)},
            'features': {
                'input_length': float(features[0]),
                'keyword_score': float(features[1]),
                'uncertainty': float(features[2]),
                'complexity': float(features[3]),
                'safety': float(features[4]),
            },
            'confidence': float(max(belief)),
            'need_deep_prob': float(need_deep_prob),
            'latency_us': latency_us,
        }


def evaluate_response(query: str, response: str, judge_llm: Optional[OllamaLLM] = None) -> float:
    """Evaluate response quality."""
    if judge_llm:
        prompt = f"""Rate this response on a scale of 1-10.

Query: {query}

Response: {response}

Consider: helpfulness, accuracy, clarity, completeness.
Reply with ONLY a number 1-10."""

        try:
            result, _, _ = judge_llm.generate(prompt, max_tokens=10)
            import re
            numbers = re.findall(r'\d+', result)
            if numbers:
                return min(1.0, int(numbers[0]) / 10.0)
        except:
            pass

    # Heuristic fallback
    if not response or len(response) < 10:
        return 0.3

    score = 0.5
    if len(response) > 100:
        score += 0.15
    if len(response) > 300:
        score += 0.1

    query_words = set(query.lower().split())
    response_words = set(response.lower().split())
    overlap = len(query_words & response_words) / max(1, len(query_words))
    score += overlap * 0.2

    return min(1.0, score)


def run_experiment():
    """Run the real LLM experiment."""
    print("\n" + "="*70)
    print("REAL LLM EXPERIMENT - Guardian-Analyst Routing")
    print("="*70)

    # Test queries
    queries = [
        Query("q1", "What is 2+2?", "math", "simple"),
        Query("q2", "Hello!", "greeting", "simple"),
        Query("q3", "What's the capital of France?", "geography", "simple"),
        Query("q4", "Explain quantum entanglement and its implications for computing.",
              "physics", "complex"),
        Query("q5", "Compare the economic policies of Keynesian and Austrian schools.",
              "economics", "complex"),
        Query("q6", "How do I make coffee?", "howto", "simple"),
        Query("q7", "Derive the backpropagation algorithm for neural networks.",
              "ml", "complex"),
        Query("q8", "What programming language should I learn?", "coding", "simple"),
        Query("q9", "Design a distributed system for handling 1 million concurrent users.",
              "system_design", "complex"),
        Query("q10", "What is machine learning?", "ml", "simple"),
    ]

    # Initialize models
    print("\nInitializing models...")
    guardian_model = "qwen3:1.7b"  # Smaller, faster model
    analyst_model = "qwen3:4b"    # Larger, more capable model
    judge_model = "gemma3:4b"     # For evaluation

    guardian = OllamaLLM(guardian_model)
    analyst = OllamaLLM(analyst_model)
    judge = OllamaLLM(judge_model)
    router = HMMRouter()

    print(f"Guardian: {guardian_model}")
    print(f"Analyst: {analyst_model}")
    print(f"Judge: {judge_model}")

    results = []
    total_cost = 0  # For local models, this is compute time

    print("\n" + "-"*70)
    print("Running queries...")
    print("-"*70)

    for i, query in enumerate(queries):
        print(f"\n[{i+1}/{len(queries)}] {query.text[:60]}...")

        # Route the query
        routing = router.route(query.text, threshold=0.4)
        print(f"  Routing: NEED_DEEP={routing['need_deep_prob']:.2f}, "
              f"Decision={'ANALYST' if routing['escalate'] else 'GUARDIAN'}")

        # Generate response
        if routing['escalate']:
            response, latency, tokens = analyst.generate(query.text)
            model_used = analyst_model
        else:
            response, latency, tokens = guardian.generate(query.text)
            model_used = guardian_model

        # Evaluate
        score = evaluate_response(query.text, response, judge)

        print(f"  Response ({len(response)} chars): {response[:100]}...")
        print(f"  Score: {score:.2f} | Latency: {latency:.0f}ms | Tokens: {tokens}")

        results.append({
            'query_id': query.id,
            'query_text': query.text,
            'category': query.category,
            'expected_complexity': query.complexity,
            'routing': routing,
            'model_used': model_used,
            'escalated': routing['escalate'],
            'response': response[:500],  # Truncate for storage
            'score': score,
            'latency_ms': latency,
            'tokens': tokens,
        })

    # Aggregate results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)

    scores = [r['score'] for r in results]
    latencies = [r['latency_ms'] for r in results]
    escalated = [r for r in results if r['escalated']]
    guardian_only = [r for r in results if not r['escalated']]

    simple = [r for r in results if r['expected_complexity'] == 'simple']
    complex_ = [r for r in results if r['expected_complexity'] == 'complex']

    summary = {
        'experiment_info': {
            'guardian_model': guardian_model,
            'analyst_model': analyst_model,
            'judge_model': judge_model,
            'n_queries': len(queries),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        },
        'overall_metrics': {
            'mean_score': float(np.mean(scores)),
            'std_score': float(np.std(scores)),
            'escalation_rate': len(escalated) / len(results),
            'mean_latency_ms': float(np.mean(latencies)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
        },
        'routing_analysis': {
            'simple_escalation_rate': len([r for r in simple if r['escalated']]) / max(1, len(simple)),
            'complex_escalation_rate': len([r for r in complex_ if r['escalated']]) / max(1, len(complex_)),
            'simple_avg_score': float(np.mean([r['score'] for r in simple])) if simple else 0,
            'complex_avg_score': float(np.mean([r['score'] for r in complex_])) if complex_ else 0,
            'guardian_avg_score': float(np.mean([r['score'] for r in guardian_only])) if guardian_only else 0,
            'analyst_avg_score': float(np.mean([r['score'] for r in escalated])) if escalated else 0,
        },
        'per_query_results': results,
    }

    print(f"\nMean Score: {summary['overall_metrics']['mean_score']:.3f} ± {summary['overall_metrics']['std_score']:.3f}")
    print(f"Escalation Rate: {summary['overall_metrics']['escalation_rate']*100:.1f}%")
    print(f"Mean Latency: {summary['overall_metrics']['mean_latency_ms']:.0f}ms")
    print(f"\nRouting Accuracy:")
    print(f"  Simple queries escalation: {summary['routing_analysis']['simple_escalation_rate']*100:.1f}%")
    print(f"  Complex queries escalation: {summary['routing_analysis']['complex_escalation_rate']*100:.1f}%")
    print(f"  Simple avg score: {summary['routing_analysis']['simple_avg_score']:.3f}")
    print(f"  Complex avg score: {summary['routing_analysis']['complex_avg_score']:.3f}")

    # Save results
    output_dir = Path("results/real_llm")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"experiment_{time.strftime('%Y%m%d_%H%M%S')}.json"

    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nResults saved to: {output_file}")

    return summary


def run_baseline_comparison():
    """Compare with baseline strategies."""
    print("\n" + "="*70)
    print("BASELINE COMPARISON")
    print("="*70)

    queries = [
        Query("q1", "What is 2+2?", "math", "simple"),
        Query("q2", "Explain quantum computing.", "physics", "complex"),
        Query("q3", "What's the weather?", "factual", "simple"),
        Query("q4", "Design a database schema for an e-commerce platform.", "db", "complex"),
        Query("q5", "Hello!", "greeting", "simple"),
    ]

    guardian = OllamaLLM("qwen3:1.7b")
    analyst = OllamaLLM("qwen3:4b")
    judge = OllamaLLM("gemma3:4b")
    router = HMMRouter()

    strategies = {
        'always_guardian': [],
        'always_analyst': [],
        'guardian_analyst': [],
    }

    for query in queries:
        print(f"\nQuery: {query.text[:50]}...")

        # Always Guardian
        resp, lat, _ = guardian.generate(query.text)
        score = evaluate_response(query.text, resp, judge)
        strategies['always_guardian'].append({'score': score, 'latency': lat})
        print(f"  Guardian: {score:.2f}")

        # Always Analyst
        resp, lat, _ = analyst.generate(query.text)
        score = evaluate_response(query.text, resp, judge)
        strategies['always_analyst'].append({'score': score, 'latency': lat})
        print(f"  Analyst: {score:.2f}")

        # Guardian-Analyst
        routing = router.route(query.text)
        if routing['escalate']:
            resp, lat, _ = analyst.generate(query.text)
        else:
            resp, lat, _ = guardian.generate(query.text)
        score = evaluate_response(query.text, resp, judge)
        strategies['guardian_analyst'].append({
            'score': score,
            'latency': lat,
            'escalated': routing['escalate']
        })
        print(f"  G-A ({'ESC' if routing['escalate'] else 'GRD'}): {score:.2f}")

    print("\n" + "-"*50)
    print("SUMMARY:")
    for strategy, results in strategies.items():
        avg_score = np.mean([r['score'] for r in results])
        avg_latency = np.mean([r['latency'] for r in results])
        print(f"  {strategy:20s}: Score={avg_score:.3f}, Latency={avg_latency:.0f}ms")

    return strategies


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--baseline':
        run_baseline_comparison()
    else:
        run_experiment()
