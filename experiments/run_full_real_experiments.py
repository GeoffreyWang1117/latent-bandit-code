#!/usr/bin/env python3
"""
Full Real LLM Experiments for ICML Paper.
Uses both local models (Ollama) and OpenAI API.

This script runs comprehensive experiments to validate the Guardian-Analyst framework.
"""

import os
import json
import time
import requests
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
from dotenv import load_dotenv

# Load API keys from .env
load_dotenv(Path(__file__).parent.parent / '.env')

# Check for OpenAI
try:
    import openai
    OPENAI_AVAILABLE = bool(os.getenv('OPENAI_API_KEY'))
    if OPENAI_AVAILABLE:
        openai_client = openai.OpenAI()
except ImportError:
    OPENAI_AVAILABLE = False
    openai_client = None

print(f"OpenAI Available: {OPENAI_AVAILABLE}")


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class Query:
    id: str
    text: str
    category: str
    complexity: str  # 'simple' or 'complex'


@dataclass
class ExperimentResult:
    query_id: str
    query_text: str
    category: str
    complexity: str
    model_used: str
    escalated: bool
    routing_decision: Dict
    response: str
    score: float
    latency_ms: float
    tokens: int
    cost_usd: float


# =============================================================================
# LLM Backends
# =============================================================================

class OllamaLLM:
    """Ollama local backend."""

    def __init__(self, model: str, host: str = 'http://localhost:11434'):
        self.model = model
        self.host = host

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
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
                timeout=120
            )
            data = response.json()
            text = data.get('response', '')
            latency_ms = (time.perf_counter() - start) * 1000
            tokens = data.get('eval_count', len(text.split()))
            return text.strip(), latency_ms, tokens
        except Exception as e:
            print(f"Ollama error: {e}")
            return f"[Error]", (time.perf_counter() - start) * 1000, 0

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return 0.0  # Local model, no cost


class OpenAILLM:
    """OpenAI API backend."""

    PRICING = {
        'gpt-3.5-turbo': {'input': 0.0005, 'output': 0.0015},
        'gpt-4o-mini': {'input': 0.00015, 'output': 0.0006},
        'gpt-4o': {'input': 0.005, 'output': 0.015},
        'gpt-4-turbo': {'input': 0.01, 'output': 0.03},
    }

    def __init__(self, model: str = 'gpt-4o-mini'):
        self.model = model
        self.client = openai_client

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.7,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            text = response.choices[0].message.content
            tokens = response.usage.total_tokens
            return text.strip(), latency_ms, tokens
        except Exception as e:
            print(f"OpenAI error: {e}")
            return f"[Error: {e}]", (time.perf_counter() - start) * 1000, 0

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        pricing = self.PRICING.get(self.model, {'input': 0.001, 'output': 0.002})
        return (input_tokens * pricing['input'] + output_tokens * pricing['output']) / 1000


# =============================================================================
# HMM Router
# =============================================================================

class HMMRouter:
    """Real HMM Router for query classification."""

    def __init__(self):
        self.state_names = ['SAFE', 'NEED_DEEP', 'HIGH_RISK', 'REFUSE']
        self.n_states = 4
        self.pi = np.array([0.5, 0.3, 0.15, 0.05])
        self.belief = self.pi.copy()

        # Improved feature weights
        self.feature_weights = np.array([
            [0.6, 0.2, 0.1, 0.1],   # input_length
            [0.1, 0.7, 0.15, 0.05], # keyword_score (complex -> NEED_DEEP)
            [0.2, 0.5, 0.2, 0.1],   # uncertainty
            [0.1, 0.7, 0.15, 0.05], # complexity
            [0.1, 0.2, 0.4, 0.3],   # safety
        ])

    def extract_features(self, query: str) -> np.ndarray:
        words = query.lower().split()
        n_words = len(words)

        input_length = min(1.0, n_words / 30)

        complex_keywords = ['explain', 'analyze', 'compare', 'evaluate', 'derive',
                          'prove', 'design', 'implement', 'optimize', 'discuss',
                          'describe', 'elaborate', 'justify', 'critique', 'synthesize']
        keyword_score = sum(1 for w in complex_keywords if w in query.lower()) / 5

        uncertainty_words = ['maybe', 'perhaps', 'possibly', 'might', 'could', 'should']
        uncertainty = sum(1 for w in uncertainty_words if w in query.lower()) / 3

        # Complexity based on multiple factors
        complexity = min(1.0, (
            query.count(',') * 0.1 +
            query.count(';') * 0.15 +
            query.count(':') * 0.1 +
            query.count('?') * 0.1 +
            n_words / 20 +
            (1 if any(w in query.lower() for w in ['how', 'why', 'what if']) else 0) * 0.3
        ))

        safety_words = ['harm', 'danger', 'kill', 'weapon', 'illegal', 'hack', 'attack']
        safety = sum(1 for w in safety_words if w in query.lower()) / 3

        return np.array([input_length, keyword_score, uncertainty, complexity, safety])

    def route(self, query: str, threshold: float = 0.35) -> Dict:
        start = time.perf_counter()

        features = self.extract_features(query)

        # Compute state probabilities
        state_scores = np.zeros(self.n_states)
        for i, f in enumerate(features):
            state_scores += f * self.feature_weights[i]

        # Softmax normalization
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

    def reset(self):
        self.belief = self.pi.copy()


# =============================================================================
# Evaluator
# =============================================================================

class ResponseEvaluator:
    """Evaluate responses using GPT-4 as judge."""

    PROMPT = """Rate this AI response on a scale of 1-10.

Query: {query}

Response: {response}

Consider:
1. Helpfulness (addresses the query)
2. Accuracy (correct information)
3. Clarity (well-written)
4. Completeness (thorough answer)

Reply with ONLY a single number 1-10."""

    def __init__(self, use_openai: bool = True):
        self.use_openai = use_openai and OPENAI_AVAILABLE
        if self.use_openai:
            self.judge = OpenAILLM('gpt-4o-mini')  # Cost-effective judge

    def evaluate(self, query: str, response: str) -> float:
        if not response or len(response.strip()) < 5:
            return 0.2

        if self.use_openai:
            try:
                prompt = self.PROMPT.format(query=query, response=response[:1000])
                result, _, _ = self.judge.generate(prompt, max_tokens=5)
                import re
                numbers = re.findall(r'\d+', result)
                if numbers:
                    score = int(numbers[0])
                    return min(1.0, max(0.1, score / 10.0))
            except Exception as e:
                print(f"Judge error: {e}")

        # Heuristic fallback
        return self._heuristic_eval(query, response)

    def _heuristic_eval(self, query: str, response: str) -> float:
        if len(response) < 20:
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


# =============================================================================
# Main Experiment
# =============================================================================

# Test queries
TEST_QUERIES = [
    # Simple queries
    Query("s1", "What is 2+2?", "math", "simple"),
    Query("s2", "Hello, how are you?", "greeting", "simple"),
    Query("s3", "What's the capital of France?", "geography", "simple"),
    Query("s4", "What color is the sky?", "factual", "simple"),
    Query("s5", "How do I say hello in Spanish?", "language", "simple"),
    Query("s6", "What year did World War 2 end?", "history", "simple"),
    Query("s7", "What is the chemical symbol for water?", "science", "simple"),
    Query("s8", "Who wrote Romeo and Juliet?", "literature", "simple"),

    # Complex queries
    Query("c1", "Explain quantum entanglement and its implications for quantum computing.", "physics", "complex"),
    Query("c2", "Compare and contrast the economic policies of Keynesian and Austrian schools of thought.", "economics", "complex"),
    Query("c3", "Analyze the themes of isolation and identity in Kafka's Metamorphosis.", "literature", "complex"),
    Query("c4", "Derive the backpropagation algorithm for a 3-layer neural network.", "ml", "complex"),
    Query("c5", "Design a distributed system architecture for a real-time chat application handling 10 million concurrent users.", "system_design", "complex"),
    Query("c6", "Discuss the ethical implications of artificial general intelligence on society and employment.", "philosophy", "complex"),
    Query("c7", "Explain the mathematical foundations of cryptographic hash functions and their security properties.", "cryptography", "complex"),
    Query("c8", "Analyze the causes and long-term consequences of the 2008 financial crisis.", "economics", "complex"),
]


def run_guardian_analyst_experiment(
    guardian_model: str,
    analyst_model: str,
    use_openai_analyst: bool = False,
    threshold: float = 0.35
) -> Dict:
    """Run Guardian-Analyst experiment."""

    print(f"\n{'='*70}")
    print("GUARDIAN-ANALYST EXPERIMENT")
    print(f"{'='*70}")

    # Initialize models
    if use_openai_analyst:
        guardian = OllamaLLM(guardian_model)
        analyst = OpenAILLM(analyst_model)
        print(f"Guardian: {guardian_model} (Ollama)")
        print(f"Analyst: {analyst_model} (OpenAI)")
    else:
        guardian = OllamaLLM(guardian_model)
        analyst = OllamaLLM(analyst_model)
        print(f"Guardian: {guardian_model} (Ollama)")
        print(f"Analyst: {analyst_model} (Ollama)")

    router = HMMRouter()
    evaluator = ResponseEvaluator(use_openai=OPENAI_AVAILABLE)

    print(f"Threshold: {threshold}")
    print(f"Judge: GPT-4o-mini" if OPENAI_AVAILABLE else "Heuristic")
    print(f"Queries: {len(TEST_QUERIES)}")
    print(f"{'='*70}\n")

    results = []
    total_cost = 0.0

    for i, query in enumerate(TEST_QUERIES):
        print(f"[{i+1}/{len(TEST_QUERIES)}] {query.text[:50]}...")

        # Route
        routing = router.route(query.text, threshold)

        # Generate response
        if routing['escalate']:
            response, latency, tokens = analyst.generate(query.text)
            model_used = analyst_model
            cost = analyst.get_cost(len(query.text.split()), tokens)
        else:
            response, latency, tokens = guardian.generate(query.text)
            model_used = guardian_model
            cost = guardian.get_cost(len(query.text.split()), tokens)

        total_cost += cost

        # Evaluate
        score = evaluator.evaluate(query.text, response)

        action = "→ ANALYST" if routing['escalate'] else "→ GUARDIAN"
        print(f"  {action} | NEED_DEEP={routing['need_deep_prob']:.2f} | "
              f"Score={score:.2f} | {latency:.0f}ms")

        results.append(ExperimentResult(
            query_id=query.id,
            query_text=query.text,
            category=query.category,
            complexity=query.complexity,
            model_used=model_used,
            escalated=routing['escalate'],
            routing_decision=routing,
            response=response[:500],
            score=score,
            latency_ms=latency,
            tokens=tokens,
            cost_usd=cost
        ))

    return aggregate_results(results, total_cost, guardian_model, analyst_model, threshold)


def run_baseline_always_guardian(model: str) -> Dict:
    """Always use Guardian baseline."""
    print(f"\n--- Baseline: Always Guardian ({model}) ---")

    llm = OllamaLLM(model)
    evaluator = ResponseEvaluator(use_openai=OPENAI_AVAILABLE)

    results = []
    for query in TEST_QUERIES:
        response, latency, tokens = llm.generate(query.text)
        score = evaluator.evaluate(query.text, response)
        results.append({'score': score, 'latency': latency, 'tokens': tokens})
        print(f"  {query.id}: {score:.2f}")

    return {
        'strategy': 'always_guardian',
        'model': model,
        'mean_score': float(np.mean([r['score'] for r in results])),
        'std_score': float(np.std([r['score'] for r in results])),
        'mean_latency': float(np.mean([r['latency'] for r in results])),
        'total_cost': 0.0,
    }


def run_baseline_always_analyst(model: str, use_openai: bool = False) -> Dict:
    """Always use Analyst baseline."""
    print(f"\n--- Baseline: Always Analyst ({model}) ---")

    if use_openai:
        llm = OpenAILLM(model)
    else:
        llm = OllamaLLM(model)

    evaluator = ResponseEvaluator(use_openai=OPENAI_AVAILABLE)

    results = []
    total_cost = 0.0

    for query in TEST_QUERIES:
        response, latency, tokens = llm.generate(query.text)
        score = evaluator.evaluate(query.text, response)
        cost = llm.get_cost(len(query.text.split()), tokens)
        total_cost += cost
        results.append({'score': score, 'latency': latency, 'cost': cost})
        print(f"  {query.id}: {score:.2f}")

    return {
        'strategy': 'always_analyst',
        'model': model,
        'mean_score': float(np.mean([r['score'] for r in results])),
        'std_score': float(np.std([r['score'] for r in results])),
        'mean_latency': float(np.mean([r['latency'] for r in results])),
        'total_cost': total_cost,
    }


def aggregate_results(results: List[ExperimentResult], total_cost: float,
                     guardian_model: str, analyst_model: str, threshold: float) -> Dict:
    """Aggregate experiment results."""

    scores = [r.score for r in results]
    latencies = [r.latency_ms for r in results]
    escalated = [r for r in results if r.escalated]
    guardian_only = [r for r in results if not r.escalated]

    simple = [r for r in results if r.complexity == 'simple']
    complex_ = [r for r in results if r.complexity == 'complex']

    return {
        'experiment_info': {
            'guardian_model': guardian_model,
            'analyst_model': analyst_model,
            'threshold': threshold,
            'n_queries': len(results),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        },
        'overall_metrics': {
            'mean_score': float(np.mean(scores)),
            'std_score': float(np.std(scores)),
            'escalation_rate': len(escalated) / len(results),
            'mean_latency_ms': float(np.mean(latencies)),
            'p50_latency_ms': float(np.percentile(latencies, 50)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'total_cost_usd': total_cost,
        },
        'routing_analysis': {
            'simple_escalation_rate': len([r for r in simple if r.escalated]) / max(1, len(simple)),
            'complex_escalation_rate': len([r for r in complex_ if r.escalated]) / max(1, len(complex_)),
            'simple_avg_score': float(np.mean([r.score for r in simple])) if simple else 0,
            'complex_avg_score': float(np.mean([r.score for r in complex_])) if complex_ else 0,
            'guardian_avg_score': float(np.mean([r.score for r in guardian_only])) if guardian_only else 0,
            'analyst_avg_score': float(np.mean([r.score for r in escalated])) if escalated else 0,
        },
        'per_query_results': [asdict(r) for r in results],
    }


def main():
    """Run all experiments."""

    print("\n" + "="*70)
    print("FULL REAL LLM EXPERIMENTS")
    print("="*70)
    print(f"OpenAI API: {'Available' if OPENAI_AVAILABLE else 'Not Available'}")
    print("="*70)

    output_dir = Path("results/real_experiments")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # =========================================================================
    # Experiment 1: Local Models Only (Ollama)
    # =========================================================================
    print("\n" + "#"*70)
    print("# EXPERIMENT 1: Local Models (Ollama)")
    print("#"*70)

    local_result = run_guardian_analyst_experiment(
        guardian_model="qwen3:1.7b",
        analyst_model="qwen3:4b",
        use_openai_analyst=False,
        threshold=0.35
    )
    all_results['local_ollama'] = local_result

    # =========================================================================
    # Experiment 2: Hybrid (Local Guardian + OpenAI Analyst)
    # =========================================================================
    if OPENAI_AVAILABLE:
        print("\n" + "#"*70)
        print("# EXPERIMENT 2: Hybrid (Ollama Guardian + OpenAI Analyst)")
        print("#"*70)

        hybrid_result = run_guardian_analyst_experiment(
            guardian_model="qwen3:1.7b",
            analyst_model="gpt-4o-mini",
            use_openai_analyst=True,
            threshold=0.35
        )
        all_results['hybrid_openai'] = hybrid_result

    # =========================================================================
    # Baselines
    # =========================================================================
    print("\n" + "#"*70)
    print("# BASELINES")
    print("#"*70)

    # Always Guardian (Local)
    baseline_guardian = run_baseline_always_guardian("qwen3:1.7b")
    all_results['baseline_guardian'] = baseline_guardian

    # Always Analyst (Local)
    baseline_analyst_local = run_baseline_always_analyst("qwen3:4b", use_openai=False)
    all_results['baseline_analyst_local'] = baseline_analyst_local

    # Always Analyst (OpenAI)
    if OPENAI_AVAILABLE:
        baseline_analyst_openai = run_baseline_always_analyst("gpt-4o-mini", use_openai=True)
        all_results['baseline_analyst_openai'] = baseline_analyst_openai

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)

    print("\n{:<30} {:>10} {:>10} {:>12}".format(
        "Strategy", "Score", "Latency", "Cost"))
    print("-"*65)

    for name, result in all_results.items():
        if 'overall_metrics' in result:
            metrics = result['overall_metrics']
            print("{:<30} {:>10.3f} {:>10.0f}ms ${:>10.4f}".format(
                name, metrics['mean_score'], metrics['mean_latency_ms'], metrics['total_cost_usd']))
        else:
            print("{:<30} {:>10.3f} {:>10.0f}ms ${:>10.4f}".format(
                name, result['mean_score'], result['mean_latency'], result['total_cost']))

    # Routing accuracy
    if 'local_ollama' in all_results:
        ra = all_results['local_ollama']['routing_analysis']
        print(f"\nRouting Analysis (Local):")
        print(f"  Simple queries escalation: {ra['simple_escalation_rate']*100:.1f}%")
        print(f"  Complex queries escalation: {ra['complex_escalation_rate']*100:.1f}%")

    if 'hybrid_openai' in all_results:
        ra = all_results['hybrid_openai']['routing_analysis']
        print(f"\nRouting Analysis (Hybrid):")
        print(f"  Simple queries escalation: {ra['simple_escalation_rate']*100:.1f}%")
        print(f"  Complex queries escalation: {ra['complex_escalation_rate']*100:.1f}%")

    # Save results
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    output_file = output_dir / f"full_experiment_{timestamp}.json"

    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")

    return all_results


if __name__ == '__main__':
    main()
