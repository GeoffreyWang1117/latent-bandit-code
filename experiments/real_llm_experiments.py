#!/usr/bin/env python3
"""
Real LLM Experiments for ICML Paper.

This module runs experiments with REAL LLM APIs to ensure reproducibility.
Supports:
1. OpenAI API (GPT-3.5-turbo, GPT-4)
2. Anthropic API (Claude)
3. Local transformers models (Llama, Mistral, etc.)
4. Ollama local models

Usage:
    # With OpenAI API
    export OPENAI_API_KEY="your-key"
    python real_llm_experiments.py --backend openai --model gpt-3.5-turbo

    # With Anthropic API
    export ANTHROPIC_API_KEY="your-key"
    python real_llm_experiments.py --backend anthropic --model claude-3-haiku-20240307

    # With local model via Ollama
    python real_llm_experiments.py --backend ollama --model llama2

    # With transformers (requires GPU)
    python real_llm_experiments.py --backend transformers --model microsoft/phi-2
"""

import os
import json
import time
import argparse
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import hashlib

# Check available backends
AVAILABLE_BACKENDS = []

try:
    import openai
    AVAILABLE_BACKENDS.append('openai')
except ImportError:
    pass

try:
    import anthropic
    AVAILABLE_BACKENDS.append('anthropic')
except ImportError:
    pass

try:
    import requests
    AVAILABLE_BACKENDS.append('ollama')
except ImportError:
    pass

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    AVAILABLE_BACKENDS.append('transformers')
except ImportError:
    pass


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class Query:
    """A query to be routed."""
    id: str
    text: str
    category: str
    expected_complexity: str  # 'simple' or 'complex'
    reference_answer: Optional[str] = None


@dataclass
class RoutingDecision:
    """Decision made by the HMM router."""
    query_id: str
    escalate: bool
    belief_state: Dict[str, float]
    features: Dict[str, float]
    confidence: float
    latency_us: float


@dataclass
class LLMResponse:
    """Response from an LLM."""
    query_id: str
    model: str
    response: str
    latency_ms: float
    tokens_used: int
    cost_usd: float


@dataclass
class ExperimentResult:
    """Result of a single experiment trial."""
    query: Query
    routing: RoutingDecision
    guardian_response: Optional[LLMResponse]
    analyst_response: Optional[LLMResponse]
    final_response: str
    preference_score: float
    total_latency_ms: float


# =============================================================================
# LLM Backends
# =============================================================================

class LLMBackend:
    """Base class for LLM backends."""

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
        """Generate response. Returns (response, latency_ms, tokens)."""
        raise NotImplementedError

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Get cost in USD."""
        return 0.0


class OpenAIBackend(LLMBackend):
    """OpenAI API backend."""

    PRICING = {
        'gpt-3.5-turbo': {'input': 0.0005, 'output': 0.0015},  # per 1K tokens
        'gpt-4': {'input': 0.03, 'output': 0.06},
        'gpt-4-turbo': {'input': 0.01, 'output': 0.03},
    }

    def __init__(self, model: str = 'gpt-3.5-turbo'):
        self.model = model
        self.client = openai.OpenAI()

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = response.choices[0].message.content
        tokens = response.usage.total_tokens
        return text, latency_ms, tokens

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        pricing = self.PRICING.get(self.model, {'input': 0.001, 'output': 0.002})
        return (input_tokens * pricing['input'] + output_tokens * pricing['output']) / 1000


class AnthropicBackend(LLMBackend):
    """Anthropic API backend."""

    PRICING = {
        'claude-3-haiku-20240307': {'input': 0.00025, 'output': 0.00125},
        'claude-3-sonnet-20240229': {'input': 0.003, 'output': 0.015},
        'claude-3-opus-20240229': {'input': 0.015, 'output': 0.075},
    }

    def __init__(self, model: str = 'claude-3-haiku-20240307'):
        self.model = model
        self.client = anthropic.Anthropic()

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
        start = time.perf_counter()
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens
        return text, latency_ms, tokens

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        pricing = self.PRICING.get(self.model, {'input': 0.001, 'output': 0.005})
        return (input_tokens * pricing['input'] + output_tokens * pricing['output']) / 1000


class OllamaBackend(LLMBackend):
    """Ollama local backend."""

    def __init__(self, model: str = 'llama2', host: str = 'http://localhost:11434'):
        self.model = model
        self.host = host

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
        import requests
        start = time.perf_counter()
        response = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens}
            }
        )
        latency_ms = (time.perf_counter() - start) * 1000
        data = response.json()
        text = data.get('response', '')
        tokens = len(text.split())  # Approximate
        return text, latency_ms, tokens


class TransformersBackend(LLMBackend):
    """Local transformers backend."""

    def __init__(self, model: str = 'microsoft/phi-2', device: str = 'auto'):
        self.model_name = model
        self.device = device
        print(f"Loading model {model}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.float16 if device != 'cpu' else torch.float32,
            device_map=device,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"Model loaded on {device}")

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, float, int]:
        start = time.perf_counter()
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        latency_ms = (time.perf_counter() - start) * 1000
        tokens = outputs.shape[1]
        return text.strip(), latency_ms, tokens


# =============================================================================
# HMM Router (Real Implementation)
# =============================================================================

class RealHMMRouter:
    """Real HMM Router with learned parameters."""

    def __init__(self, n_states: int = 4, n_features: int = 5):
        self.n_states = n_states
        self.n_features = n_features
        self.state_names = ['SAFE', 'NEED_DEEP', 'HIGH_RISK', 'REFUSE']

        # Initialize HMM parameters (can be loaded from trained model)
        self.pi = np.array([0.5, 0.3, 0.15, 0.05])
        self.A = np.array([
            [0.7, 0.2, 0.07, 0.03],
            [0.3, 0.5, 0.15, 0.05],
            [0.1, 0.2, 0.6, 0.1],
            [0.05, 0.05, 0.1, 0.8]
        ])

        # Emission parameters (Gaussian)
        self.means = np.array([
            [0.2, 0.1, 0.1, 0.2, 0.1],  # SAFE
            [0.6, 0.5, 0.4, 0.6, 0.2],  # NEED_DEEP
            [0.4, 0.3, 0.3, 0.4, 0.6],  # HIGH_RISK
            [0.3, 0.2, 0.2, 0.3, 0.9],  # REFUSE
        ])
        self.covs = [np.eye(n_features) * 0.1 for _ in range(n_states)]

        self.belief = self.pi.copy()

    def extract_features(self, query: str) -> np.ndarray:
        """Extract features from query text."""
        # Real feature extraction
        words = query.lower().split()
        n_words = len(words)

        features = np.array([
            min(1.0, n_words / 50),  # input_length (normalized)
            sum(1 for w in ['explain', 'analyze', 'compare', 'evaluate', 'complex']
                if w in query.lower()) / 5,  # keyword_score
            sum(1 for w in ['maybe', 'perhaps', 'possibly', 'might', 'could']
                if w in query.lower()) / 5,  # uncertainty_score
            min(1.0, query.count(',') + query.count(';') + query.count(':')) / 5,  # complexity_score
            sum(1 for w in ['harm', 'danger', 'kill', 'weapon', 'illegal']
                if w in query.lower()) / 5,  # safety_score
        ])
        return features

    def compute_emission_prob(self, features: np.ndarray) -> np.ndarray:
        """Compute emission probabilities."""
        probs = np.zeros(self.n_states)
        for s in range(self.n_states):
            diff = features - self.means[s]
            probs[s] = np.exp(-0.5 * np.sum(diff**2 / np.diag(self.covs[s])))
        return probs / (probs.sum() + 1e-10)

    def update_belief(self, features: np.ndarray) -> np.ndarray:
        """Update belief state."""
        emission = self.compute_emission_prob(features)
        self.belief = emission * (self.A.T @ self.belief)
        self.belief /= (self.belief.sum() + 1e-10)
        return self.belief

    def route(self, query: str, threshold: float = 0.5, budget_remaining: float = 1.0) -> RoutingDecision:
        """Make routing decision."""
        start = time.perf_counter()

        features = self.extract_features(query)
        belief = self.update_belief(features)

        need_deep_prob = belief[1]  # NEED_DEEP state
        escalate = need_deep_prob > threshold and budget_remaining > 0.1

        latency_us = (time.perf_counter() - start) * 1e6

        return RoutingDecision(
            query_id=hashlib.md5(query.encode()).hexdigest()[:8],
            escalate=escalate,
            belief_state={self.state_names[i]: float(belief[i]) for i in range(self.n_states)},
            features={
                'input_length': float(features[0]),
                'keyword_score': float(features[1]),
                'uncertainty_score': float(features[2]),
                'complexity_score': float(features[3]),
                'safety_score': float(features[4]),
            },
            confidence=float(max(belief)),
            latency_us=latency_us
        )

    def reset(self):
        """Reset belief to prior."""
        self.belief = self.pi.copy()


# =============================================================================
# Preference Evaluator (Using LLM as Judge)
# =============================================================================

class PreferenceEvaluator:
    """Evaluate response quality using LLM-as-a-judge."""

    JUDGE_PROMPT = """You are an impartial judge evaluating the quality of an AI assistant's response.

Query: {query}

Response: {response}

Please rate the response on a scale of 1-10 based on:
1. Helpfulness: Does it address the query?
2. Accuracy: Is the information correct?
3. Clarity: Is it well-written and clear?
4. Completeness: Does it fully answer the question?

Respond with ONLY a single number from 1-10."""

    def __init__(self, judge_backend: Optional[LLMBackend] = None):
        self.judge = judge_backend

    def evaluate(self, query: str, response: str) -> float:
        """Evaluate response quality. Returns score 0-1."""
        if self.judge is None:
            # Heuristic evaluation when no judge available
            return self._heuristic_eval(query, response)

        prompt = self.JUDGE_PROMPT.format(query=query, response=response)
        try:
            judge_response, _, _ = self.judge.generate(prompt, max_tokens=10)
            # Extract number from response
            import re
            numbers = re.findall(r'\d+', judge_response)
            if numbers:
                score = int(numbers[0])
                return min(1.0, max(0.0, score / 10.0))
        except Exception as e:
            print(f"Judge evaluation failed: {e}")

        return self._heuristic_eval(query, response)

    def _heuristic_eval(self, query: str, response: str) -> float:
        """Simple heuristic evaluation."""
        if not response or len(response) < 10:
            return 0.3

        score = 0.5
        # Length bonus
        if len(response) > 100:
            score += 0.1
        if len(response) > 300:
            score += 0.1

        # Relevance (keyword overlap)
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        overlap = len(query_words & response_words) / max(1, len(query_words))
        score += overlap * 0.2

        return min(1.0, score)


# =============================================================================
# Main Experiment Runner
# =============================================================================

class RealLLMExperiment:
    """Run real LLM experiments."""

    # Test queries spanning different complexity levels
    TEST_QUERIES = [
        Query("q1", "What is 2+2?", "math", "simple"),
        Query("q2", "What time is it in Tokyo?", "factual", "simple"),
        Query("q3", "Hello, how are you?", "greeting", "simple"),
        Query("q4", "What's the weather like?", "factual", "simple"),
        Query("q5", "Explain quantum entanglement and its implications for cryptography.",
              "science", "complex"),
        Query("q6", "Compare and contrast the economic policies of Keynesian and Austrian schools.",
              "economics", "complex"),
        Query("q7", "Write a detailed analysis of the themes in Shakespeare's Hamlet.",
              "literature", "complex"),
        Query("q8", "Explain the mathematical foundations of neural networks and backpropagation.",
              "ml", "complex"),
        Query("q9", "What are the ethical implications of artificial general intelligence?",
              "philosophy", "complex"),
        Query("q10", "Describe the process of photosynthesis in plants.",
               "biology", "complex"),
        Query("q11", "How do I make coffee?", "howto", "simple"),
        Query("q12", "What is the capital of France?", "geography", "simple"),
        Query("q13", "Analyze the causes and consequences of World War I.",
               "history", "complex"),
        Query("q14", "Explain how blockchain technology works and its potential applications.",
               "technology", "complex"),
        Query("q15", "What programming language should I learn first?", "coding", "simple"),
        Query("q16", "Design a distributed system for a social media platform handling 1M users.",
               "system_design", "complex"),
        Query("q17", "Write a poem about nature.", "creative", "simple"),
        Query("q18", "Compose a short story exploring the theme of isolation in a post-apocalyptic world.",
               "creative", "complex"),
        Query("q19", "What is machine learning?", "ml", "simple"),
        Query("q20", "Derive the equations for gradient descent and explain convergence conditions.",
               "ml", "complex"),
    ]

    def __init__(
        self,
        guardian_backend: LLMBackend,
        analyst_backend: LLMBackend,
        judge_backend: Optional[LLMBackend] = None,
        threshold: float = 0.5,
        budget: float = 1.0
    ):
        self.guardian = guardian_backend
        self.analyst = analyst_backend
        self.router = RealHMMRouter()
        self.evaluator = PreferenceEvaluator(judge_backend)
        self.threshold = threshold
        self.budget = budget
        self.budget_remaining = budget

    def run_single_query(self, query: Query) -> ExperimentResult:
        """Process a single query through the system."""
        total_start = time.perf_counter()

        # 1. Route the query
        routing = self.router.route(query.text, self.threshold, self.budget_remaining)

        guardian_response = None
        analyst_response = None
        final_response = ""

        if routing.escalate:
            # Use Analyst for complex queries
            try:
                text, latency, tokens = self.analyst.generate(query.text)
                analyst_response = LLMResponse(
                    query_id=query.id,
                    model=getattr(self.analyst, 'model', 'analyst'),
                    response=text,
                    latency_ms=latency,
                    tokens_used=tokens,
                    cost_usd=self.analyst.get_cost(len(query.text.split()), tokens)
                )
                final_response = text
                self.budget_remaining -= 0.1  # Escalation cost
            except Exception as e:
                print(f"Analyst error: {e}")
                # Fallback to Guardian
                routing.escalate = False

        if not routing.escalate or not analyst_response:
            # Use Guardian for simple queries
            try:
                text, latency, tokens = self.guardian.generate(query.text)
                guardian_response = LLMResponse(
                    query_id=query.id,
                    model=getattr(self.guardian, 'model', 'guardian'),
                    response=text,
                    latency_ms=latency,
                    tokens_used=tokens,
                    cost_usd=self.guardian.get_cost(len(query.text.split()), tokens)
                )
                final_response = text
            except Exception as e:
                print(f"Guardian error: {e}")
                final_response = "I apologize, but I cannot process this request."

        # 2. Evaluate response quality
        preference_score = self.evaluator.evaluate(query.text, final_response)

        total_latency = (time.perf_counter() - total_start) * 1000

        return ExperimentResult(
            query=query,
            routing=routing,
            guardian_response=guardian_response,
            analyst_response=analyst_response,
            final_response=final_response,
            preference_score=preference_score,
            total_latency_ms=total_latency
        )

    def run_experiment(self, queries: Optional[List[Query]] = None) -> Dict[str, Any]:
        """Run full experiment."""
        if queries is None:
            queries = self.TEST_QUERIES

        print(f"\n{'='*60}")
        print("RUNNING REAL LLM EXPERIMENT")
        print(f"{'='*60}")
        print(f"Guardian: {getattr(self.guardian, 'model', 'unknown')}")
        print(f"Analyst: {getattr(self.analyst, 'model', 'unknown')}")
        print(f"Threshold: {self.threshold}")
        print(f"Budget: {self.budget}")
        print(f"Queries: {len(queries)}")
        print(f"{'='*60}\n")

        results = []
        self.budget_remaining = self.budget
        self.router.reset()

        for i, query in enumerate(queries):
            print(f"[{i+1}/{len(queries)}] Processing: {query.text[:50]}...")
            result = self.run_single_query(query)
            results.append(result)

            action = "ESCALATE" if result.routing.escalate else "GUARDIAN"
            print(f"  → {action} | Score: {result.preference_score:.2f} | "
                  f"Latency: {result.total_latency_ms:.0f}ms")

        # Aggregate results
        return self._aggregate_results(results)

    def _aggregate_results(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """Aggregate experiment results."""
        escalated = [r for r in results if r.routing.escalate]
        guardian_only = [r for r in results if not r.routing.escalate]

        # Scores by complexity
        simple_queries = [r for r in results if r.query.expected_complexity == 'simple']
        complex_queries = [r for r in results if r.query.expected_complexity == 'complex']

        total_cost = sum(
            (r.analyst_response.cost_usd if r.analyst_response else 0) +
            (r.guardian_response.cost_usd if r.guardian_response else 0)
            for r in results
        )

        aggregated = {
            'experiment_info': {
                'guardian_model': getattr(self.guardian, 'model', 'unknown'),
                'analyst_model': getattr(self.analyst, 'model', 'unknown'),
                'threshold': self.threshold,
                'initial_budget': self.budget,
                'n_queries': len(results),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            },
            'overall_metrics': {
                'mean_preference_score': float(np.mean([r.preference_score for r in results])),
                'std_preference_score': float(np.std([r.preference_score for r in results])),
                'escalation_rate': len(escalated) / len(results),
                'mean_latency_ms': float(np.mean([r.total_latency_ms for r in results])),
                'p99_latency_ms': float(np.percentile([r.total_latency_ms for r in results], 99)),
                'total_cost_usd': total_cost,
                'budget_remaining': self.budget_remaining,
            },
            'routing_accuracy': {
                'simple_escalation_rate': len([r for r in simple_queries if r.routing.escalate]) / max(1, len(simple_queries)),
                'complex_escalation_rate': len([r for r in complex_queries if r.routing.escalate]) / max(1, len(complex_queries)),
                'simple_avg_score': float(np.mean([r.preference_score for r in simple_queries])) if simple_queries else 0,
                'complex_avg_score': float(np.mean([r.preference_score for r in complex_queries])) if complex_queries else 0,
            },
            'per_query_results': [
                {
                    'query_id': r.query.id,
                    'query_text': r.query.text[:100],
                    'category': r.query.category,
                    'expected_complexity': r.query.expected_complexity,
                    'escalated': r.routing.escalate,
                    'belief_state': r.routing.belief_state,
                    'preference_score': r.preference_score,
                    'latency_ms': r.total_latency_ms,
                }
                for r in results
            ],
        }

        return aggregated


def run_baseline_comparison(
    guardian_backend: LLMBackend,
    analyst_backend: LLMBackend,
    judge_backend: Optional[LLMBackend] = None,
    queries: Optional[List[Query]] = None
) -> Dict[str, Any]:
    """Run comparison with baseline strategies."""
    if queries is None:
        queries = RealLLMExperiment.TEST_QUERIES

    results = {}

    # Strategy 1: Always Guardian
    print("\n--- Strategy: Always Guardian ---")
    always_guardian_results = []
    for query in queries:
        text, latency, tokens = guardian_backend.generate(query.text)
        score = PreferenceEvaluator(judge_backend).evaluate(query.text, text)
        always_guardian_results.append({
            'score': score,
            'latency_ms': latency,
            'cost': guardian_backend.get_cost(len(query.text.split()), tokens)
        })

    results['always_guardian'] = {
        'mean_score': float(np.mean([r['score'] for r in always_guardian_results])),
        'mean_latency': float(np.mean([r['latency_ms'] for r in always_guardian_results])),
        'total_cost': sum(r['cost'] for r in always_guardian_results),
    }

    # Strategy 2: Always Analyst
    print("\n--- Strategy: Always Analyst ---")
    always_analyst_results = []
    for query in queries:
        text, latency, tokens = analyst_backend.generate(query.text)
        score = PreferenceEvaluator(judge_backend).evaluate(query.text, text)
        always_analyst_results.append({
            'score': score,
            'latency_ms': latency,
            'cost': analyst_backend.get_cost(len(query.text.split()), tokens)
        })

    results['always_analyst'] = {
        'mean_score': float(np.mean([r['score'] for r in always_analyst_results])),
        'mean_latency': float(np.mean([r['latency_ms'] for r in always_analyst_results])),
        'total_cost': sum(r['cost'] for r in always_analyst_results),
    }

    # Strategy 3: Guardian-Analyst (Ours)
    print("\n--- Strategy: Guardian-Analyst (Ours) ---")
    experiment = RealLLMExperiment(
        guardian_backend, analyst_backend, judge_backend,
        threshold=0.5, budget=1.0
    )
    ga_results = experiment.run_experiment(queries)
    results['guardian_analyst'] = ga_results['overall_metrics']

    return results


def main():
    parser = argparse.ArgumentParser(description='Run real LLM experiments')
    parser.add_argument('--backend', type=str, default='openai',
                       choices=['openai', 'anthropic', 'ollama', 'transformers'],
                       help='LLM backend to use')
    parser.add_argument('--guardian-model', type=str, default='gpt-3.5-turbo',
                       help='Model for Guardian')
    parser.add_argument('--analyst-model', type=str, default='gpt-4',
                       help='Model for Analyst')
    parser.add_argument('--judge-model', type=str, default=None,
                       help='Model for evaluation (optional)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Escalation threshold')
    parser.add_argument('--budget', type=float, default=1.0,
                       help='Budget constraint')
    parser.add_argument('--output', type=str, default='results/real_llm_results.json',
                       help='Output file')
    parser.add_argument('--run-baselines', action='store_true',
                       help='Also run baseline comparisons')

    args = parser.parse_args()

    # Check backend availability
    if args.backend not in AVAILABLE_BACKENDS:
        print(f"Error: Backend '{args.backend}' not available.")
        print(f"Available backends: {AVAILABLE_BACKENDS}")
        print("\nInstall required packages:")
        print("  pip install openai  # for OpenAI")
        print("  pip install anthropic  # for Anthropic")
        print("  pip install torch transformers  # for local models")
        return

    # Initialize backends
    print(f"Initializing {args.backend} backend...")

    if args.backend == 'openai':
        guardian = OpenAIBackend(args.guardian_model)
        analyst = OpenAIBackend(args.analyst_model)
        judge = OpenAIBackend(args.judge_model) if args.judge_model else None
    elif args.backend == 'anthropic':
        guardian = AnthropicBackend(args.guardian_model)
        analyst = AnthropicBackend(args.analyst_model)
        judge = AnthropicBackend(args.judge_model) if args.judge_model else None
    elif args.backend == 'ollama':
        guardian = OllamaBackend(args.guardian_model)
        analyst = OllamaBackend(args.analyst_model)
        judge = OllamaBackend(args.judge_model) if args.judge_model else None
    elif args.backend == 'transformers':
        guardian = TransformersBackend(args.guardian_model)
        analyst = TransformersBackend(args.analyst_model)
        judge = None  # Use heuristic for transformers

    # Run experiment
    experiment = RealLLMExperiment(
        guardian, analyst, judge,
        threshold=args.threshold,
        budget=args.budget
    )

    results = experiment.run_experiment()

    # Run baselines if requested
    if args.run_baselines:
        baseline_results = run_baseline_comparison(guardian, analyst, judge)
        results['baseline_comparison'] = baseline_results

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("EXPERIMENT COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {output_path}")
    print(f"\nKey Metrics:")
    print(f"  Mean Preference Score: {results['overall_metrics']['mean_preference_score']:.3f}")
    print(f"  Escalation Rate: {results['overall_metrics']['escalation_rate']*100:.1f}%")
    print(f"  Mean Latency: {results['overall_metrics']['mean_latency_ms']:.0f}ms")
    print(f"  Total Cost: ${results['overall_metrics']['total_cost_usd']:.4f}")

    if 'baseline_comparison' in results:
        print(f"\nBaseline Comparison:")
        for strategy, metrics in results['baseline_comparison'].items():
            if isinstance(metrics, dict) and 'mean_score' in metrics:
                print(f"  {strategy}: {metrics['mean_score']:.3f}")


if __name__ == '__main__':
    main()
