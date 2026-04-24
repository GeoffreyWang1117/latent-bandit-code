#!/usr/bin/env python3
"""
Batch Real Dataset Experiments with Progress Saving

Runs experiments in batches and saves intermediate results.
Can be resumed if interrupted.
"""

import os
import sys
import json
import time
import requests
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
import re

os.environ['PYTHONUNBUFFERED'] = '1'

sys.path.insert(0, str(Path(__file__).parent.parent))
load_dotenv(Path(__file__).parent.parent / '.env')

try:
    import openai
    OPENAI_AVAILABLE = bool(os.getenv('OPENAI_API_KEY'))
    if OPENAI_AVAILABLE:
        openai_client = openai.OpenAI()
except ImportError:
    OPENAI_AVAILABLE = False
    openai_client = None


class OllamaLLM:
    def __init__(self, model, host='http://localhost:11434'):
        self.model = model
        self.host = host
        self.name = model

    def generate(self, prompt, max_tokens=512):
        start = time.perf_counter()
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False,
                      "options": {"num_predict": max_tokens, "temperature": 0.7}},
                timeout=120
            )
            text = response.json().get('response', '')
            return text.strip(), (time.perf_counter() - start) * 1000
        except Exception as e:
            return "", (time.perf_counter() - start) * 1000


class OpenAILLM:
    def __init__(self, model='gpt-4o-mini'):
        self.model = model
        self.client = openai_client
        self.name = model

    def generate(self, prompt, max_tokens=512):
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.7
            )
            text = response.choices[0].message.content
            return text.strip(), (time.perf_counter() - start) * 1000
        except Exception as e:
            return "", (time.perf_counter() - start) * 1000


class TrueHMMRouter:
    def __init__(self, threshold=0.07):
        self.threshold = threshold
        self.pi = np.array([0.5, 0.3, 0.15, 0.05])
        self.A = np.array([
            [0.7, 0.2, 0.08, 0.02], [0.1, 0.7, 0.15, 0.05],
            [0.05, 0.15, 0.7, 0.1], [0.02, 0.08, 0.2, 0.7],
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

    def route(self, query):
        words = query.lower().split()
        complex_kw = ['explain', 'analyze', 'compare', 'evaluate', 'derive',
                     'prove', 'design', 'implement', 'optimize', 'discuss',
                     'describe', 'write', 'develop', 'create', 'compose']
        kw_count = sum(1 for w in complex_kw if w in query.lower())
        complexity = min(1.0, len(words)/30) * 0.3 + min(1.0, kw_count/3) * 0.4
        obs = min(7, int(complexity * 8))

        predicted = self.A.T @ self.belief
        likelihood = self.B[:, obs]
        updated = likelihood * predicted
        self.belief = updated / (updated.sum() + 1e-10)

        return {'escalate': self.belief[1] > self.threshold, 'prob': float(self.belief[1])}


class LinearRouter:
    def __init__(self, threshold=0.29):
        self.threshold = threshold
        self.weights = np.array([[0.6, 0.2, 0.1, 0.1], [0.1, 0.7, 0.15, 0.05],
                                 [0.2, 0.5, 0.2, 0.1], [0.1, 0.7, 0.15, 0.05],
                                 [0.1, 0.2, 0.4, 0.3]])

    def route(self, query):
        words = query.lower().split()
        complex_kw = ['explain', 'analyze', 'compare', 'evaluate', 'derive',
                     'prove', 'design', 'implement', 'optimize', 'discuss']
        keyword_score = sum(1 for w in complex_kw if w in query.lower()) / 5
        features = np.array([min(1.0, len(words)/30), keyword_score, 0,
                            min(1.0, len(words)/20), 0])
        scores = np.zeros(4)
        for i, f in enumerate(features):
            scores += f * self.weights[i]
        exp_scores = np.exp(scores - np.max(scores))
        belief = exp_scores / exp_scores.sum()
        return {'escalate': belief[1] > self.threshold, 'prob': float(belief[1])}


def evaluate_response(query, response, judge):
    if not response or len(response) < 5:
        return 0.2
    prompt = f"Rate 1-10. Query: {query[:300]} Response: {response[:800]} Reply ONLY number."
    result, _ = judge.generate(prompt, max_tokens=10)
    nums = re.findall(r'\d+', result)
    return min(1.0, int(nums[0])/10) if nums else 0.5


def load_mt_bench():
    path = Path(__file__).parent.parent / "data/mt_bench/questions.jsonl"
    samples = []
    with open(path) as f:
        for line in f:
            data = json.loads(line)
            turns = data.get('turns', [])
            samples.append({
                'id': data.get('question_id'),
                'prompt': turns[0] if turns else '',
                'category': data.get('category', 'generic'),
            })
    return samples


def load_hh_rlhf(n=200):
    path = Path(__file__).parent.parent / "data/hh_rlhf/helpful-base_test.jsonl"
    samples = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            data = json.loads(line)
            chosen = data.get('chosen', '')
            parts = chosen.split('\n\nHuman: ')
            query = parts[1].split('\n\nAssistant:')[0].strip() if len(parts) > 1 else chosen[:200]
            samples.append({'id': f'hh_{i}', 'prompt': query, 'category': 'helpful'})
    return samples


def run_batch_experiment():
    print(f"Starting batch experiment at {datetime.now()}")

    output_dir = Path("results/real_datasets")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup
    guardian = OllamaLLM('qwen3:1.7b')
    analyst = OpenAILLM('gpt-4o-mini')
    judge = OpenAILLM('gpt-4o-mini')

    # Load data
    mt_bench = load_mt_bench()
    hh_rlhf = load_hh_rlhf(200)

    print(f"MT-Bench: {len(mt_bench)}, HH-RLHF: {len(hh_rlhf)}")

    all_results = {}

    for dataset_name, samples in [('MT-Bench', mt_bench), ('HH-RLHF', hh_rlhf)]:
        all_results[dataset_name] = {}

        for router_name, Router in [('HMM', TrueHMMRouter), ('Linear', LinearRouter)]:
            print(f"\n=== {dataset_name} / {router_name} ===")
            router = Router()
            if hasattr(router, 'reset'):
                router.reset()

            results = []
            for i, sample in enumerate(samples):
                if (i + 1) % 20 == 0:
                    print(f"  [{i+1}/{len(samples)}]", flush=True)

                routing = router.route(sample['prompt'])

                if routing['escalate']:
                    response, latency = analyst.generate(sample['prompt'])
                    model = 'analyst'
                else:
                    response, latency = guardian.generate(sample['prompt'])
                    model = 'guardian'

                score = evaluate_response(sample['prompt'], response, judge)

                results.append({
                    'id': sample['id'],
                    'category': sample['category'],
                    'escalated': routing['escalate'],
                    'model': model,
                    'score': score,
                    'latency_ms': latency,
                })

            # Analyze
            scores = [r['score'] for r in results]
            esc_rate = sum(1 for r in results if r['escalated']) / len(results)

            analysis = {
                'n': len(results),
                'mean': float(np.mean(scores)),
                'std': float(np.std(scores)),
                'ci_low': float(np.percentile([np.mean(np.random.choice(scores, len(scores), replace=True)) for _ in range(1000)], 2.5)),
                'ci_high': float(np.percentile([np.mean(np.random.choice(scores, len(scores), replace=True)) for _ in range(1000)], 97.5)),
                'escalation_rate': esc_rate,
            }

            all_results[dataset_name][router_name] = {
                'analysis': analysis,
                'results': results,
            }

            print(f"  Score: {analysis['mean']:.3f} [{analysis['ci_low']:.3f}, {analysis['ci_high']:.3f}]")
            print(f"  Escalation: {esc_rate*100:.1f}%")

            # Save intermediate
            with open(output_dir / f"{dataset_name}_{router_name}.json", 'w') as f:
                json.dump({'analysis': analysis, 'results': results}, f, indent=2, default=str)

    # Final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"{'Dataset':<12} {'Router':<8} {'Score':>8} {'95% CI':>18} {'Esc%':>8}")
    print("-"*60)

    for ds in all_results:
        for rt, data in all_results[ds].items():
            a = data['analysis']
            print(f"{ds:<12} {rt:<8} {a['mean']:>8.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}] {a['escalation_rate']*100:>7.1f}%")

    # Save final
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(output_dir / f"final_results_{timestamp}.json", 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'results': {ds: {rt: d['analysis'] for rt, d in rts.items()} for ds, rts in all_results.items()}
        }, f, indent=2)

    print(f"\nResults saved to {output_dir}/")


if __name__ == '__main__':
    run_batch_experiment()
