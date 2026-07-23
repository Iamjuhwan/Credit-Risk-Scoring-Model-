"""
Load test for the credit risk scoring API.

Run:
    locust -f tests/load_test.py --host http://localhost:8000 \
        --headless -u 50 -r 10 -t 30s --csv=tests/load_results

This spawns 50 concurrent users, ramping up 10/sec, hitting /score for 30s.
Check tests/load_results_stats.csv afterward for p50/p95/p99 latency.
"""

import random

from locust import HttpUser, task, between


class ScoringUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def score_applicant(self):
        payload = {
            "RevolvingUtilizationOfUnsecuredLines": round(random.uniform(0, 1.2), 2),
            "age": random.randint(21, 75),
            "NumberOfTime30-59DaysPastDueNotWorse": random.randint(0, 4),
            "DebtRatio": round(random.uniform(0, 1.5), 2),
            "MonthlyIncome": random.randint(500, 15000),
            "NumberOfOpenCreditLinesAndLoans": random.randint(0, 20),
            "NumberOfTimes90DaysLate": random.randint(0, 3),
            "NumberRealEstateLoansOrLines": random.randint(0, 3),
            "NumberOfTime60-89DaysPastDueNotWorse": random.randint(0, 2),
            "NumberOfDependents": random.randint(0, 5),
        }
        self.client.post("/score", json=payload)

    @task(1)
    def health_check(self):
        self.client.get("/health")
