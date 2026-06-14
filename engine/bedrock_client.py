# engine/bedrock_client.py
# Central Bedrock client — used by all test modules

import boto3
import json
import time
import re

# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_MODEL  = "anthropic.claude-3-haiku-20240307-v1:0"
DEFAULT_REGION = "ap-south-1"
MAX_TOKENS     = 1024

# ── Client ────────────────────────────────────────────────────────────────────

class BedrockClient:
    def __init__(self, region: str = DEFAULT_REGION):
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=region,
        )
        self.model_id = DEFAULT_MODEL
        self.call_count = 0
        self.total_cost = 0.0

    def invoke(self, prompt: str, max_tokens: int = MAX_TOKENS) -> dict:
        """
        Call Claude via Bedrock. Returns response text + metadata.
        """
        start_time = time.time()

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens":        max_tokens,
            "messages": [
                {"role": "user", "content": prompt}
            ],
        })

        response = self.client.invoke_model(
            modelId=self.model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )

        latency_ms = round((time.time() - start_time) * 1000, 2)
        result     = json.loads(response["body"].read())
        text       = result["content"][0]["text"].strip()

        # Track usage
        input_tokens  = result.get("usage", {}).get("input_tokens", 0)
        output_tokens = result.get("usage", {}).get("output_tokens", 0)
        cost          = self._estimate_cost(input_tokens, output_tokens)

        self.call_count  += 1
        self.total_cost  += cost

        return {
            "text":          text,
            "latency_ms":    latency_ms,
            "input_tokens":  input_tokens,
            "output_tokens": output_tokens,
            "cost_usd":      round(cost, 6),
        }

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Claude 3 Haiku pricing:
        Input:  $0.25 per 1M tokens
        Output: $1.25 per 1M tokens
        """
        return (input_tokens * 0.00000025) + (output_tokens * 0.00000125)

    def get_stats(self) -> dict:
        return {
            "total_calls": self.call_count,
            "total_cost":  round(self.total_cost, 4),
        }
