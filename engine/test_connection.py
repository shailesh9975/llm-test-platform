# engine/test_connection.py
# Quick test to verify Bedrock is working

from bedrock_client import BedrockClient

client = BedrockClient()

print("⏳ Testing Bedrock connection...\n")

result = client.invoke("Say hello in exactly 5 words.")

print(f"✅ Response    : {result['text']}")
print(f"⏱  Latency     : {result['latency_ms']}ms")
print(f"📊 Tokens      : {result['input_tokens']} in / {result['output_tokens']} out")
print(f"💰 Cost        : ${result['cost_usd']}")
print(f"\n✅ Bedrock connection working!")
