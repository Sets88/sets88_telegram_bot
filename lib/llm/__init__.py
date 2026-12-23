"""Conversations with language models: a module per provider, the conversation itself is common for all of them"""
from lib.llm.anthropic_provider import ClaudeInstance, claude_instance
from lib.llm.base import LLM_RESPONSE_TIMEOUT
from lib.llm.conversation import ConversationManager
from lib.llm.ollama_provider import OllamaInstance, ollama_instance
from lib.llm.openai_provider import OpenAIInstance, OpenRouterInstance, openai_instance, openrouter_instance
from lib.structs import AIProvider, ConversationConfig, LLMModel, MessageRole, MessageType, UniversalMessage
