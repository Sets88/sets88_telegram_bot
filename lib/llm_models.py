"""Registry of the language models"""
from lib.structs import AIProvider, LLMModel


AVAILABLE_LLM_MODELS = {
    'gpt-6-luna': LLMModel(AIProvider.OPENAI, 'gpt-6-luna', documents=True),
    'gpt-6.2-sol': LLMModel(AIProvider.OPENAI, 'gpt-6.2-sol', documents=True),
    'gpt-6.3-astra': LLMModel(AIProvider.OPENAI, 'gpt-6.3-astra', audio=True, documents=True),
    'claude-haiku-5-5': LLMModel(AIProvider.ANTHROPIC, 'claude-haiku-5-5', documents=True),
    'claude-sonnet-5-6': LLMModel(AIProvider.ANTHROPIC, 'claude-sonnet-5-6', documents=True),
    'claude-opus-5-6': LLMModel(AIProvider.ANTHROPIC, 'claude-opus-5-6', documents=True),
    'gpt-oss:20b': LLMModel(AIProvider.OLLAMA, 'gpt-oss-20-128k', vision=False),
    'gemma4:26b': LLMModel(AIProvider.OLLAMA, 'gemma4:26b'),
    'qwen4': LLMModel(AIProvider.OLLAMA, 'qwen4'),
    'medgemma:27b': LLMModel(AIProvider.OLLAMA, 'medgemma:27b', thinking=False, tool_calling=False),
    'qwen3:4b-instruct': LLMModel(AIProvider.OLLAMA, 'qwen3:4b-instruct', thinking=False, vision=False),
    'anthropic/claude-haiku': LLMModel(AIProvider.OPENROUTER, '~anthropic/claude-haiku-latest', 'or/claude-haiku', documents=True),
    'anthropic/claude-sonnet': LLMModel(AIProvider.OPENROUTER, '~anthropic/claude-sonnet-latest', 'or/claude-sonnet', documents=True),
    'anthropic/claude-opus': LLMModel(AIProvider.OPENROUTER, '~anthropic/claude-opus-latest', 'or/claude-opus', documents=True),
    '~openai/gpt-astra-latest': LLMModel(AIProvider.OPENROUTER, '~openai/gpt-astra-latest', 'or/gpt-astra', audio=True, documents=True),
    '~openai/gpt-sol-latest': LLMModel(AIProvider.OPENROUTER, '~openai/gpt-sol-latest', 'or/gpt-sol', documents=True),
    '~openai/gpt-luna-latest': LLMModel(AIProvider.OPENROUTER, '~openai/gpt-luna-latest', 'or/gpt-luna', documents=True),
    '~google/gemini-pro-latest': LLMModel(AIProvider.OPENROUTER, '~google/gemini-pro-latest', 'or/gemini-pro', audio=True, documents=True),
    '~google/gemini-flash-latest': LLMModel(AIProvider.OPENROUTER, '~google/gemini-flash-latest', 'or/gemini-flash', audio=True, documents=True),
    '~x-ai/grok-latest': LLMModel(AIProvider.OPENROUTER, '~x-ai/grok-latest', 'or/grok', documents=True),
    '~deepseek/deepseek-pro-latest': LLMModel(AIProvider.OPENROUTER, '~deepseek/deepseek-pro-latest', 'or/deepseek-pro'),
    'particle-ai/particle-1:free': LLMModel(AIProvider.OPENROUTER, 'particle-ai/particle-1:free', 'or/particle-1-free')
}


def get_model_title(model: LLMModel) -> str:
    title = (model.title or model.name) + ' '
    if model.thinking:
        title += "🧠"
    if model.tool_calling:
        title += "🔧"
    if model.vision:
        title += "👁️"
    if model.audio:
        title += "👂"
    if model.documents:
        title += "📄"
    return title
