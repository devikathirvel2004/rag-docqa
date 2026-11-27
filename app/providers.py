"""Model factory: swap between Ollama, OpenAI and Azure OpenAI with one env variable.

Imports are lazy so you only need the credentials/services for the provider you use.
"""
from app import config


def get_llm(temperature: float = 0.0):
    p = config.PROVIDER
    if p == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.OLLAMA_CHAT_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=temperature,
        )
    if p == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=config.OPENAI_CHAT_MODEL, temperature=temperature)
    if p == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            azure_deployment=config.AZURE_OPENAI_CHAT_DEPLOYMENT,
            api_version=config.AZURE_OPENAI_API_VERSION,
            temperature=temperature,
        )
    raise ValueError(f"Unknown LLM_PROVIDER '{p}'. Use ollama, openai or azure.")


def get_embeddings():
    p = config.PROVIDER
    if p == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=config.OLLAMA_EMBED_MODEL, base_url=config.OLLAMA_BASE_URL
        )
    if p == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=config.OPENAI_EMBED_MODEL)
    if p == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            azure_deployment=config.AZURE_OPENAI_EMBED_DEPLOYMENT,
            api_version=config.AZURE_OPENAI_API_VERSION,
        )
    raise ValueError(f"Unknown LLM_PROVIDER '{p}'. Use ollama, openai or azure.")
