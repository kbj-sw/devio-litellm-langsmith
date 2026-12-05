"""LangSmith に LangGraph 実行をトレース送信する基本サンプル。

事前に下記の環境変数を設定しておく:
    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=ls_...
    LANGSMITH_PROJECT=litellm-langsmith-demo

設定すると、すべての LLM/ツール呼び出しが自動的に LangSmith に送られる。
"""

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM


@tool
def search_doc(query: str) -> str:
    """社内ドキュメントを検索します。"""
    docs = {
        "有給": "有給休暇は入社6ヶ月後に10日付与されます。",
        "リモート": "リモートワークは週3日まで可能です。",
    }
    for k, v in docs.items():
        if k in query:
            return v
    return "情報が見つかりませんでした"


llm = ChatLiteLLM(model="openai/gpt-5-mini")
agent = create_agent(model=llm, tools=[search_doc])

# 環境変数 LANGSMITH_TRACING=true が設定されていれば、これだけで自動トレース
result = agent.invoke({"messages": [{"role": "user", "content": "有給休暇のルールを教えて"}]})
print(result["messages"][-1].content)
print("\nLangSmith のダッシュボードでトレースを確認してください。")
