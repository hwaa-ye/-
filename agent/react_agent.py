from langchain.agents import create_agent
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts
from agent.tools.agent_tools import (rag_summarize, get_weather, analyze_flight_log, check_no_fly_zone, get_user_location, get_user_id,
                                     get_current_month, fetch_external_data, fill_context_for_report)
from agent.tools.middleware import monitor_tool, log_before_model, report_prompt_switch


class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[
                rag_summarize,
                get_weather,
                analyze_flight_log,
                check_no_fly_zone,
                get_user_location,
                get_user_id,
                get_current_month,
                fetch_external_data,
                fill_context_for_report,
            ],
            middleware=[monitor_tool, log_before_model, report_prompt_switch],
        )

    def execute_stream(self, query: str):
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }

        # 第三个参数context就是上下文runtime中的信息，就是我们做提示词切换的标记
        for chunk in self.agent.stream(input_dict, stream_mode="values", context={"report": False}):
            latest_message = chunk["messages"][-1]
            if latest_message.content:
                yield latest_message.content.strip() + "\n"


if __name__ == '__main__':
    agent = ReactAgent()

    print("=" * 60)
    print("智能问答助手已启动（输入 'exit' 退出）")
    print("=" * 60)

    while True:
        # 获取用户输入
        user_input = input("\n👤 请输入问题：").strip()

        # 退出条件
        if user_input.lower() in ['exit', 'quit', '退出']:
            print("👋 再见！")
            break

        # 空输入跳过
        if not user_input:
            continue

        print("-" * 60)
        print("🤖 正在思考...")

        # 执行并输出
        try:
            for chunk in agent.execute_stream(user_input):
                print(chunk, end="", flush=True)
        except Exception as e:
            print(f"\n❌ 出错了：{e}")

        print("\n" + "=" * 60)
